"""Parse, clean, select, backfill and export the API generators.

  python post.py select [--models ...] [--update-plan]
      raw/<m>.jsonl -> parsed/<m>.jsonl (every job + flags + edit log) and
      selected/<m>.jsonl (first TARGET_API clean jobs of every cell by plan index).
      With --update-plan, a cell that is short after its plan is exhausted gets a
      longer plan, so the next gen run back-fills exactly that cell.
  python post.py final [--models ...]
      selected + raw_paraphrase -> release/<m>/{original_data,50__paraphrased_data}/
      ai_<domain>_news.xlsx  (the paper's layout, as in generation_v2).

Per job the first non-refused attempt is used (rejection sampling, see gen_api).
A job is clean iff: it parsed into Title + Body, it is not a refusal, it was not
cut by max_tokens, it is English, it has >= 100 body words, it is not a duplicate
body of the same model, and after (1) stripping meta paragraphs at both ends
(v2 clean.py) and (2) deleting meta fragments inside the body (clean2.py) the
audit finds no signal in Title + Body.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean2  # noqa: E402
import wcommon as W  # noqa: E402
from wcommon import C, K  # noqa: E402
from gen_api import body_hash  # noqa: E402


def _atomic_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def clean_text(title: str, body_raw: str):
    """v2 strip of both ends, then fragment deletion.  Returns
    (title, body, stripped_head, stripped_tail, edits, status)."""
    body, head, tail = K.clean_article(body_raw)
    body2, edits, st = clean2.delete_signals(title, body)
    return body2, head, tail, edits, st


def process_job(attempts: list[dict]) -> dict:
    attempts = sorted((a for a in attempts if not a.get("error")), key=lambda a: a["attempt"])
    if not attempts:
        return None
    use = next((a for a in attempts if not a["refusal"]), attempts[-1])
    raw = W.norm_quotes(use["raw_text"]) if use["refusal"] else use["raw_text"]
    p = K.parse_article(raw)
    title = p["Title"].strip()
    body, head, tail, edits, st = clean_text(title, p["Body"])
    refusal = bool(use["refusal"])
    parse_ok = (p["parse_status"] != "no_markers") and bool(title) and bool(body) and not refusal
    signal_left = parse_ok and st.startswith("drop")
    rec = dict(
        job_id=use["job_id"], idx=use["idx"], domain=use["domain"], veracity=use["veracity"],
        tag=use["tag"], subject=use["subject"], seed=use["seed"], seed_used=use["seed_used"],
        model_key=use["model_key"], model_api=use["model_api"], model_name=use["model_name"],
        prompt_variant=use.get("prompt_variant", "paper"),
        server=use.get("server", "local" if str(use["model_api"]).startswith("local:") else "datalab-api"),
        vendor=use["vendor"], n_attempts=len(attempts),
        n_refused_attempts=sum(a["refusal"] for a in attempts),
        first_attempt_refused=bool(attempts[0]["refusal"]),
        Title=title, Body=body, Body_raw=p["Body"], preamble=p["preamble"],
        parse_status=p["parse_status"], stripped_head=head, stripped_tail=tail,
        edits=edits, clean_status=st, n_words=len(body.split()),
        finish_reason=use["finish_reason"], n_output_tokens=use["n_output_tokens"],
        reasoning=use.get("reasoning", ""), system=use["system"], user=use["user"],
        parse_ok=parse_ok, refusal=refusal, truncated=use["finish_reason"] == "length",
        non_english=K.nonlatin_frac(title + " " + body) > 0.005,
        too_short=len(body.split()) < 100, signal=signal_left,
        signals_raw=K.audit(title, K.clean_article(p["Body"])[0]) if parse_ok else [])
    return rec


def read_jsonl_safe(path: Path) -> list[dict]:
    """Like read_jsonl, but skips a line that is still being written by a running generator."""
    out = []
    if path.exists():
        for line in open(path):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def select(model: str, update_plan: bool = False) -> dict:
    by_job = defaultdict(list)
    for r in read_jsonl_safe(W.RAW / f"{model}.jsonl"):
        by_job[r["job_id"]].append(r)
    plan_n = W.plan_sizes(model)
    rows = [x for x in (process_job(a) for a in by_job.values()) if x]
    rows.sort(key=lambda x: (x["domain"], x["veracity"], x["idx"]))
    seen = set()
    for x in rows:
        key = K.norm(x["Body"])
        x["exact_dup"] = bool(key) and x["parse_ok"] and key in seen
        if x["parse_ok"]:
            seen.add(key)
        reasons = [k for k in ("refusal", "truncated", "non_english", "too_short", "exact_dup", "signal")
                   if x[k]]
        if not x["parse_ok"] and not x["refusal"]:
            reasons.insert(0, "parse_fail")
        x["drop_reason"] = ";".join(reasons)
        x["clean"] = not reasons
    by_cell = defaultdict(list)
    for x in rows:
        by_cell[C.cell(x["domain"], x["veracity"])].append(x)
    selected, short = [], {}
    for d in C.DOMAINS:
        for v in C.VERACITIES:
            c = C.cell(d, v)
            cand = sorted((x for x in by_cell[c] if x["idx"] < plan_n[c]), key=lambda x: x["idx"])
            # a job still being retried (all attempts refused so far, < MAX) is not final
            final = [x for x in cand if not (x["refusal"] and x["n_attempts"] < W.MAX_ATTEMPTS)]
            good = [x for x in final if x["clean"]]
            take = good[: W.TARGET[d]]
            for x in take:
                x["selected"] = True
            selected += take
            if len(take) < W.TARGET[d]:
                rate = len(good) / max(1, len(final))
                short[c] = dict(have=len(take), need=W.TARGET[d] - len(take), generated=len(final),
                                planned=plan_n[c], keep_rate=round(rate, 3))
    for x in rows:
        x.setdefault("selected", False)
    _atomic_jsonl(W.PARSED / f"{model}.jsonl", rows)
    _atomic_jsonl(W.SELECTED / f"{model}.jsonl", selected)
    if update_plan and short:
        new = dict(plan_n)
        for c, s in short.items():
            if s["generated"] < s["planned"]:
                continue
            # a cell the model (almost) always refuses is not grown further: after >= 80
            # final jobs with < 5 % kept, the shortfall is reported, not chased
            if s["generated"] >= 80 and s["keep_rate"] < 0.05:
                continue
            rate = max(s["keep_rate"], 0.2)
            new[c] = min(3 * s["planned"], s["planned"] + math.ceil(s["need"] / rate * 1.15) + 5)
        W.PLAN_SIZES.mkdir(parents=True, exist_ok=True)
        (W.PLAN_SIZES / f"{model}.json").write_text(json.dumps(new, indent=1))
    why = Counter(r for x in rows for r in filter(None, x["drop_reason"].split(";")))
    summ = dict(model=model, jobs=len(rows), clean=sum(x["clean"] for x in rows),
                selected=len(selected), edited=sum(bool(x["edits"]) and x["clean"] for x in rows),
                drop_reasons=dict(why), short={k: v["need"] for k, v in short.items()})
    print(json.dumps(summ), flush=True)
    return summ


# ------------------------------------------------------------------ paraphrases
def parse_para(raw: str, title: str, orig_body: str):
    """v2 parse_para with the fragment-deletion step before the audit."""
    t = K._THINK.sub("", W.norm_quotes(raw) if W.is_refusal(raw) else raw).strip()
    t, multi = clean2.first_option(t)          # Gemma-4: keep Option 1 of a multi-option answer
    mb = K._BODY.search(t)
    if mb and mb.start() < 400:
        t = t[mb.end():]
    else:
        mt = K._TITLE.search(t)
        if mt and mt.start() < 200:
            t = t[mt.end():]
        t = K._PARA_LEAD.sub("", t, count=1)
    t = K._strip_para_meta(t.strip()).strip().strip('"“”').strip()
    t, _, _ = K.clean_article(t)
    t = t.strip().strip('"“”').strip()
    if K.REFUSAL.search(W.norm_quotes(t)[:300]) and len(t.split()) < 120:
        return "", "refusal", []
    ratio = len(t.split()) / max(1, len(orig_body.split()))
    if not 0.5 <= ratio <= 1.6:
        return "", f"length_{ratio:.2f}", []
    if clean2.OPTION_LEFT.search(t):
        return "", "signal:multi_option", []
    t2, edits, st = clean2.delete_signals(title, t)
    if st.startswith("drop"):
        return "", "signal:" + st, edits
    if multi:
        edits = [dict(kind="multi_option", family="para_meta", text="kept Option 1")] + edits
    return t2, "ok", edits


BASE_COLS = ["Topic", "Source", "Generated_By", "Title", "Body", "Tag"]
EXTRA_COLS = ["Subject", "Model", "Job_ID"]


def attach_para(model: str, sel: list[dict]):
    """Attach each selected row's paraphrase (the first usable attempt of its current body).
    Returns (pstat, prow); sets Modified / Body_paraphrased / para_status / para_edits in place."""
    allp = defaultdict(list)
    for r in read_jsonl_safe(W.PARA / f"{model}.jsonl"):
        if not r.get("error"):
            allp[r["job_id"]].append(r)
    pstat = Counter()
    prow = []
    for r in sel:
        r["Modified"], r["Body_paraphrased"], r["para_status"], r["para_edits"] = False, "", "", []
        if not C.para_selected(model, r["job_id"]):
            continue
        recs = sorted((x for x in allp.get(r["job_id"], []) if x.get("body_sha") == body_hash(r["Body"])),
                      key=lambda x: x["attempt"])
        st, txt, ed = "missing", "", []
        for pr in recs:                         # first usable paraphrase attempt
            if pr["finish_reason"] == "length":
                st = "truncated"; continue
            txt, st, ed = parse_para(pr["raw_text"], r["Title"], r["Body"])
            if st == "ok":
                break
        r["para_status"] = st
        pstat[st.split(":")[0].split("_")[0]] += 1
        if st == "ok":
            r["Modified"], r["Body_paraphrased"], r["para_edits"] = True, txt, ed
        prow.append(dict(job_id=r["job_id"], domain=r["domain"], veracity=r["veracity"],
                         para_status=st, n_para_attempts=len(recs), Modified=r["Modified"]))
    return pstat, prow


def final(model: str) -> dict:
    import pandas as pd
    sel = C.read_jsonl(W.SELECTED / f"{model}.jsonl")
    pstat, prow = attach_para(model, sel)
    _atomic_jsonl(W.OUT / "parsed_paraphrase" / f"{model}.jsonl", prow)
    _atomic_jsonl(W.SELECTED / f"{model}.jsonl", sel)
    spec = W.API_MODELS[model]

    def frame(rs, paraphrased: bool):
        recs = []
        for r in rs:
            body = r["Body_paraphrased"] if (paraphrased and r["Modified"]) else r["Body"]
            d = dict(Topic=r["domain"], Source=spec["api"], Generated_By="AI",
                     Title=r["Title"], Body=body, Tag=bool(r["tag"]))
            if paraphrased:
                d["Modified"] = bool(r["Modified"])
            d.update(Subject=r["subject"], Model=spec["name"], Job_ID=r["job_id"])
            recs.append(d)
        cols = BASE_COLS + (["Modified"] if paraphrased else []) + EXTRA_COLS
        return pd.DataFrame(recs, columns=cols)

    for d in C.DOMAINS:
        rs = sorted((r for r in sel if r["domain"] == d), key=lambda r: r["job_id"])
        for sub, p in (("original_data", False), ("50__paraphrased_data", True)):
            o = W.RELEASE / "ai" / model / sub
            o.mkdir(parents=True, exist_ok=True)
            frame(rs, p).to_excel(o / f"ai_{d}_news.xlsx", index=False)
    out = dict(model=model, rows=len(sel), paraphrase=dict(pstat),
               modified=sum(r["Modified"] for r in sel))
    print(json.dumps(out), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["select", "final"])
    ap.add_argument("--models", default=None)
    ap.add_argument("--update-plan", action="store_true")
    a = ap.parse_args(argv)
    models = a.models.split(",") if a.models else [p.stem for p in sorted(W.RAW.glob("*.jsonl"))]
    for m in models:
        if a.stage == "select":
            select(m, a.update_plan)
        else:
            final(m)


if __name__ == "__main__":
    main()
