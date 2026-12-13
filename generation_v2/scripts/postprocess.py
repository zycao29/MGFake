"""Parse, clean, audit, select and export (see clean.py for the rules).

  --stage select   raw/<m>/*.jsonl -> parsed/<m>.jsonl (every row + flags) and
                   selected/<m>.jsonl (first TARGET clean rows of every cell, by
                   plan index).  Prints the per-cell shortfall; with
                   --update-plan grows plan_sizes/<m>.json so the next gen run
                   backfills exactly the short cells.
  --stage final    selected + raw_paraphrase -> release/<m>/{original_data,
                   50__paraphrased_data}/ai_<domain>_news.xlsx
  --stage merge    release/all_models_v2.csv (long table, all models)

A row is clean iff it parsed into Title+Body, is not a refusal, was not cut by
max_tokens, is English, has >= 100 body words, is not an exact duplicate of an
earlier body of the same model, and audit() finds no signal in Title + Body.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean as K  # noqa: E402
import common as C  # noqa: E402

PARSED = C.OUT / "parsed"


def _atomic_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as fh:
        for x in rows:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def process_row(r: dict) -> dict:
    p = K.parse_article(r["raw_text"])
    body, head, tail = K.clean_article(p["Body"])
    title = p["Title"].strip()
    refusal = (p["parse_status"] == "no_markers" or len(body.split()) < 60) and \
        bool(K.REFUSAL.search(r["raw_text"].strip()[:300]))
    parse_ok = p["parse_status"] != "no_markers" and bool(title) and bool(body)
    hits = K.audit(title, body) if parse_ok else []
    f = dict(parse_ok=parse_ok, refusal=refusal,
             truncated=r["finish_reason"] == "length",
             non_english=K.nonlatin_frac(title + " " + body) > 0.005,
             too_short=len(body.split()) < 100,
             hedged=(not refusal) and bool(K.REFUSAL.search(p["preamble"] or "")))
    return dict(job_id=r["job_id"], idx=int(r["job_id"].rsplit("-", 1)[1]),
                model_key=r["model_key"], model_hf=r["model_hf"], vendor=r["vendor"],
                source=r["source"], domain=r["domain"], veracity=r["veracity"], tag=r["tag"],
                subject=r["subject"], seed=r["seed"], Title=title, Body=body,
                Body_raw=p["Body"], stripped_head=head, stripped_tail=tail,
                preamble=p["preamble"], parse_status=p["parse_status"],
                n_words=len(body.split()), finish_reason=r["finish_reason"],
                signals=hits, **f, system=r["system"], user=r["user"])


def select(model: str, update_plan: bool = False) -> dict:
    raw = C.read_dir(C.RAW / model)
    plan_n = C.plan_sizes(model)
    rows = sorted((process_row(r) for r in raw), key=lambda x: x["job_id"])
    seen = set()
    for x in rows:
        key = K.norm(x["Body"])
        x["exact_dup"] = bool(key) and key in seen
        if x["parse_ok"]:
            seen.add(key)
        reasons = [k for k in ("refusal", "truncated", "non_english", "too_short", "exact_dup")
                   if x[k]]
        if not x["parse_ok"] and not x["refusal"]:
            reasons.insert(0, "parse_fail")
        if x["signals"]:
            reasons.append("signal")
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
            good = [x for x in cand if x["clean"]]
            take = good[: C.TARGET[d]]
            for x in take:
                x["selected"] = True
            selected += take
            if len(take) < C.TARGET[d]:
                rate = len(good) / max(1, len(cand))
                short[c] = dict(have=len(take), need=C.TARGET[d] - len(take),
                                generated=len(cand), planned=plan_n[c], keep_rate=round(rate, 3))
    for x in rows:
        x.setdefault("selected", False)
    _atomic_jsonl(PARSED / f"{model}.jsonl", rows)
    _atomic_jsonl(C.SELECTED / f"{model}.jsonl", [x for x in selected])
    if update_plan and short:
        new = dict(plan_n)
        for c, s in short.items():
            if s["generated"] < s["planned"]:
                continue                    # plan not finished yet: nothing to grow
            rate = max(s["keep_rate"], 0.3)
            new[c] = s["planned"] + math.ceil(s["need"] / rate * 1.15) + 10
        C.PLAN_SIZES.mkdir(parents=True, exist_ok=True)
        (C.PLAN_SIZES / f"{model}.json").write_text(json.dumps(new, indent=1))
    why = Counter(r for x in rows for r in filter(None, x["drop_reason"].split(";")))
    sig = Counter(s for x in rows for s in x["signals"])
    summ = dict(model=model, raw=len(rows), clean=sum(x["clean"] for x in rows),
                selected=len(selected), short=short, drop_reasons=dict(why), signals=dict(sig))
    print(json.dumps(summ))
    return summ


def init_plan(model: str, factor_unknown: float = 1.08):
    """Initial plan sizes: from the clean rate of rows already generated (v1
    rows reused), otherwise TARGET * factor_unknown."""
    rows = [process_row(r) for r in C.read_dir(C.RAW / model)]
    by = defaultdict(list)
    for x in rows:
        by[C.cell(x["domain"], x["veracity"])].append(
            x["parse_ok"] and not (x["refusal"] or x["truncated"] or x["non_english"]
                                   or x["too_short"] or x["signals"]))
    sizes = {}
    for d in C.DOMAINS:
        for v in C.VERACITIES:
            c = C.cell(d, v)
            if len(by[c]) >= 200:
                rate = sum(by[c]) / len(by[c])
                sizes[c] = math.ceil(C.TARGET[d] / max(rate, 0.3) * 1.02) + 10
            else:
                sizes[c] = math.ceil(C.TARGET[d] * factor_unknown)
    C.PLAN_SIZES.mkdir(parents=True, exist_ok=True)
    (C.PLAN_SIZES / f"{model}.json").write_text(json.dumps(sizes, indent=1))
    print(model, json.dumps(sizes))


# ------------------------------------------------------------------ final export
BASE_COLS = ["Topic", "Source", "Generated_By", "Title", "Body", "Tag"]
EXTRA_COLS = ["Subject", "Model", "Job_ID"]


def final(model: str) -> dict:
    import pandas as pd
    sel = C.read_jsonl(C.SELECTED / f"{model}.jsonl")
    from generate import body_hash
    allp = C.read_dir_all(C.PARA / model)       # pick the paraphrase of the *current* body
    para = {}
    for r in sel:
        recs = allp.get(r["job_id"], [])
        hit = [x for x in recs if x.get("body_sha") == body_hash(r["Body"])]
        if hit or recs:
            para[r["job_id"]] = (hit or recs)[-1]
    pstat = Counter()
    prow = []
    for r in sel:
        r["Modified"], r["Body_paraphrased"], r["para_status"] = False, "", ""
        if not C.para_selected(model, r["job_id"]):
            continue
        pr = para.get(r["job_id"])
        if pr is None or pr.get("body_sha") != body_hash(r["Body"]):
            st, txt = "missing", ""
        elif pr["finish_reason"] == "length":
            st, txt = "truncated", ""
        else:
            txt, st = K.parse_para(pr["raw_text"], r["Title"], r["Body"])
        r["para_status"] = st
        pstat[st.split(":")[0].split("_")[0]] += 1
        if st == "ok":
            r["Modified"], r["Body_paraphrased"] = True, txt
        prow.append(dict(job_id=r["job_id"], domain=r["domain"], veracity=r["veracity"],
                         para_status=st, Modified=r["Modified"], Body=r["Body"],
                         Body_paraphrased=txt, raw_text=(pr or {}).get("raw_text", "")))
    _atomic_jsonl(C.OUT / "parsed_paraphrase" / f"{model}.jsonl", prow)
    _atomic_jsonl(C.SELECTED / f"{model}.jsonl", sel)

    def frame(rs, paraphrased: bool):
        recs = []
        for r in rs:
            body = r["Body_paraphrased"] if (paraphrased and r["Modified"]) else r["Body"]
            d = dict(Topic=r["domain"], Source=r["source"], Generated_By="AI",
                     Title=r["Title"], Body=body, Tag=bool(r["tag"]))
            if paraphrased:
                d["Modified"] = bool(r["Modified"])
            d.update(Subject=r["subject"], Model=r["model_hf"], Job_ID=r["job_id"])
            recs.append(d)
        cols = BASE_COLS + (["Modified"] if paraphrased else []) + EXTRA_COLS
        return pd.DataFrame(recs, columns=cols)

    for d in C.DOMAINS:
        rs = sorted((r for r in sel if r["domain"] == d), key=lambda r: r["job_id"])
        for sub, p in (("original_data", False), ("50__paraphrased_data", True)):
            o = C.RELEASE / model / sub
            o.mkdir(parents=True, exist_ok=True)
            frame(rs, p).to_excel(o / f"ai_{d}_news.xlsx", index=False)
    out = dict(model=model, rows=len(sel), paraphrase=dict(pstat),
               modified=sum(r["Modified"] for r in sel))
    print(json.dumps(out))
    return out


def merge():
    cols = ["model_key", "model_hf", "vendor", "source", "job_id", "domain", "subject",
            "veracity", "tag", "Title", "Body", "Modified", "Body_paraphrased", "n_words",
            "seed", "system", "user"]
    C.RELEASE.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(C.RELEASE / "all_models_v2.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in C.MODELS:
            for r in C.read_jsonl(C.SELECTED / f"{m}.jsonl"):
                w.writerow({c: r.get(c, "") for c in cols}); n += 1
    print(f"[merge] {n} rows -> {C.RELEASE / 'all_models_v2.csv'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["init", "select", "final", "merge"])
    ap.add_argument("--models", default=",".join(C.MODELS))
    ap.add_argument("--update-plan", action="store_true")
    a = ap.parse_args(argv)
    (C.GEN / "logs" / "locks").mkdir(parents=True, exist_ok=True)
    lock = open(C.GEN / "logs" / "locks" / "postprocess.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    if a.stage == "merge":
        return merge()
    for m in a.models.split(","):
        {"init": init_plan, "select": lambda m: select(m, a.update_plan),
         "final": final}[a.stage](m)


if __name__ == "__main__":
    main()
