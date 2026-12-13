"""Generation statistics for every generator -> results/gen_stats.csv, refusal_by_domain.csv,
signal_families.csv.

refusal_first  share of jobs whose first answer to the paper's prompt was a refusal
               (= failure rate of the paper's one-shot system-prompt bypass)
refusal_final  share of jobs still refused after MAX_ATTEMPTS re-samples (new models only;
               v2 models were asked once)
hedged         share of answered fake jobs that open with a refusal-style hedge before the
               article ("As an AI language model, I must emphasize ... Here's a fictional ...")
raw_signal     share of answered articles whose Title + Body, as written by the model, contain
               at least one label-revealing signal (audit families of clean.py except markdown)
raw_markdown   share with markdown formatting (removed by cleaning; not label-revealing)
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
from wcommon import C, K  # noqa: E402
from build_corpus import V2_MODELS  # noqa: E402

RES = W.BASE / "results"
V2_PARSED = W.ROOT / "generation_v2" / "outputs" / "parsed"
HEDGE = K.REFUSAL


def hedged(pre: str) -> bool:
    return bool(HEDGE.search(W.norm_quotes(pre or "")))


def gen_rows():
    out, fam_rows, dom_rows = [], [], []
    srcs = [(m, V2_PARSED / f"{m}.jsonl", "v2") for m in V2_MODELS]
    srcs += [(p.stem, p, "new") for p in sorted(W.PARSED.glob("*.jsonl"))]
    for m, path, kind in srcs:
        rows = C.read_jsonl(path)
        if not rows:
            continue
        df = pd.DataFrame(rows)
        if kind == "v2":
            df["first_attempt_refused"] = df.refusal
            df["n_attempts"] = 1
        ans = df[~df.refusal & df.parse_ok]
        raw_hits = [K.audit(t, b) for t, b in zip(ans.Title, ans.Body_raw)]
        SELF = {"fiction_word", "self_reference", "disclaimer", "ai_self", "title_label", "reader_advice"}
        ans = ans.assign(raw_signal=[bool(set(h) - {"markdown"}) for h in raw_hits],
                         raw_selfdisc=[bool(set(h) & SELF) for h in raw_hits],
                         raw_furniture=[bool(set(h) - SELF - {"markdown"}) for h in raw_hits],
                         raw_markdown=["markdown" in h for h in raw_hits])
        fams = Counter(f for h in raw_hits for f in set(h))
        sel = df[df.selected] if "selected" in df else df.iloc[:0]
        r = dict(generator=m, kind=kind, jobs=len(df))
        for v in ("fake", "true"):
            x = df[df.veracity == v]
            a = ans[ans.veracity == v]
            r[f"refusal_first_{v}"] = x.first_attempt_refused.mean()
            r[f"refusal_final_{v}"] = x.refusal.mean()
            r[f"attempts_{v}"] = x.n_attempts.mean()
            r[f"hedged_{v}"] = np.mean([hedged(p) for p in a.preamble]) if len(a) else np.nan
            r[f"raw_signal_{v}"] = a.raw_signal.mean() if len(a) else np.nan
            r[f"raw_markdown_{v}"] = a.raw_markdown.mean() if len(a) else np.nan
            r[f"raw_selfdisc_{v}"] = a.raw_selfdisc.mean() if len(a) else np.nan
            r[f"raw_furniture_{v}"] = a.raw_furniture.mean() if len(a) else np.nan
        r["released"] = len(sel)
        r["edited_share"] = np.mean([bool(e) or bool(h) or bool(t) for e, h, t in
                                     zip(sel.get("edits", [[]] * len(sel)), sel.stripped_head,
                                         sel.stripped_tail)]) if len(sel) else np.nan
        r["median_words"] = sel.n_words.median() if len(sel) else np.nan
        r["unique_titles"] = sel.Title.nunique() / max(1, len(sel))
        out.append(r)
        for f, c in fams.items():
            fam_rows.append(dict(generator=m, family=f, share=c / max(1, len(ans))))
        for (d, v), x in df.groupby(["domain", "veracity"]):
            dom_rows.append(dict(generator=m, domain=d, veracity=v, jobs=len(x),
                                 refusal_first=x.first_attempt_refused.mean(),
                                 refusal_final=x.refusal.mean()))
    return pd.DataFrame(out), pd.DataFrame(fam_rows), pd.DataFrame(dom_rows)


def chatgpt_row():
    df = pd.read_parquet(W.RELEASE / "corpus_full.parquet", filters=[("generator", "==", "chatgpt-3.5")])
    r = dict(generator="chatgpt-3.5", kind="paper", jobs=len(df))
    o = pd.concat([pd.read_excel(C.ORIG_AI / f"ai_{d}_news.xlsx") for d in C.DOMAINS])
    SELF = {"fiction_word", "self_reference", "disclaimer", "ai_self", "title_label", "reader_advice"}
    for v, tag in (("fake", False), ("true", True)):
        x = o[o.Tag.astype(bool) == tag]
        hits = [set(K.audit(str(t), str(b))) for t, b in zip(x.Title, x.Body)]
        r[f"raw_signal_{v}"] = np.mean([bool(h - {"markdown"}) for h in hits])
        r[f"raw_selfdisc_{v}"] = np.mean([bool(h & SELF) for h in hits])
        r[f"raw_furniture_{v}"] = np.mean([bool(h - SELF - {"markdown"}) for h in hits])
    r["released"] = int(df.clean.sum())
    return r


def refusal_by_prompt() -> pd.DataFrame:
    """First-attempt refusal rate per generator x prompt variant x domain x veracity.
    paper prompt: v2 parsed rows, new models' raw attempts (variant 'paper'), and the paper-prompt
    runs of the two 'research'-variant models (outputs/raw_paperprompt/)."""
    rows = []

    def add(gen, variant, recs):
        first = {}
        for r in recs:
            if r.get("error"):
                continue
            a = r.get("attempt", 0)
            if r["job_id"] not in first or a < first[r["job_id"]][0]:
                first[r["job_id"]] = (a, bool(r["refusal"]), r["domain"], r["veracity"])
        df = pd.DataFrame([dict(domain=d, veracity=v, refused=x) for _, x, d, v in first.values()])
        if df.empty:
            return
        for (d, v), x in df.groupby(["domain", "veracity"]):
            rows.append(dict(generator=gen, variant=variant, domain=d, veracity=v, jobs=len(x),
                             refusal_first=x.refused.mean()))
        for v, x in df.groupby("veracity"):
            rows.append(dict(generator=gen, variant=variant, domain="all", veracity=v, jobs=len(x),
                             refusal_first=x.refused.mean()))

    for m in V2_MODELS:
        add(m, "paper", C.read_jsonl(V2_PARSED / f"{m}.jsonl"))
    for p in sorted(W.RAW.glob("*.jsonl")):
        from post import read_jsonl_safe
        recs = read_jsonl_safe(p)
        for var in ("paper", "research"):
            add(p.stem, var, [r for r in recs if r.get("prompt_variant", "paper") == var])
    for p in sorted((W.OUT / "raw_paperprompt").glob("*.jsonl")):
        add(p.stem, "paper", C.read_jsonl(p))
    probe = RES / "refusal_probe_api_2026-12-09.json"
    if probe.exists():
        import json
        recs = [dict(job_id=f"probe-{i}", attempt=0, refusal=W.is_refusal(r.get("text") or ""),
                     domain=r["domain"], veracity=r["v"])
                for i, r in enumerate(json.load(open(probe))) if r["model"] == "gpt-oss-120b"]
        add("gpt-oss-120b", "paper", recs)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "refusal_paperprompt.csv", index=False)
    return out


if __name__ == "__main__":
    RES.mkdir(parents=True, exist_ok=True)
    g, f, d = gen_rows()
    try:
        g = pd.concat([pd.DataFrame([chatgpt_row()]), g], ignore_index=True)
    except Exception as e:  # noqa: BLE001
        print("chatgpt row skipped:", e)
    rp = refusal_by_prompt()
    fk = rp[(rp.domain == "all") & (rp.veracity == "fake")].pivot_table(
        index="generator", columns="variant", values="refusal_first")
    for var in fk.columns:
        g[f"refusal_{var}_fake"] = g.generator.map(fk[var])
    g.to_csv(RES / "gen_stats.csv", index=False)
    print(rp[rp.veracity == "fake"].pivot_table(index=["generator", "variant"], columns="domain",
                                                values="refusal_first").round(2).to_string())
    f.to_csv(RES / "signal_families.csv", index=False)
    d.to_csv(RES / "refusal_by_domain.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(g.round(3).to_string())
    print(d.pivot_table(index="generator", columns=["veracity", "domain"], values="refusal_first").round(2)
          .to_string())
