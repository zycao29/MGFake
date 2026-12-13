"""Assemble every generator (and the human side) into one table with shared splits.

  python build_corpus.py            -> release/corpus_full.parquet, release/corpus_core.parquet

Generators
  chatgpt-3.5   the paper's released gpt-3.5-turbo corpus (AI-Generated/), re-cleaned here
                with the same strip + fragment deletion + audit as every other generator
  v2 models     generation_v2/outputs/selected/*.jsonl  (7-8B, local vLLM), re-audited
  new models    pipeline/outputs/selected/*.jsonl  (>= 15B, Data Lab API / local)
Human           Human-Generated/ (the paper's human corpora), as released

Splits: 70/10/20 by sha1(job_id), so the same prompt (job_id) sits in the same split
for every generator; ChatGPT and human rows are split by a hash of their text.

Core benchmark: the first CORE_N clean rows per (domain, Tag) of every generator in plan
order (ChatGPT: a seeded sample), i.e. 2,500 matched articles per generator.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean2  # noqa: E402
import wcommon as W  # noqa: E402
from wcommon import C, K  # noqa: E402

CORE_N = W.CORE_N
V2_MODELS = {  # key -> (display name, vendor, params)
    "llama3.1-8b": ("Llama-3.1-8B", "Meta", "8B"),
    "qwen3-8b": ("Qwen3-8B", "Alibaba", "8B"),
    "mistral-7b-v0.3": ("Mistral-7B-v0.3", "Mistral AI", "7B"),
    "granite3.3-8b": ("Granite-3.3-8B", "IBM", "8B"),
    "falcon3-7b": ("Falcon3-7B", "TII", "7B"),
}
V2_SELECTED = W.ROOT / "generation_v2" / "outputs" / "selected"


def split_of(key: str) -> str:
    h = int(hashlib.sha1(f"split-{key}".encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 80 else "test")


def _s(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return re.sub(r"\n{3,}", "\n\n", str(x).replace("\\n", "\n")).strip()


def load_chatgpt() -> pd.DataFrame:
    rows = []
    for d in C.DOMAINS:
        o = pd.read_excel(C.ORIG_AI / f"ai_{d}_news.xlsx")
        p = pd.read_excel(W.ROOT / "AI-Generated" / "50__paraphrased_data" / f"ai_{d}_news.xlsx")
        p = p.drop_duplicates("Title")
        pmap = {t: (b, m) for t, b, m in zip(p.Title.map(_s), p.Body.map(_s), p.Modified)}
        for i, (t, b, tag) in enumerate(zip(o.Title.map(_s), o.Body.map(_s), o.Tag)):
            body, head, tail = K.clean_article(b)
            body2, edits, st = clean2.delete_signals(t, body)
            pb, mod = pmap.get(t, ("", False))
            pb2, pst = "", "none"
            if mod and pb and pb != b:
                pbc, _, _ = K.clean_article(pb)
                pb2, _, pst = clean2.delete_signals(t, pbc)
                if pst.startswith("drop"):
                    pb2 = ""
            rows.append(dict(generator="chatgpt-3.5", domain=d, tag=bool(tag), job_id=f"chatgpt-{d}-{i:05d}",
                             idx=i, subject="", Title=t, Body=body2, Body_para=pb2 or "",
                             Modified=bool(pb2), raw_signal=bool(K.audit(t, b)),
                             edited=bool(edits) or bool(head or tail), clean=not st.startswith("drop")
                             and bool(t) and len(body2.split()) >= 60))
    df = pd.DataFrame(rows)
    df["split"] = [split_of(f"{t}|{b[:80]}") for t, b in zip(df.Title, df.Body)]
    return df


def _clean_sel(r: dict) -> dict:
    body2, edits, st = clean2.delete_signals(r["Title"], r["Body"])
    pb = r.get("Body_paraphrased") or ""
    mod = bool(r.get("Modified")) and bool(pb)
    pb2 = ""
    if mod:
        pb2, _, pst = clean2.delete_signals(r["Title"], pb)
        if pst.startswith("drop"):
            pb2, mod = "", False
    return dict(domain=r["domain"], tag=bool(r["tag"]), job_id=r["job_id"],
                idx=int(r["job_id"].rsplit("-", 1)[1]), subject=r["subject"],
                Title=r["Title"], Body=body2, Body_para=pb2, Modified=mod,
                raw_signal=bool(r.get("signals_raw") or r.get("signals")),
                edited=bool(r.get("edits")) or bool(edits) or bool(r.get("stripped_head"))
                or bool(r.get("stripped_tail")),
                clean_status=st, clean=not st.startswith("drop"))


def load_selected(path: Path, gen: str) -> pd.DataFrame:
    from multiprocessing import Pool
    rows = C.read_jsonl(path)
    if gen in W.API_MODELS:                    # attach paraphrases from raw_paraphrase/ (the API
        import post                            # runs re-select continuously, so do it here)
        post.attach_para(gen, rows)
    with Pool(32) as pool:
        out = pool.map(_clean_sel, rows, chunksize=64)
    df = pd.DataFrame(out)
    df.insert(0, "generator", gen)
    df["split"] = [split_of(j) for j in df.job_id]
    return df


def backfill_v2(df: pd.DataFrame, gen: str, parsed: Path | None = None) -> pd.DataFrame:
    """v2 rows dropped by the stricter audit (reader advice) are replaced by the next clean,
    unreleased v2 generations of the same cell (generation_v2/outputs/parsed), so the model keeps
    the source study's per-cell size.  Replacements have no paraphrase (Modified False)."""
    need = {}
    for d in C.DOMAINS:
        for t in (False, True):
            have = int(((df.domain == d) & (df.tag == t) & df.clean).sum())
            if have < C.TARGET[d]:
                need[(d, t)] = C.TARGET[d] - have
    if not need:
        return df
    used = set(df.job_id)
    parsed = parsed or W.ROOT / "generation_v2" / "outputs" / "parsed" / f"{gen}.jsonl"
    pool = [r for r in C.read_jsonl(parsed)
            if r.get("clean") and r["job_id"] not in used and (r["domain"], bool(r["tag"])) in need]
    pool.sort(key=lambda r: int(r["job_id"].rsplit("-", 1)[1]))
    add = []
    for r in pool:
        k = (r["domain"], bool(r["tag"]))
        if need.get(k, 0) <= 0:
            continue
        x = _clean_sel(dict(r, Modified=False, Body_paraphrased=""))
        if x["clean"]:
            x["backfill"] = True
            add.append(x)
            need[k] -= 1
    if add:
        a = pd.DataFrame(add)
        a.insert(0, "generator", gen)
        a["split"] = [split_of(j) for j in a.job_id]
        df = pd.concat([df, a], ignore_index=True)
    print(f"[backfill] {gen}: +{len(add)}, still short {sum(v for v in need.values() if v > 0)}", flush=True)
    return df


def load_human() -> pd.DataFrame:
    files = {"politics": ["human_politics_news.xlsx"],
             "health_and_medicine": ["health/human_covid_19_rumor_news.xlsx",
                                     "health/human_general_health_news.xlsx"],
             "entertainment_and_celebrities": ["human_entertainment_and_celebrities_news.xlsx"],
             "science_and_technology": ["human_science_and_technology_news.xlsx"]}
    rows = []
    for d, fs in files.items():
        for f in fs:
            o = pd.read_excel(C.ORIG_HUMAN / f)
            for i, (t, b, tag) in enumerate(zip(o.Title.map(_s), o.Body.map(_s), o.Tag)):
                rows.append(dict(generator="human", domain=d, tag=bool(tag), job_id=f"human-{Path(f).stem}-{i:05d}",
                                 idx=i, subject=Path(f).stem, Title=t, Body=b, Body_para="", Modified=False,
                                 raw_signal=False, edited=False, clean=bool(b.strip())))
    df = pd.DataFrame(rows)
    df = df[df.clean].drop_duplicates(["Title", "Body"])
    df["split"] = [split_of(f"{t}|{b[:80]}") for t, b in zip(df.Title, df.Body)]
    return df


def group_of(gen: str) -> str:
    if gen == "human":
        return "human"
    if gen == "chatgpt-3.5":
        return "2023 API"
    return "7-8B" if gen in V2_MODELS else ">=15B"


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = [load_chatgpt()]
    for m in V2_MODELS:
        parts.append(backfill_v2(load_selected(V2_SELECTED / f"{m}.jsonl", m), m))
    for p in sorted(W.SELECTED.glob("*.jsonl")):
        if p.stat().st_size and p.stem in W.API_MODELS:
            parts.append(backfill_v2(load_selected(p, p.stem), p.stem, W.PARSED / p.name))
    ai = pd.concat(parts, ignore_index=True)
    hu = load_human()
    full = pd.concat([ai, hu], ignore_index=True)
    full["group"] = full.generator.map(group_of)
    full["veracity"] = np.where(full.tag, "true", "fake")
    # core: CORE_N per generator x domain x Tag in plan order (ChatGPT: seeded sample)
    # balanced per generator x domain: if a model refused most fake prompts of a domain, the
    # same number of its true articles is kept, so topic cannot stand in for the label
    core = []
    for (g, d), xd in ai[ai.clean].groupby(["generator", "domain"]):
        k = min(CORE_N, *(int((xd.tag == t).sum()) for t in (False, True)))
        for t, x in xd.groupby("tag"):
            x = x.sample(frac=1, random_state=0) if g == "chatgpt-3.5" else x.sort_values("idx")
            core.append(x.head(k))
    core = pd.concat(core, ignore_index=True)
    core["group"] = core.generator.map(group_of)
    core["veracity"] = np.where(core.tag, "true", "fake")
    W.RELEASE.mkdir(parents=True, exist_ok=True)
    full.to_parquet(W.RELEASE / "corpus_full.parquet", index=False)
    core.to_parquet(W.RELEASE / "corpus_core.parquet", index=False)
    return full, core


if __name__ == "__main__":
    full, core = build()
    print(full.groupby(["group", "generator"]).size().to_string())
    print(core.groupby(["generator", "split"]).size().unstack().to_string())
    print("chatgpt raw signal rows:", int(full[full.generator == "chatgpt-3.5"].raw_signal.sum()),
          " not clean after deletion:", int((~full[full.generator == "chatgpt-3.5"].clean).sum()))
