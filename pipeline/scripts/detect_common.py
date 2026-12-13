"""Benchmark protocols shared by all detectors.

Veracity (Tag, AI-written articles only; core set, 2,500 per generator):
  in       train on generator g, test on g                      (the paper's setting)
  chatgpt  train on the paper's gpt-3.5 corpus, test on every g   (the 2024 resource as training data)
  small    train on the five 7-8B generators, test on every g
  logo     train on every generator except g, test on g           (unseen generator)
Provenance (Generated_By, human vs AI; politics / health / entertainment / sci-tech):
  p_chatgpt  train human vs ChatGPT, test human vs every g
  p_logo     train human vs every generator except g, test human vs g
Text = Title + newline + Body.  Paraphrase robustness: the same test rows with the
paper's 50 % paraphrased bodies (Body_para where Modified).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402

RES = W.BASE / "results"
PROV_DOMAINS = ["politics", "health_and_medicine", "entertainment_and_celebrities", "science_and_technology"]


def _release(internal: str, public: str) -> Path:
    """The internal build (build_corpus.py) if present, else the released file of the same content."""
    p = W.RELEASE / internal
    return p if p.exists() else W.RELEASE / public


def load(core=True) -> pd.DataFrame:
    df = pd.read_parquet(_release("corpus_core.parquet" if core else "corpus_full.parquet",
                                  "mgfake_core.parquet" if core else "mgfake.parquet"))
    if "clean" in df:
        df = df[(df.generator != "human") & df.clean]
    df["text"] = df.Title.fillna("") + "\n" + df.Body.fillna("")
    df["text_para"] = np.where(df.Modified, df.Title.fillna("") + "\n" + df.Body_para.fillna(""), df.text)
    df["y_fake"] = (~df.tag.astype(bool)).astype(int)
    n = df.groupby("generator").size()
    keep = n[n >= int(__import__("os").environ.get("MIN_CORE", 2000))].index
    return df[df.generator.isin(keep)].reset_index(drop=True)


def load_human(n_per_domain_train: int = 2500, seed: int = 0) -> pd.DataFrame:
    if (W.RELEASE / "corpus_full.parquet").exists():
        full = pd.read_parquet(W.RELEASE / "corpus_full.parquet", filters=[("generator", "==", "human")])
    else:
        full = pd.read_parquet(W.RELEASE / "human.parquet")
    full["text"] = full.Title.fillna("") + "\n" + full.Body.fillna("")
    full["text_para"] = full.text
    full["y_fake"] = (~full.tag.astype(bool)).astype(int)
    parts = []
    for (d, s), x in full.groupby(["domain", "split"]):
        cap = {"train": n_per_domain_train, "val": n_per_domain_train // 7,
               "test": n_per_domain_train * 2 // 7}[s]
        parts.append(x.sample(n=min(cap, len(x)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def generators(df) -> list[str]:
    order = ["chatgpt-3.5", "llama3.1-8b", "qwen3-8b", "mistral-7b-v0.3", "granite3.3-8b", "falcon3-7b"]
    rest = sorted(g for g in df.generator.unique() if g not in order)
    return [g for g in order if g in set(df.generator)] + rest


SMALL = ["llama3.1-8b", "qwen3-8b", "mistral-7b-v0.3", "granite3.3-8b", "falcon3-7b"]


def veracity_tasks(df, protocols=("in", "chatgpt", "small", "logo"), only=None):
    """Yields (protocol, train_name, train_df, val_df, {test_gen: test_df}).
    only: restrict the per-generator protocols (in, logo) to these test generators."""
    gens = generators(df)
    per_gen = [g for g in gens if not only or g in only]
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    tests = {g: te[te.generator == g] for g in gens}
    if "in" in protocols:
        for g in per_gen:
            yield "in", g, tr[tr.generator == g], va[va.generator == g], {g: tests[g]}
    if "chatgpt" in protocols:
        yield "chatgpt", "chatgpt-3.5", tr[tr.generator == "chatgpt-3.5"], va[va.generator == "chatgpt-3.5"], tests
    if "small" in protocols:
        yield "small", "7-8B", tr[tr.generator.isin(SMALL)], va[va.generator.isin(SMALL)], tests
    if "logo" in protocols:
        for g in per_gen:
            yield "logo", f"all-but-{g}", tr[tr.generator != g], va[va.generator != g], {g: tests[g]}


def provenance_tasks(df, hu, protocols=("p_chatgpt", "p_logo")):
    """AI rows get y=1 (AI-written), human rows y=0.  Restricted to PROV_DOMAINS."""
    ai = df[df.domain.isin(PROV_DOMAINS)].copy()
    ai["y_ai"] = 1
    hu = hu.copy()
    hu["y_ai"] = 0
    gens = generators(ai)
    htr, hva, hte = (hu[hu.split == s] for s in ("train", "val", "test"))
    atr, ava, ate = (ai[ai.split == s] for s in ("train", "val", "test"))
    tests = {g: pd.concat([hte, ate[ate.generator == g]]) for g in gens}
    if "p_chatgpt" in protocols:
        yield ("p_chatgpt", "chatgpt-3.5", pd.concat([htr, atr[atr.generator == "chatgpt-3.5"]]),
               pd.concat([hva, ava[ava.generator == "chatgpt-3.5"]]), tests)
    if "p_logo" in protocols:
        for g in gens:
            yield ("p_logo", f"all-but-{g}", pd.concat([htr, atr[atr.generator != g]]),
                   pd.concat([hva, ava[ava.generator != g]]), {g: tests[g]})


def save_preds(detector: str, rows: list[dict]):
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"preds_{detector}.parquet"
    new = pd.DataFrame(rows)
    if out.exists():
        old = pd.read_parquet(out)
        key = ["protocol", "train", "test_gen", "variant"]
        done = set(map(tuple, new[key].drop_duplicates().values))
        old = old[[tuple(r) not in done for r in old[key].values]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_parquet(out, index=False)


def pred_rows(protocol, train, test_gen, variant, test_df, score, label_col="y_fake"):
    return [dict(protocol=protocol, train=train, test_gen=test_gen, variant=variant, job_id=j,
                 generator=g, domain=d, y=int(y), score=float(s))
            for j, g, d, y, s in zip(test_df.job_id, test_df.generator, test_df.domain,
                                     test_df[label_col], score)]
