"""Basic detector: the paper's pipeline (Sec. 3.3-3.5).

Title + Body -> tokenise, drop URLs and non-alphanumerics, lower-case, remove NLTK
stop words, WordNet-lemmatise -> TF-IDF (unigrams, min_df 2) -> logistic regression.

  python det_tfidf.py [--tasks veracity,provenance]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402

os.environ.setdefault("NLTK_DATA", str(D.W.ROOT / ".nltk_data"))
_URL = re.compile(r"https?://\S+|www\.\S+")
_NONALNUM = re.compile(r"[^a-z0-9\s]")
_SW = _LEM = None


def _init():
    global _SW, _LEM
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    _SW = set(stopwords.words("english"))
    _LEM = WordNetLemmatizer()


def prep(t: str) -> str:
    if _SW is None:
        _init()
    t = _NONALNUM.sub(" ", _URL.sub(" ", t).lower())
    return " ".join(_LEM.lemmatize(w) for w in t.split() if w not in _SW)


CACHE = D.RES / "tfidf_prep_cache.parquet"


def prep_all(texts: list[str]) -> list[str]:
    keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
    cache = {}
    if CACHE.exists():
        c = pd.read_parquet(CACHE)
        cache = dict(zip(c.key, c.prep))
    todo = sorted({(k, t) for k, t in zip(keys, texts) if k not in cache})
    if todo:
        with Pool(24, initializer=_init) as p:
            out = p.map(prep, [t for _, t in todo], chunksize=64)
        cache.update({k: o for (k, _), o in zip(todo, out)})
        D.RES.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(key=list(cache), prep=list(cache.values()))).to_parquet(CACHE, index=False)
    return [cache[k] for k in keys]


def fit_predict(tr_text, tr_y, tests: dict[str, list[str]]):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
    X = vec.fit_transform(tr_text)
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(X, tr_y)
    return {k: clf.predict_proba(vec.transform(v))[:, 1] for k, v in tests.items()}


def run(tasks):
    df = D.load()
    hu = D.load_human() if "provenance" in tasks else None
    allt = list(df.text) + list(df.text_para) + (list(hu.text) if hu is not None else [])
    P = dict(zip(allt, prep_all(allt)))
    rows = []
    if "veracity" in tasks:
        for proto, trn, tr, va, tests in D.veracity_tasks(df):
            tr = pd.concat([tr, va])
            ins = {}
            for g, te in tests.items():
                ins[(g, "orig")] = [P[t] for t in te.text]
                ins[(g, "para")] = [P[t] for t in te.text_para]
            out = fit_predict([P[t] for t in tr.text], tr.y_fake.values, ins)
            for (g, var), s in out.items():
                te = tests[g]
                if var == "para":
                    te, s = te[te.Modified.values], s[te.Modified.values]
                rows += D.pred_rows(proto, trn, g, var, te, s)
            print(proto, trn, flush=True)
    if "provenance" in tasks:
        for proto, trn, tr, va, tests in D.provenance_tasks(df, hu):
            tr = pd.concat([tr, va])
            ins = {(g, "orig"): [P[t] for t in te.text] for g, te in tests.items()}
            out = fit_predict([P[t] for t in tr.text], tr.y_ai.values, ins)
            for (g, var), s in out.items():
                rows += D.pred_rows(proto, trn, g, var, tests[g], s, label_col="y_ai")
            print(proto, trn, flush=True)
    D.save_preds("tfidf_lr", rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="veracity,provenance")
    run(ap.parse_args().tasks.split(","))
