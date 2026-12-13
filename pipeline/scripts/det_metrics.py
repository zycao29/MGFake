"""Metrics from results/preds_<detector>.parquet.

Veracity: accuracy and macro-F1 at threshold 0.5 (classes are balanced), AUROC.
Provenance: AUROC (human test rows vs the generator's test rows) and macro-F1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402


def metrics(x: pd.DataFrame, thr: float = 0.5) -> pd.Series:
    y, s = x.y.values, x.score.values
    p = (s >= thr).astype(int)
    auc = roc_auc_score(y, s) if len(set(y)) == 2 else np.nan
    return pd.Series(dict(n=len(x), acc=(p == y).mean(), f1=f1_score(y, p, average="macro"), auc=auc))


# Binoculars: score = -B (high = AI); the paper's accuracy-optimised threshold is B = 0.9015
THRESHOLD = {"binoculars": -0.9015}


def table(det: str) -> pd.DataFrame:
    p = pd.read_parquet(D.RES / f"preds_{det}.parquet")
    thr = THRESHOLD.get(det, 0.5)
    return p.groupby(["protocol", "train", "test_gen", "variant"]).apply(
        lambda x: metrics(x, thr)).reset_index()


if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_rows", 500)
    for det in sys.argv[1:]:
        t = table(det)
        for proto, x in t.groupby("protocol"):
            print(f"== {det} / {proto}")
            print(x.pivot_table(index=["train", "test_gen"], columns="variant",
                                values=["acc", "auc"]).round(3).to_string())
