"""Audit the released corpus: every AI-written Title+Body (and paraphrased body) against the 12 signal
families -> results/release_audit.csv."""
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean2  # noqa: E402,F401  (registers reader_advice)
import wcommon as W  # noqa: E402
from wcommon import K  # noqa: E402


def hits(args):
    t, b, p = args
    return K.audit(t, b), (K.audit(t, p) if p else [])


if __name__ == "__main__":
    f = pd.read_parquet(W.RELEASE / "corpus_full.parquet")
    f = f[(f.generator != "human") & f.clean]
    with Pool(32) as pool:
        out = pool.map(hits, list(zip(f.Title, f.Body, f.Body_para.where(f.Modified, ""))), chunksize=256)
    rows = []
    for g, x in f.assign(h=[o[0] for o in out], hp=[o[1] for o in out]).groupby("generator"):
        c, cp = Counter(k for h in x.h for k in h), Counter(k for h in x.hp for k in h)
        rows.append(dict(generator=g, articles=len(x), with_hit=int(sum(bool(h) for h in x.h)),
                         paraphrases=int(x.Modified.sum()), para_with_hit=int(sum(bool(h) for h in x.hp)),
                         families=dict(c), para_families=dict(cp)))
    df = pd.DataFrame(rows)
    df.to_csv(W.BASE / "results" / "release_audit.csv", index=False)
    print(df.to_string())
