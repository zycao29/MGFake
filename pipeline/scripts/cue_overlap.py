"""Which words make an article look 'fake' to each generator's in-generator TF-IDF+LR detector?

Top-K positive (fake) coefficients per generator, pairwise Jaccard overlap -> results/cue_overlap.csv,
results/fake_cues.csv.
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_common as D  # noqa: E402
from det_tfidf import prep_all  # noqa: E402

K = 40


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    df = D.load()
    df = df[df.split != "test"]
    P = dict(zip(df.text, prep_all(list(df.text))))
    cues = {}
    for g, x in df.groupby("generator"):
        vec = TfidfVectorizer(min_df=3, sublinear_tf=True)
        X = vec.fit_transform([P[t] for t in x.text])
        clf = LogisticRegression(max_iter=2000, C=4.0).fit(X, x.y_fake.values)
        vocab = np.array(vec.get_feature_names_out())
        cues[g] = list(vocab[np.argsort(-clf.coef_[0])[:K]])
    pd.DataFrame(cues).to_csv(D.RES / "fake_cues.csv", index=False)
    rows = [dict(a=a, b=b, jaccard=len(set(cues[a]) & set(cues[b])) / len(set(cues[a]) | set(cues[b])))
            for a, b in itertools.combinations(sorted(cues), 2)]
    ov = pd.DataFrame(rows)
    ov.to_csv(D.RES / "cue_overlap.csv", index=False)
    print(pd.DataFrame(cues).head(15).to_string())
    print(ov.sort_values("jaccard").to_string())


if __name__ == "__main__":
    main()
