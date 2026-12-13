"""Numbers for generation_v2.  Writes results/*.csv and RESULTS.md (auto-generated;
do not edit by hand -- rerun this script).

A1  yield: generated / refused / dropped (by reason) / selected, paraphrase acceptance
A2  signal audit: share of articles with each signal, raw model output vs release,
    by generator x Tag (original ChatGPT corpus as released, for reference)
A3  length and headline uniqueness
F1  in-generator Tag accuracy, 5-fold CV            (paper Table 3 analogue)
F2  cross-generator Tag transfer matrix (SVM)
F3  generator attribution, 6-way macro-F1

Detection pipeline = paper sections 3.3-3.5: Title+Body, URL / non-alphanumeric
removal, lower-casing, stop-word removal, WordNet lemmatisation, TF-IDF, LinearSVC.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean as K  # noqa: E402
import common as C  # noqa: E402

RES = C.GEN / "results"
SHORT = {"chatgpt": "ChatGPT-3.5 (orig.)", "llama3.1-8b": "Llama-3.1-8B",
         "qwen3-8b": "Qwen3-8B", "mistral-7b-v0.3": "Mistral-7B-v0.3",
         "granite3.3-8b": "Granite-3.3-8B", "falcon3-7b": "Falcon3-7B"}
DSHORT = {"politics": "Politics", "health_and_medicine": "Health",
          "entertainment_and_celebrities": "Entertain.", "science_and_technology": "Sci-Tech",
          "financial_and_economic": "Finance"}
GENS = ["chatgpt", *C.MODELS]
SEED = 0
N_DET = int(__import__("os").environ.get("N_DET", 1000))   # per generator x domain x Tag (F1-F3)


def _clean(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    s = str(x).replace("\\n", "\n")
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def load_chatgpt() -> pd.DataFrame:
    fr = []
    for d in C.DOMAINS:
        df = pd.read_excel(C.ORIG_AI / f"ai_{d}_news.xlsx")
        fr.append(pd.DataFrame(dict(gen="chatgpt", domain=d, Title=df.Title.map(_clean),
                                    Body=df.Body.map(_clean), tag=df.Tag.astype(bool))))
    return pd.concat(fr, ignore_index=True)


def load_release(paraphrased: bool = False) -> pd.DataFrame:
    sub = "50__paraphrased_data" if paraphrased else "original_data"
    fr = []
    for m in C.MODELS:
        for d in C.DOMAINS:
            p = C.RELEASE / m / sub / f"ai_{d}_news.xlsx"
            if p.exists():
                df = pd.read_excel(p)
                fr.append(pd.DataFrame(dict(gen=m, domain=d, Title=df.Title.map(_clean),
                                            Body=df.Body.map(_clean), tag=df.Tag.astype(bool),
                                            Modified=df.get("Modified", False))))
    return pd.concat(fr, ignore_index=True)


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(f"{v:,}" if isinstance(v, (int, np.integer)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save(df: pd.DataFrame, name: str):
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / f"{name}.csv", index=False)


# ------------------------------------------------------------------ A1 yield
def a1_yield() -> pd.DataFrame:
    rows = []
    for m in C.MODELS:
        ps = C.read_jsonl(C.OUT / "parsed" / f"{m}.jsonl")
        if not ps:
            continue
        why = Counter(r for x in ps for r in filter(None, x["drop_reason"].split(";")))
        pp = C.read_jsonl(C.OUT / "parsed_paraphrase" / f"{m}.jsonl")
        sel = C.read_jsonl(C.SELECTED / f"{m}.jsonl")
        rows.append(dict(
            generator=SHORT[m], generated=len(ps),
            refusal=why["refusal"],
            refusal_rate_fake=np.mean([x["refusal"] for x in ps if not x["tag"]]),
            refusal_rate_true=np.mean([x["refusal"] for x in ps if x["tag"]]),
            truncated=why["truncated"],
            parse_or_short=why["parse_fail"] + why["too_short"] + why["non_english"],
            exact_dup=why["exact_dup"], signal=why["signal"],
            clean=sum(x["clean"] for x in ps), clean_rate=np.mean([x["clean"] for x in ps]),
            released=len(sel),
            para_sent=len(pp), para_ok=sum(x["Modified"] for x in pp),
            modified_share=np.mean([x.get("Modified", False) for x in sel]) if sel else np.nan))
    df = pd.DataFrame(rows)
    save(df, "A1_yield")
    return df


def a1b_refusal() -> pd.DataFrame:
    """Refusal rate per generator x domain x veracity (share of generated jobs)."""
    rows = []
    for m in C.MODELS:
        ps = C.read_jsonl(C.OUT / "parsed" / f"{m}.jsonl")
        for d in C.DOMAINS:
            r = {"generator": SHORT[m], "domain": DSHORT[d]}
            for v in C.VERACITIES:
                xs = [x["refusal"] for x in ps if x["domain"] == d and x["veracity"] == v]
                r[v] = float(np.mean(xs)) if xs else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    save(df, "A1b_refusal_by_cell")
    return df


# ------------------------------------------------------------------ A2 signal audit
FAMS = list(K.SIGNALS) + ["title_label"]


def _audit_rows(gen, titles, bodies, tags, stage):
    out = []
    for t, b, g in zip(titles, bodies, tags):
        h = set(K.audit(t, b))
        out.append(dict(gen=gen, stage=stage, tag=bool(g), **{f: f in h for f in FAMS},
                        any=bool(h), any_nonmd=bool(h - {"markdown"})))
    return out


def a2_signals(gpt: pd.DataFrame, rel: pd.DataFrame, relp: pd.DataFrame) -> pd.DataFrame:
    rows = _audit_rows("chatgpt", gpt.Title, gpt.Body, gpt.tag, "as released")
    # row-level flags for the original ChatGPT corpus (row = 0-based row of its xlsx)
    flags = gpt.assign(signals=[";".join(K.audit(t, b)) for t, b in zip(gpt.Title, gpt.Body)])
    flags = flags.assign(row=flags.groupby("domain").cumcount())
    flags[flags.signals != ""][["domain", "row", "tag", "signals", "Title"]].to_csv(
        RES / "chatgpt_original_signal_flags.csv", index=False)
    for m in C.MODELS:
        ps = C.read_jsonl(C.OUT / "parsed" / f"{m}.jsonl")
        ps = [x for x in ps if x["parse_ok"] and not x["refusal"]]
        rows += _audit_rows(m, [x["Title"] for x in ps], [x["Body_raw"] for x in ps],
                            [x["tag"] for x in ps], "raw output")
        r = rel[rel.gen == m]
        rows += _audit_rows(m, r.Title, r.Body, r.tag, "release")
        r = relp[(relp.gen == m) & relp.Modified.astype(bool)]
        rows += _audit_rows(m, r.Title, r.Body, r.tag, "release (paraphrased rows)")
    df = pd.DataFrame(rows)
    g = df.groupby(["gen", "stage", "tag"])
    tab = (g[FAMS + ["any", "any_nonmd"]].mean() * 100).reset_index()
    tab.insert(3, "n", g.size().values)
    tab["gen"] = tab.gen.map(SHORT)
    tab["tag"] = tab.tag.map({False: "fake", True: "true"})
    save(tab, "A2_signal_audit")
    return tab


# ------------------------------------------------------------------ A3 length / headlines
def a3_shape(gpt: pd.DataFrame, rel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g, s in pd.concat([gpt, rel]).groupby("gen", sort=False):
        nw = s.Body.map(lambda x: len(x.split()))
        rows.append(dict(generator=SHORT[g], n=len(s), median_words=float(nw.median()),
                         p10=float(nw.quantile(.1)), p90=float(nw.quantile(.9)),
                         unique_title_rate=s.Title.str.lower().str.strip().nunique() / len(s)))
    df = pd.DataFrame(rows)
    save(df, "A3_shape")
    return df


# ------------------------------------------------------------------ F1..F3
_URLX = re.compile(r"https?://\S+|www\.\S+")
_NONAL = re.compile(r"[^a-z0-9\s]")


def make_prep():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    try:
        import nltk
        nltk.data.path.insert(0, str(C.ROOT / ".nltk_data"))
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer(); lem.lemmatize("tests")
        lem = lru_cache(maxsize=None)(lem.lemmatize)
    except Exception as e:                       # pragma: no cover
        print(f"[warn] no lemmatiser: {e}"); lem = lambda w: w  # noqa: E731

    def prep(text: str) -> str:
        t = _NONAL.sub(" ", _URLX.sub(" ", text.lower()))
        return " ".join(lem(w) for w in t.split() if w not in ENGLISH_STOP_WORDS)
    return prep


def vec():
    from sklearn.feature_extraction.text import TfidfVectorizer
    return TfidfVectorizer(min_df=2, max_df=0.95, sublinear_tf=True)


def svm():
    from sklearn.svm import LinearSVC
    return LinearSVC(C=1.0)


def balanced(df, n, by=("gen", "domain", "tag")):
    return pd.concat([g.sample(min(n, len(g)), random_state=SEED)
                      for _, g in df.groupby(list(by))], ignore_index=True)


def detection(gpt: pd.DataFrame, rel: pd.DataFrame):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    pool = balanced(pd.concat([gpt.drop_duplicates(["Title", "Body"]), rel]), N_DET)
    prep = make_prep()
    pool["X"] = [prep(f"{t} {b}") for t, b in zip(pool.Title, pool.Body)]
    f1r, f2r, f3r = [], [], []
    for d in C.DOMAINS:
        sub = pool[pool.domain == d]
        data = {g: (np.array(s.X.tolist(), dtype=object), s.tag.values.astype(int))
                for g, s in sub.groupby("gen")}
        for g, (X, y) in data.items():                       # F1
            pred = cross_val_predict(make_pipeline(vec(), svm()), X, y,
                                     cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
            f1r.append(dict(generator=SHORT[g], domain=DSHORT[d], n=len(y),
                            acc=accuracy_score(y, pred)))
        for gtr, (Xtr, ytr) in data.items():                 # F2
            v = vec(); c = svm().fit(v.fit_transform(Xtr), ytr)
            for gte, (Xte, yte) in data.items():
                if gte == gtr:
                    acc = next(r["acc"] for r in f1r if r["generator"] == SHORT[gtr]
                               and r["domain"] == DSHORT[d])
                else:
                    acc = accuracy_score(yte, c.predict(v.transform(Xte)))
                f2r.append(dict(domain=DSHORT[d], train=SHORT[gtr], test=SHORT[gte], acc=acc))
        s = sub.groupby("gen").sample(n=sub.groupby("gen").size().min(),   # F3
                                      random_state=SEED)
        X = np.array(s.X.tolist(), dtype=object); y = s.gen.map(GENS.index).values
        ngen = s.gen.nunique()
        pred = cross_val_predict(make_pipeline(vec(), svm()), X, y,
                                 cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
        f3r.append(dict(domain=DSHORT[d], n_generators=ngen, n_per_generator=len(s) // ngen,
                        macro_f1=f1_score(y, pred, average="macro"), chance=1 / ngen))
    f1, f2, f3 = pd.DataFrame(f1r), pd.DataFrame(f2r), pd.DataFrame(f3r)
    save(f1, "F1_tag_in_generator"); save(f2, "F2_tag_transfer"); save(f3, "F3_attribution")
    return f1, f2, f3


# ------------------------------------------------------------------ report
def main():
    gpt = load_chatgpt()
    rel = load_release()
    relp = load_release(paraphrased=True)
    a1 = a1_yield()
    a1b = a1b_refusal()
    a2 = a2_signals(gpt, rel, relp)
    a3 = a3_shape(gpt, rel)
    f1, f2, f3 = detection(gpt, rel)

    L = ["# generation_v2 — RESULTS (auto-generated by `scripts/analyze.py`; do not edit)\n"]
    L += ["## A1. Yield\n", md_table(a1), "\n`signal` = parsed, non-refused articles excluded "
          "because Title+Body still contained a signal after stripping (see A2); they were "
          "replaced by further generations of the same cell.\n"]
    nz = a1b[(a1b.fake > 0) | (a1b.true > 0)]
    L += ["### A1b. Refusal rate by cell (rows with any refusal)\n",
          md_table(nz, "{:.3f}") if len(nz) else "No refusals.", ""]
    head = a2[["gen", "stage", "tag", "n", "any", "any_nonmd", "fiction_word", "self_reference",
               "disclaimer", "trailer", "placeholder", "markdown"]]
    L += ["## A2. Signal audit (% of articles with >=1 hit)\n",
          "`any_nonmd` = any signal except markdown. Raw output = Title + Body exactly as the "
          "model wrote it (after Title/Body parsing). Full family breakdown in "
          "`results/A2_signal_audit.csv`.\n", md_table(head, "{:.1f}")]
    L += ["\n## A3. Length and headline uniqueness (release, original_data)\n", md_table(a3, "{:.3f}")]
    piv = f2.groupby(["train", "test"]).acc.mean().unstack()
    order = [SHORT[g] for g in GENS if SHORT[g] in set(f1.generator)]
    piv = piv.loc[order, order].reset_index().rename(columns={"train": "train \\ test"})
    L += ["\n## F1. In-generator Tag accuracy (SVM, 5-fold CV, "
          f"{N_DET} per domain x Tag)\n",
          md_table(f1.pivot(index="generator", columns="domain", values="acc")
                   .loc[order, list(DSHORT.values())].reset_index())]
    L += ["\n## F2. Tag transfer, mean over 5 domains (row = train, column = test)\n",
          md_table(piv)]
    L += ["\n## F3. Generator attribution (6-way, SVM, 5-fold CV)\n", md_table(f3)]
    (C.GEN / "RESULTS.md").write_text("\n".join(L) + "\n")
    print("wrote", C.GEN / "RESULTS.md")


if __name__ == "__main__":
    main()
