"""Write paper/tab_generators.tex and paper/tab_bench.tex from results/ (no hand-copied numbers).

  ../.venv/bin/python scripts/make_paper_assets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
import det_metrics as M  # noqa: E402

RES = W.BASE / "results"
PAPER = W.BASE / "paper"
ROWS = [  # key, name, developer, params, serving (not printed)
    ("chatgpt-3.5", "gpt-3.5-turbo$^\\dagger$", "OpenAI", "--", "API"),
    ("llama3.1-8b", "Llama-3.1-8B", "Meta", "8B", "local"),
    ("qwen3-8b", "Qwen3-8B", "Alibaba", "8B", "local"),
    ("mistral-7b-v0.3", "Mistral-7B-v0.3", "Mistral AI", "7B", "local"),
    ("granite3.3-8b", "Granite-3.3-8B", "IBM", "8B", "local"),
    ("falcon3-7b", "Falcon3-7B", "TII", "7B", "local"),
    ("phi-4", "Phi-4", "Microsoft", "14.7B", "local"),
    ("qwen3-14b", "Qwen3-14B", "Alibaba", "14.8B", "local"),
    ("gemma4-26b", "Gemma-4-26B-A4B", "Google", "26B MoE", "API+OG"),
    ("gpt-oss-20b", "gpt-oss-20b", "OpenAI", "21B MoE", "API+OG"),
    ("qwen3.6-35b", "Qwen3.6-35B-A3B", "Alibaba", "35B MoE", "API+OG"),
    ("qwen4-35b", "Qwen4-35B-A3B", "Alibaba", "35B MoE", "API+OG"),
]
SMALL = ["llama3.1-8b", "qwen3-8b", "mistral-7b-v0.3", "granite3.3-8b", "falcon3-7b"]
LARGE = ["phi-4", "qwen3-14b", "gemma4-26b", "gpt-oss-20b", "qwen3.6-35b", "qwen4-35b"]


def pct(x, d=1):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{d}f}"


def tab_generators():
    g = pd.read_csv(RES / "gen_stats.csv").set_index("generator")
    full = pd.read_parquet(W.RELEASE / "corpus_full.parquet", columns=["generator", "clean", "Modified"])
    full = full[full.clean]
    n = full.groupby("generator").size()
    para = full.groupby("generator").Modified.mean()
    rp = pd.read_csv(RES / "refusal_paperprompt.csv")
    rp = rp[(rp.veracity == "fake")]

    def ref(k, var, dom="all"):
        x = rp[(rp.generator == k) & (rp.variant == var) & (rp.domain == dom)]
        return x.refusal_first.iloc[0] if len(x) else np.nan

    L = [r"\begin{table*}[t]",
         r"\caption{The twelve generators of \corpus. \emph{Refused}: share of fake-news prompts whose first answer "
         r"was a refusal, with the base prompt and with the purpose sentence (\S\ref{sec:build}). "
         r"\emph{Self-discl.}: raw articles (fake / true) that call themselves fictional, fabricated or "
         r"AI-written or advise the reader to verify them. \emph{Edited}: released articles with at least one excised "
         r"span (leakage control). \emph{Para}: articles with a paraphrase view. $^\dagger$From \citet{nanabala2024unmasking}, "
         r"re-cleaned.}",
         r"\label{tab:gen}", r"\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{lllrrrrrrr}", r"\toprule",
         r"Generator & Developer & Size & Articles & \multicolumn{2}{c}{Refused (\%)} & "
         r"Self-discl. (\%) & Edited & Para & Words \\",
         r"\cmidrule(lr){5-6}",
         r" & & & & base & purpose & fake / true & (\%) & (\%) & \\", r"\midrule"]
    for k, name, dev, par, srv in ROWS:
        r = g.loc[k]
        a, b = ref(k, "paper"), ref(k, "research")
        mw = "--" if pd.isna(r.get("median_words")) else f"{int(r.median_words)}"
        L.append(f"{name} & {dev} & {par} & {n.get(k, 0):,} & {pct(a, 1)} & {pct(b, 1)} & "
                 f"{pct(r.raw_selfdisc_fake)} / {pct(r.raw_selfdisc_true)} & {pct(r.get('edited_share'))} & "
                 f"{pct(para.get(k), 1)} & {mw} \\\\")
        if k in ("chatgpt-3.5", "falcon3-7b"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PAPER / "tab_generators.tex").write_text("\n".join(L) + "\n")


def tab_bench():
    T = {d: M.table(d) for d in ("tfidf_lr", "mdfend", "arg", "llm_judge", "binoculars")}
    ALL = [k for k, *_ in ROWS]

    def v(det, proto, gens, var="orig", metric="acc"):
        t = T[det]
        y = t[(t.protocol == proto) & t.test_gen.isin(gens) & (t.variant == var)]
        return f"{y[metric].mean():.3f}".lstrip("0") if len(y) else "--"

    cols = [(ALL, "orig"), (SMALL, "orig"), (LARGE, "orig"), (["qwen4-35b"], "orig"), (LARGE, "para")]
    L = [r"\begin{table}[t]",
         r"\caption{Veracity accuracy (prompted fake vs.\ true; chance 0.5) on the core test split, averaged over "
         r"the test generators of each group: all twelve, the five 7--8B, the six $\geq$14B, the hardest single "
         r"generator (Qwen4-35B), and the $\geq$14B group with paraphrased bodies (\textsc{Para}).}",
         r"\label{tab:bench}", r"\small", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
         r"Train on & Detector & All & 7--8B & $\geq$14B & Qwen4 & \textsc{Para} \\", r"\midrule"]
    dets = [("tfidf_lr", "TF-IDF+LR"), ("mdfend", "MDFEND"), ("arg", "ARG")]
    for proto, pname in (("in", "same gen."), ("small", "7--8B gens."), ("logo", "all others")):
        for i, (d, dn) in enumerate(dets):
            L.append(f"{pname if i == 0 else ''} & {dn} & " + " & ".join(v(d, proto, g, var) for g, var in cols)
                     + r" \\")
        L.append(r"\addlinespace[2pt]")
    L += [r"zero-shot & LLM judge & " + " & ".join(v("llm_judge", "zeroshot", g, var) for g, var in cols) + r" \\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_bench.tex").write_text("\n".join(L) + "\n")


def tab_pergen():
    """Per-generator view (replaces the old dot plot): veracity accuracy averaged over the three supervised
    detectors under three training sets, zero-shot judge, and Binoculars provenance AUROC."""
    sup = pd.concat([M.table(d) for d in ("tfidf_lr", "mdfend", "arg")])
    sup = sup.groupby(["test_gen", "protocol", "variant"]).acc.mean()
    J, B = M.table("llm_judge"), M.table("binoculars")

    def one(t, g, var, metric):
        y = t[(t.test_gen == g) & (t.variant == var)][metric]
        return y.iloc[0] if len(y) else np.nan

    def fmt(x):
        return f"{x:.3f}".lstrip("0")

    names = {k: n.replace(r"$^\dagger$", "") for k, n, *_ in ROWS}
    names.update({"chatgpt-3.5": "gpt-3.5-turbo", "gemma4-26b": "Gemma-4-26B", "qwen3.6-35b": "Qwen3.6-35B",
                  "qwen4-35b": "Qwen4-35B", "mistral-7b-v0.3": "Mistral-7B"})
    L = [r"\begin{table}[t]",
         r"\caption{Per-generator results. Veracity: mean accuracy of TF-IDF+LR, MDFEND and ARG per training "
         r"set (gray: includes the test generator) and of the zero-shot judge. Provenance: zero-shot Binoculars "
         r"AUROC. Bold / underlined: lowest / second lowest per column.}",
         r"\label{tab:pergen}", r"\small", r"\setlength{\tabcolsep}{3.4pt}",
         r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{Veracity (accuracy)} & \multicolumn{2}{c@{}}{Provenance} \\",
         r"\cmidrule(lr){2-6}\cmidrule(l){7-8}",
         r" & \multicolumn{4}{c}{trained on} & & \multicolumn{2}{c@{}}{Binoculars} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){7-8}",
         r"Test generator & same & 7--8B & others & \textsc{Para} & Judge & orig. & \textsc{Para} \\", r"\midrule"]
    V = {k: [sup.get((k, "in", "orig")), sup.get((k, "small", "orig")), sup.get((k, "logo", "orig")),
             sup.get((k, "logo", "para")), one(J, k, "orig", "acc"), one(B, k, "orig", "auc"),
             one(B, k, "para", "auc")] for k, *_ in ROWS}
    gray = {(k, 1) for k in SMALL}                 # test generator inside the 7-8B training set
    rank = {}
    for i in range(7):
        col = sorted((round(V[k][i], 3), k) for k, *_ in ROWS if (k, i) not in gray)
        rank[(col[0][1], i)], rank[(col[1][1], i)] = r"\textbf{%s}", r"\underline{%s}"
    for k, *_ in ROWS:
        cells = [r"\textcolor{black!40}{%s}" % fmt(x) if (k, i) in gray else rank.get((k, i), "%s") % fmt(x)
                 for i, x in enumerate(V[k])]
        L.append(f"{names[k]} & " + " & ".join(cells) + r" \\")
        if k in ("chatgpt-3.5", "falcon3-7b"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tab_pergen.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    tab_generators()
    tab_bench()
    tab_pergen()
    print((PAPER / "tab_pergen.tex").read_text())
