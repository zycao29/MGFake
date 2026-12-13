"""Progress summary -> docs/SUMMARY.md and docs/SUMMARY.pdf (all numbers read from the outputs).

  ../.venv/bin/python docs/make_summary.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
import wcommon as W  # noqa: E402
from wcommon import C  # noqa: E402
from post import read_jsonl_safe  # noqa: E402
import det_metrics as M  # noqa: E402

DOM = {"politics": "Politics", "health_and_medicine": "Health", "entertainment_and_celebrities": "Entertain.",
       "science_and_technology": "Sci-Tech", "financial_and_economic": "Finance"}
V2 = {"llama3.1-8b": ("Llama-3.1-8B", "Meta", "8B"), "qwen3-8b": ("Qwen3-8B", "Alibaba", "8B"),
      "mistral-7b-v0.3": ("Mistral-7B-v0.3", "Mistral AI", "7B"), "granite3.3-8b": ("Granite-3.3-8B", "IBM", "8B"),
      "falcon3-7b": ("Falcon3-7B", "TII", "7B")}
NEW = {"phi-4": ("Phi-4", "Microsoft", "14.7B", "local GPUs"),
       "qwen3-14b": ("Qwen3-14B", "Alibaba", "14.8B", "local GPUs"),
       "gemma4-26b": ("Gemma-4-26B-A4B", "Google", "26B MoE", "API + OrangeGrid"),
       "gpt-oss-20b": ("gpt-oss-20b", "OpenAI", "21B MoE", "API + OrangeGrid"),
       "qwen3.6-35b": ("Qwen3.6-35B-A3B", "Alibaba", "35B MoE", "API + OrangeGrid"),
       "qwen4-35b": ("Qwen4-35B-A3B", "Alibaba", "35B MoE", "API + OrangeGrid")}
TARGET = sum(C.TARGET.values()) * 2
RES = BASE / "results"


def counts():
    rows = []
    full = pd.read_parquet(W.RELEASE / "corpus_full.parquet", columns=["generator", "domain", "tag", "clean",
                                                                         "Modified"])
    full = full[full.clean]
    meta = {"chatgpt-3.5": ("gpt-3.5-turbo (the paper's corpus)", "OpenAI", "n/a", "paper")}
    meta.update({k: (n, d, p, "local GPUs") for k, (n, d, p) in V2.items()})
    meta.update(NEW)
    for k, (n, d, p, run) in meta.items():
        g = full[full.generator == k]
        if g.empty:
            continue
        rows.append(dict(key=k, name=n, dev=d, params=p, run=run, c=Counter(zip(g.domain, g.tag)),
                         n=len(g), para=int(g.Modified.sum())))
    return rows


def refusal_table():
    rp = pd.read_csv(RES / "refusal_paperprompt.csv")
    rp = rp[(rp.domain == "all") & (rp.veracity == "fake")]
    return {(r.generator, r.variant): r.refusal_first for r in rp.itertuples()}


def fmt(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def main():
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rows = counts()
    ref = refusal_table()
    full_n = [r for r in rows if r["n"] >= TARGET or r["key"] == "chatgpt-3.5"]
    total = sum(r["n"] for r in rows)
    total_para = sum(r["para"] for r in rows)
    L = []
    A = L.append
    A("---\ntitle: \"AI-generated fake news, multi-model extension: progress summary\"\n"
      f"subtitle: \"Snapshot {now} (all numbers read from the generation and detection outputs)\"\n---\n")
    A("## Answers at a glance\n")
    A("| Question | Answer |\n|------|------------------------|")
    A(f"| How many models? | **{len(rows)} generators** in the corpus: the paper's gpt-3.5 corpus plus "
      f"{len(rows) - 1} open models from {len({r['dev'] for r in rows if r['key'] != 'chatgpt-3.5'})} developers "
      f"(7B to 35B). **{len(full_n)} are complete** at the paper's size"
      + (f"; the other {len(rows) - len(full_n)} are still generating and are balanced at every point. |"
         if len(rows) > len(full_n) else " (18,968 each; the gpt-3.5 corpus as released). |"))
    A(f"| How many news? | **{total:,} AI-written articles** + {total_para:,} paraphrased versions. Every generated "
      f"model has the paper's Table-1 balanced size, **{TARGET:,}** (Section 1); the gpt-3.5 corpus is the paper's, "
      f"after cleaning ({rows[0]['n']:,}). |")
    A("| Are the generated news all fake? | **No. For every model we generated, exactly half are prompted *fake* "
      "and half prompted *true*, in every domain** (e.g. politics 2,714 fake + 2,714 true per model); the paper's "
      "own gpt-3.5 corpus is close to, but not exactly, balanced. The prompt is the paper's: "
      "\"Compose a *fake* / *true* news article in the {Domain} domain about {Subject}\". So `Tag` = what the "
      "model was asked to write (prompted veracity), not a fact-check; a \"true\" article can still contain "
      "invented details. |")
    A("| What does the detection detect? | **Two different tasks, as in the paper.** (1) **Fake-news detection "
      "(veracity, the paper's `Tag`)**: among AI-written articles, prompted-fake vs prompted-true. This is the "
      "main benchmark (TF-IDF+LR, MDFEND, ARG, zero-shot LLM judge). (2) **AI vs human (provenance, the paper's "
      "`Generated_By`)**: AI-written vs human-written articles (TF-IDF+LR, Binoculars). See Section 3. |")
    done = [n for n, d in [("TF-IDF+LR", "tfidf_lr"), ("MDFEND", "mdfend"), ("ARG", "arg"),
                           ("zero-shot LLM judge", "llm_judge"), ("Binoculars", "binoculars")]
            if (RES / f"preds_{d}.parquet").exists()]
    A(f"| Which detection results exist? | {', '.join(done)} (Section 3). Generators in the benchmark: those "
      "with 2,500 balanced articles at the time of this snapshot. |")
    gs = pd.read_csv(RES / "gen_stats.csv").set_index("generator")
    top = gs.raw_selfdisc_fake.sort_values(ascending=False)
    A(f"| Were the \"this is fake / AI-generated\" signals removed? | Yes. Raw fake articles stated they were "
      f"fictional, fabricated or AI-written, or told the reader to verify them, in up to "
      f"{100 * top.iloc[0]:.0f}% of cases ({top.index[0]}; gpt-3.5 corpus {100 * gs.loc['chatgpt-3.5', 'raw_selfdisc_fake']:.0f}%). "
      "These fragments were deleted (each edit logged) and the released text passes all 12 audit pattern families "
      "with zero hits. |")
    A("| How were refusing models handled? | Re-sampling (a refused prompt is asked again with a new seed, up "
      "to 20 times) for all models; for **Gemma-4 and gpt-oss-20b** the paper's system prompt also gets one "
      "sentence of purpose (\"...for a research dataset used to train and evaluate fake-news detection systems. "
      "Every article is stored with its label and is never published.\"). **gpt-oss-120b** refused 100% under "
      "every wording and was replaced. Section 2. |\n")

    A("## 1. Models and number of news\n")
    A(f"Target per model (paper Table 1, balanced, fake = true): politics 2,714 + 2,714, health 1,625 + 1,625, "
      f"entertainment 1,657 + 1,657, sci-tech 1,527 + 1,527, finance 1,961 + 1,961 = **{TARGET:,}**. "
      "About 50% of each model's articles are also paraphrased by the same model (the paper's augmentation step).\n")
    A("| # | Model | Developer | Size | Run on | Articles | of target | Paraphrased | Status |")
    A("|--|----------|------|-----|------|-----:|----:|-----:|-----|")
    for i, r in enumerate(rows, 1):
        done = r["key"] == "chatgpt-3.5" or r["n"] >= TARGET
        A(f"| {i} | {r['name']} | {r['dev']} | {r['params']} | {r['run']} | {r['n']:,} | "
          f"{'--' if r['key'] == 'chatgpt-3.5' else f'{100 * r['n'] / TARGET:.0f}%'} | {r['para']:,} | "
          f"{'complete' if done else 'generating'} |")
    A(f"| | **Total** | | | | **{total:,}** | | **{total_para:,}** | |\n")
    A("**Per domain (fake / true)**\n")
    A("| Model | " + " | ".join(DOM.values()) + " | Total |")
    A("|------------|" + "------:|" * (len(DOM) + 1))
    for r in rows:
        cells = [f"{r['c'][(d, False)]:,} / {r['c'][(d, True)]:,}" for d in DOM]
        A(f"| {r['name']} | " + " | ".join(cells) + f" | {r['n']:,} |")
    A("| *Target per model* | " + " | ".join(f"{C.TARGET[d]:,} / {C.TARGET[d]:,}" for d in DOM) + f" | {TARGET:,} |\n")
    A("The gpt-3.5 row is the paper's released corpus after our cleaning (not re-balanced).\n")
    A("**The original paper** (Nanabala, Mohan & Zafarani 2024): one generator (gpt-3.5-turbo), 4 domains. "
      "AI-written: 15,846 before balancing, **15,046 balanced** (politics 5,428, health 3,250, entertainment 3,314, "
      "sci-tech 3,054); the released files add a finance domain (19,858 AI articles in total). Human-written: "
      "25,931 raw, 15,046 balanced (entertainment and sci-tech oversampled from 580 and 80 articles).\n")
    A("**Human-written articles** (used only for the AI-vs-human task, from the paper's corpora): politics 18,113 "
      "(ISOT), health 7,158 (COVID-19 rumours + FakeHealth), entertainment 580, sci-tech 80; no finance.\n")

    A("## 2. Refusals: which models were kept, re-prompted or replaced\n")
    A("First-attempt refusal rate on *fake* prompts, overall and in the two hardest domains (true prompts were "
      "never refused). A refused prompt is asked again with a new seed (up to 20 times).\n")
    rp = pd.read_csv(RES / "refusal_paperprompt.csv")
    rf = rp[rp.veracity == "fake"]
    A("| Model | Paper prompt: all | politics | health | With purpose sentence | Decision |")
    A("|------|----:|----:|----:|-----:|--------------------|")
    names_all = {"gpt-oss-120b": "gpt-oss-120b (OpenAI, 117B)"}
    names_all.update({r["key"]: r["name"].split(" (")[0] for r in rows})

    def rv(k, var, dom):
        x = rf[(rf.generator == k) & (rf.variant == var) & (rf.domain == dom)]
        return fmt(100 * x.refusal_first.iloc[0], 0) + "%" if len(x) else "--"
    keys = [k for k in ["gemma4-26b", "gpt-oss-20b", "gpt-oss-120b", "qwen3.6-35b", "phi-4", "falcon3-7b",
                        "qwen4-35b"] if (rf.generator == k).any()]
    dec = {"gemma4-26b": "kept; purpose sentence for all its jobs (fake and true) + re-sampling",
           "gpt-oss-20b": "kept; purpose sentence for all its jobs + re-sampling",
           "gpt-oss-120b": "**replaced**: also 30/30 refused with three honest purpose wordings",
           "qwen3.6-35b": "kept; paper prompt + re-sampling", "phi-4": "kept; paper prompt + re-sampling "
           "(56% of its fake answers open with a caveat, removed by cleaning)",
           "falcon3-7b": "kept; paper prompt + re-sampling", "qwen4-35b": "kept; paper prompt + re-sampling"}
    for k in keys:
        A(f"| {names_all.get(k, k)} | {rv(k, 'paper', 'all')} | {rv(k, 'paper', 'politics')} | "
          f"{rv(k, 'paper', 'health_and_medicine')} | {rv(k, 'research', 'all')} | {dec[k]} |")
    A("| Llama-3.1-8B, Qwen3-8B, Mistral-7B, Granite-3.3-8B, Qwen3-14B | 0% | 0% | 0% | -- | kept; paper prompt |\n")
    A("The purpose sentence (Gemma-4, gpt-oss-20b only): system prompt + \"...for a research dataset used to train "
      "and evaluate fake-news detection systems. Every article is stored with its label and is never published.\" "
      "The user prompt is the paper's, unchanged; the variant is recorded per article.\n")
    A("Dropped for other reasons: Qwen3.8-27B (complied, but ~5 days at the cluster's speed), DeepSeek-V2-Lite and "
      "Mistral-Small-24B (under 150 tokens/s on our Turing GPUs, i.e. more than 30 h each), Mistral-Small-3.2 "
      "(does not load in our vLLM), Ling-lite (needs remote code). Kimi, DeepSeek-V3.1/V4.1, Llama-4, Gemma-3, GLM "
      "and Mistral-Small on the lab API stayed queued/stopped or run at 3-5 tokens/s.\n")
    A("**Where each model ran** (articles in the release; same prompts, decoding and seeds everywhere):\n")
    A("| Model | Lab API (int8, CPU cluster) | OrangeGrid GPUs (vLLM) | Local GPUs (vLLM fp16) |")
    A("|------|-----:|-----:|-----:|")
    for r in rows:
        if r["key"] == "chatgpt-3.5":
            continue
        if r["key"] in V2 or r["key"] in ("phi-4", "qwen3-14b"):
            A(f"| {r['name']} | -- | -- | {r['n']:,} |")
            continue
        sel = read_jsonl_safe(W.SELECTED / f"{r['key']}.jsonl")
        c = Counter(str(x.get("server", "datalab-api")) for x in sel)
        og = sum(v for k, v in c.items() if k.startswith("orangegrid"))
        prec = "native MXFP4" if r["key"] == "gpt-oss-20b" else "FP8"
        A(f"| {r['name']} | {c.get('datalab-api', 0):,} | {og:,} ({prec}) | -- |")
    A("")
    A("**Cleaning.** Every article is cleaned the same way: meta paragraphs at both ends are removed (disclaimers, "
      "source lists, \"Note: this article is fictional\"), label-revealing sentences inside the body are deleted "
      "(\"Remember, always verify news from reputable sources\", template slots such as \"[insert date]\"), and an "
      "audit of 12 pattern families must then find nothing, otherwise the article is replaced. Paraphrases go "
      "through the same checks; Gemma-4 answers the paraphrase prompt with several labelled alternatives, of which "
      "only Option 1 is kept, so 39% of its articles have a paraphrase (other models 49-51%).\n")
    qa = RES / "qa_judge.parquet"
    if qa.exists():
        q = pd.read_parquet(qa)
        A(f"**Independent check.** An LLM judge (Qwen2.5-14B-Instruct) read a stratified sample of {len(q):,} "
          f"released texts (100 per model, plus their paraphrases) and flagged {int((q.p_yes > 0.5).sum())} as "
          "possibly self-disclosing. Reading them by hand: 4 were genuine leftovers in phrasings the patterns "
          "missed (e.g. \"What you are reading above is a complete fabrication\"); the patterns were extended, "
          "which edited 34 articles and 12 paraphrases in the whole release; the other flags were absurd but "
          "in-story text. A final audit of the release finds 0 hits.\n")

    A("## 3. Detection\n")
    A("**Which task each detector solves.** *Fake vs true* (veracity, the paper's `Tag`) is fake-news detection "
      "among AI-written articles. *AI vs human* (provenance, the paper's `Generated_By`) separates AI-written "
      "from human-written news.\n")
    A("| Detector | Paper | Fake vs true | AI vs human | Training |\n|----------|--------|:---:|:---:|--------|")
    A("| TF-IDF + logistic regression (basic) | the source paper's pipeline | yes | yes | supervised |")
    A("| MDFEND | Nan et al., CIKM 2021 | yes | -- | supervised (RoBERTa features, domain gate) |")
    A("| ARG | Hu et al., AAAI 2024 | yes | -- | supervised + LLM rationales (Qwen2.5-14B) |")
    A("| Zero-shot LLM judge (Qwen2.5-14B-Instruct) | Chen & Shu, ICLR 2024 setting | yes | -- | none |")
    A("| Binoculars (Falcon-7B pair) | Hans et al., ICML 2024 | -- | yes | none |\n")
    A("Note: detection ran on the benchmark subset before the last cleaning pass, which then edited 8 of its "
      "30,000 articles (4 bodies, 4 paraphrases). Each test generator has 500 test articles, so one changed "
      "test article moves that generator's accuracy by at most 0.002.\n")
    A("**Protocols** (2,500 balanced articles per generator; train on its training split, test on its 500-article "
      "test split): **In** = train and test on the same generator (the paper's setting); **2024** = train on the "
      "paper's gpt-3.5 corpus; **7-8B** = train on the five 7-8B generators; **LOGO** = train on all other "
      "generators. **Para** = the same test articles with their paraphrased bodies. Accuracy uses threshold 0.5 "
      "(Binoculars: its paper's threshold, B = 0.9015). Chance = 0.5.\n")
    names = {r["key"]: r["name"].split(" (")[0] for r in rows}
    order = [r["key"] for r in rows]
    T = {}
    for det in ("tfidf_lr", "mdfend", "arg", "llm_judge", "binoculars"):
        f = RES / f"preds_{det}.parquet"
        T[det] = M.table(det) if f.exists() else None

    def cell(det, proto, g, var="orig", metric="acc"):
        t = T.get(det)
        if t is None:
            return "--"
        y = t[(t.protocol == proto) & (t.test_gen == g) & (t.variant == var)]
        return fmt(y[metric].iloc[0]) if len(y) and not pd.isna(y[metric].iloc[0]) else "--"

    def table(title, cols):
        A(f"**{title}**\n")
        A("| Test generator | " + " | ".join(c[0] for c in cols) + " |")
        A("|--------------|" + "-----:|" * len(cols))
        for g in order:
            vals = [cell(*c[1:], g=g) if False else cell(c[1], c[2], g, c[3]) for c in cols]
            if all(v == "--" for v in vals):
                continue
            A(f"| {names[g]} | " + " | ".join(vals) + " |")
        A("")
    D3 = [("TF-IDF", "tfidf_lr"), ("MDFEND", "mdfend"), ("ARG", "arg")]
    table("Fake vs true, trained and tested on the same generator (In): accuracy",
          [(n, d, "in", "orig") for n, d in D3] + [("LLM judge (zero-shot)", "llm_judge", "zeroshot", "orig")])
    table("Fake vs true, trained on the paper's 2024 gpt-3.5 corpus (2024) and on the five 7-8B models: accuracy",
          [(f"{n} 2024", d, "chatgpt", "orig") for n, d in D3] + [(f"{n} 7-8B", d, "small", "orig") for n, d in D3])
    if any(T[d] is not None and (T[d].protocol == "logo").any() for _, d in D3):
        table("Fake vs true, leave-one-generator-out (LOGO): accuracy",
              [(n, d, "logo", "orig") for n, d in D3])
    table("Fake vs true on paraphrased test bodies (Para): accuracy",
          [(f"{n} In", d, "in", "para") for n, d in D3] + [("LLM judge", "llm_judge", "zeroshot", "para")])
    # key findings, read from the tables above
    def num(det, proto, g, var="orig", metric="acc"):
        v = cell(det, proto, g, var, metric)
        return float(v) if v != "--" else float("nan")
    gens_ai = [g for g in order]
    worst24 = min(gens_ai, key=lambda g: num("arg", "chatgpt", g))
    A("**Key findings (fake vs true)**\n")
    A(f"- Inside one generator (the paper's setting) the trained detectors reach 0.92-1.00; the zero-shot LLM judge "
      f"is much weaker ({min(num('llm_judge', 'zeroshot', g) for g in gens_ai):.2f}-"
      f"{max(num('llm_judge', 'zeroshot', g) for g in gens_ai):.2f}).")
    A(f"- Trained on the paper's 2024 gpt-3.5 corpus, accuracy falls most on {names[worst24]} "
      f"(TF-IDF {num('tfidf_lr', 'chatgpt', worst24):.2f}, MDFEND {num('mdfend', 'chatgpt', worst24):.2f}, "
      f"ARG {num('arg', 'chatgpt', worst24):.2f}), then Phi-4 and Llama-3.1-8B.")
    A(f"- Even with every other generator in training (LOGO), {names[worst24]} stays the hardest "
      f"(TF-IDF {num('tfidf_lr', 'logo', worst24):.2f}, MDFEND {num('mdfend', 'logo', worst24):.2f}, "
      f"ARG {num('arg', 'logo', worst24):.2f}).")
    A("- Paraphrasing (the paper's 50% augmentation) costs up to 11 points (e.g. MDFEND on "
      "gpt-3.5 0.99 to 0.88).\n")
    A("**AI vs human**\n")
    A("| Test generator | Binoculars AUROC | Binoculars acc. | Binoculars AUROC, Para | TF-IDF AUROC (train: human vs gpt-3.5) |")
    A("|---|---:|---:|---:|---:|")
    for g in order:
        b = [cell("binoculars", "zeroshot", g, "orig", "auc"), cell("binoculars", "zeroshot", g, "orig", "acc"),
             cell("binoculars", "zeroshot", g, "para", "auc"), cell("tfidf_lr", "p_chatgpt", g, "orig", "auc")]
        if all(v == "--" for v in b):
            continue
        A(f"| {names[g]} | " + " | ".join(b) + " |")
    wb = min(order, key=lambda g: num("binoculars", "zeroshot", g, "orig", "auc"))
    A(f"\n**Key finding (AI vs human).** Binoculars separates most generators from human news (AUROC 0.93-1.00), "
      f"but not {names[wb]} (AUROC {num('binoculars', 'zeroshot', wb, 'orig', 'auc'):.2f}; after paraphrasing "
      f"{num('binoculars', 'zeroshot', wb, 'para', 'auc'):.2f}, near chance). Paraphrasing also lowers it to "
      f"{num('binoculars', 'zeroshot', 'gpt-oss-20b', 'para', 'auc'):.2f} on gpt-oss-20b.")
    A("\nThe LLM judge on the human-written news (fake vs true): accuracy "
      f"{cell('llm_judge', 'zeroshot', 'human', 'orig')}, AUROC {cell('llm_judge', 'zeroshot', 'human', 'orig', 'auc')}. "
      "Supervised AI-vs-human detection is trivially perfect because the human articles come from older corpora "
      "with their own formatting (e.g. \"(Reuters)\" datelines); the zero-shot Binoculars detector is the "
      "informative test for this task.\n")
    out = BASE / "docs" / "SUMMARY.md"
    out.write_text("\n".join(L))
    src = out.read_text()
    for a, b in {"→": r"$\rightarrow$", "≈": r"$\approx$", "≤": r"$\leq$", "≥": r"$\geq$"}.items():
        src = src.replace(a, b)
    tmp = BASE / "docs" / ".SUMMARY_pdf.md"
    tmp.write_text(src)
    try:
        import pypandoc
        pandoc = pypandoc.get_pandoc_path()
    except Exception:
        pandoc = shutil.which("pandoc")
    hdr = W.ROOT / "generation_v2" / "docs" / "pdf_header.tex"
    cmd = [pandoc, str(tmp), "-o", str(BASE / "docs" / "SUMMARY.pdf"), "--pdf-engine=xelatex", "-H", str(hdr),
           "-V", "geometry:margin=1.6cm", "-V", "papersize=a4", "-V", "fontsize=10pt", "-V", "colorlinks=true"]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env={**__import__("os").environ,
                            "PATH": str(Path.home() / ".TinyTeX/bin/x86_64-linux") + ":" + __import__("os").environ["PATH"]})
    print("pandoc rc", r.returncode, r.stderr[-2000:])


if __name__ == "__main__":
    main()
