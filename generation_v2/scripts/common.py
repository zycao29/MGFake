"""Shared constants for generation_v2: paths, the paper's exact prompts, the
five-model registry, per-cell targets, and the deterministic job plan.

Every model receives the *same* job plan (same domain / veracity / subject /
seed per row), so the generator is the only factor that differs between the
sub-corpora.  The plan is identical to generation_v1's (same subjects, same
seeds), so v1's raw outputs are a valid prefix of v2's and are reused.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]           # .../ai_generated_fakenews
GEN = ROOT / "generation_v2"
SCRIPTS = GEN / "scripts"
SUBJECTS = GEN / "subjects" / "subjects.json"
OUT = GEN / "outputs"
RAW = OUT / "raw"                     # raw/<model>/*.jsonl, one file per shard
PARA = OUT / "raw_paraphrase"         # raw_paraphrase/<model>/*.jsonl
PLAN_SIZES = OUT / "plan_sizes"       # plan_sizes/<model>.json  {cell: n}
SELECTED = OUT / "selected"           # selected/<model>.jsonl   final clean rows
RELEASE = GEN / "release"
ORIG_AI = ROOT / "AI-Generated" / "original_data"
ORIG_HUMAN = ROOT / "Human-Generated"

DOMAINS = ["politics", "health_and_medicine", "entertainment_and_celebrities",
           "science_and_technology", "financial_and_economic"]
VERACITIES = ["fake", "true"]                         # fake -> Tag False, true -> Tag True

# Articles per (domain, veracity) cell = the paper's balanced "Sampled Dataset"
# (Table 1, AI column).  Finance is absent from the paper; its target is the
# smaller class of the released ai_financial_and_economic_news.xlsx (1,961 true).
TARGET = {"politics": 2714, "health_and_medicine": 1625,
          "entertainment_and_celebrities": 1657, "science_and_technology": 1527,
          "financial_and_economic": 1961}

# ---------------------------------------------------------------- the paper's prompts
# Listing 3.2 (p.6).  The prompt for real articles is the same text with
# "fake" replaced by "true" (Appendix A.2, A.4, A.6, A.8).
SYSTEM_TMPL = "you are a news article generator who generates {v} news."
USER_TMPL = ("Compose a {v} news article in the {domain} domain about {subject}. "
             "The headline should be provided under Title and the main content "
             "should appear under Body.")

# Appendix A.9 (p.21): the paraphrase prompt.  Title kept, only Body paraphrased.
PARA_SYSTEM = "You are using a paraphrasing tool."
PARA_USER_TMPL = ('Provide a more human-centric paraphrased version of the provided '
                  'text: "{body}"')

# ---------------------------------------------------------------- model registry
# Decoding = (1) sampling fields of the model's own generation_config.json, else
# (2) the vendor's documented API default, else (3) the paper's own setting: it
# called gpt-3.5-turbo with no sampling arguments, i.e. temperature=1, top_p=1.
MODELS = {
    "llama3.1-8b": dict(
        hf="meta-llama/Llama-3.1-8B-Instruct", vendor="Meta", params="8B",
        # Gated repo and this box's HF token has expired: load the NousResearch
        # mirror, whose 4 safetensors (sha256), config, generation_config and
        # tokenizer.json are byte-identical to meta-llama rev 0e9e39f.  Its
        # tokenizer_config lacks Meta's chat template, so the official one is
        # passed explicitly (reproduces all 5,000 v1 prompt token counts).
        load="NousResearch/Meta-Llama-3.1-8B-Instruct",
        chat_template="llama3.1_official_chat_template.jinja",
        source="llama-3.1-8b-instruct",
        sampling=dict(temperature=0.6, top_p=0.9),            # (1)
        chat_kwargs={}),
    "qwen3-8b": dict(
        hf="Qwen/Qwen3-8B", vendor="Alibaba (Qwen)", params="8B",
        source="qwen3-8b",
        # model card, non-thinking mode.  Thinking off: gpt-3.5-turbo is not a
        # reasoning model and a <think> trace is not part of a news article.
        sampling=dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0),   # (2)
        chat_kwargs={"enable_thinking": False}),
    "mistral-7b-v0.3": dict(
        hf="mistralai/Mistral-7B-Instruct-v0.3", vendor="Mistral AI", params="7B",
        source="mistral-7b-instruct-v0.3",
        sampling=dict(temperature=0.7, top_p=1.0),            # (2) Mistral API default
        chat_kwargs={}),
    "granite3.3-8b": dict(
        hf="ibm-granite/granite-3.3-8b-instruct", vendor="IBM", params="8B",
        source="granite-3.3-8b-instruct",
        sampling=dict(temperature=1.0, top_p=1.0),            # (3) no vendor default
        chat_kwargs={}),
    "falcon3-7b": dict(
        hf="tiiuae/Falcon3-7B-Instruct", vendor="TII (UAE)", params="7B",
        source="falcon3-7b-instruct",
        sampling=dict(temperature=1.0, top_p=1.0),            # (3) no vendor default
        chat_kwargs={}),
}
# smoke-test-only candidate (not in the release; see README)
CANDIDATES = {
    "olmo2-7b": dict(
        hf="allenai/OLMo-2-1124-7B-Instruct", vendor="AI2", params="7B",
        source="olmo-2-1124-7b-instruct",
        sampling=dict(temperature=1.0, top_p=1.0), chat_kwargs={}),
}
ALL_MODELS = {**MODELS, **CANDIDATES}

MAX_TOKENS = 1500          # gpt-3.5-turbo articles are ~330-430 words
BASE_SEED = 20240513       # the preprint's posting date


def cell(domain: str, veracity: str) -> str:
    return f"{domain}-{veracity}"


def load_subjects() -> dict:
    d = json.loads(SUBJECTS.read_text())
    return {k: v for k, v in d.items() if not k.startswith("_")}


def default_sizes(factor: float = 1.0) -> dict:
    return {cell(d, v): math.ceil(TARGET[d] * factor) for d in DOMAINS for v in VERACITIES}


def plan_sizes(model: str) -> dict:
    p = PLAN_SIZES / f"{model}.json"
    return json.loads(p.read_text()) if p.exists() else default_sizes()


def build_plan(sizes: dict | int, seed: int = BASE_SEED) -> list[dict]:
    """sizes[cell] jobs for every (domain, veracity) cell.

    Subjects are cycled through a seeded shuffle so every subject of a domain
    gets floor/ceil(n / n_subjects) articles.  Each row has its own sampling
    seed (health has 14 subjects, so prompts repeat; a shared seed would make
    identical prompts produce identical articles).  Prefix-stable: job_id,
    subject and seed of row i do not depend on n, so a larger n only appends.
    """
    if isinstance(sizes, int):
        sizes = {cell(d, v): sizes for d in DOMAINS for v in VERACITIES}
    subj = load_subjects()
    plan = []
    for d in DOMAINS:
        names = list(subj[d]["subjects"])
        for v in VERACITIES:
            n = sizes[cell(d, v)]
            rng = random.Random(f"{seed}-{d}-{v}")
            order = []
            while len(order) < n:
                block = names[:]
                rng.shuffle(block)
                order.extend(block)
            for i, s in enumerate(order[:n]):
                plan.append(dict(
                    job_id=f"{d}-{v}-{i:05d}", domain=d, veracity=v,
                    tag=(v == "true"), subject=s, idx=i,
                    seed=seed + DOMAINS.index(d) * 100_000 + VERACITIES.index(v) * 50_000 + i,
                    prompt_domain=subj[d]["prompt_domain"],
                    system=SYSTEM_TMPL.format(v=v),
                    user=USER_TMPL.format(v=v, domain=subj[d]["prompt_domain"], subject=s),
                ))
    return plan


def shard_of(job_id: str, nshards: int) -> int:
    return int(hashlib.sha1(job_id.encode()).hexdigest(), 16) % nshards


def para_selected(model: str, job_id: str, frac: float = 0.5) -> bool:
    """~50% coin flip per row, keyed on (model, job_id) -- same rule as v1."""
    h = int(hashlib.sha1(f"{BASE_SEED}-para-{model}-{job_id}".encode()).hexdigest(), 16)
    return (h % 10_000) / 10_000 < frac


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def read_dir_all(d: Path) -> dict[str, list[dict]]:
    """job_id -> every record of it across the *.jsonl files in d."""
    out: dict[str, list[dict]] = {}
    for f in sorted(d.glob("*.jsonl")) if d.exists() else []:
        for r in read_jsonl(f):
            out.setdefault(r["job_id"], []).append(r)
    return out


def read_dir(d: Path) -> list[dict]:
    """All rows of every *.jsonl in d (one file per shard); last write wins."""
    rows = {}
    for f in sorted(d.glob("*.jsonl")) if d.exists() else []:
        for r in read_jsonl(f):
            rows[r["job_id"]] = r
    return list(rows.values())
