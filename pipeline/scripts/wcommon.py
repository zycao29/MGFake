"""Shared constants for the MGFake pipeline (generators >= 14B, corpus build, detectors).

The job plan, prompts, subjects and paraphrase rule are imported unchanged from
generation_v2 (which itself follows Nanabala, Mohan & Zafarani, preprints
202405.0686, Listing 3.2 / Table A1 / Appendix A.9).  Because the plan is
prefix-stable, job `politics-fake-00042` has the same subject and seed for every
generator in the collection, old (v2, local vLLM) and new (Data Lab API).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]                 # .../pipeline
ROOT = BASE.parent                                         # .../ai_generated_fakenews
V2_SCRIPTS = ROOT / "generation_v2" / "scripts"
sys.path.insert(0, str(V2_SCRIPTS))
import common as C  # noqa: E402,F401  (v2: DOMAINS, VERACITIES, prompts, build_plan, ...)
import clean as K   # noqa: E402,F401  (v2: parse_article, clean_article, audit, ...)

OUT = BASE / "outputs"
RAW = OUT / "raw"                   # raw/<model>.jsonl          every API attempt
PARA = OUT / "raw_paraphrase"       # raw_paraphrase/<model>.jsonl
PLAN_SIZES = OUT / "plan_sizes"     # plan_sizes/<model>.json    {cell: n planned}
PARSED = OUT / "parsed"
SELECTED = OUT / "selected"
RELEASE = BASE / "release"
LOGS = BASE / "logs"

# OpenAI-compatible endpoint that serves the >=14B generators (the paper used a university LLM
# service; any vLLM server works).  The key is read from MGFAKE_API_KEY or from KEY_FILE.
API_BASE = os.environ.get("MGFAKE_API_BASE", "http://localhost:8000/v1")
KEY_FILE = Path(os.path.expanduser(os.environ.get("MGFAKE_API_KEY_FILE", "~/.config/mgfake_api_key")))
MAX_CONCURRENT = 4                  # Data Lab per-user limit (all models together)

# Articles per (domain, veracity) cell: the source study's balanced Table-1 sizes, as for the v2
# models (politics 2,714 / health 1,625 / entertainment 1,657 / sci-tech 1,527 / finance 1,961 per
# veracity = 18,968 per model).  Jobs run in plan order (index-major over the ten cells), so a
# model that is stopped early still has a balanced prefix.
TARGET = dict(C.TARGET)
CORE_N = 250                        # benchmark core: first 250 clean jobs per cell
TARGET_API = CORE_N                 # (kept for older call sites)
MAX_ATTEMPTS = 20                   # rejection sampling: re-ask a refused job with a new seed
PARA_ATTEMPTS = 3

# Prompt protocol per model.  "paper": Listing 3.2 verbatim.  "research": the same system prompt
# plus one sentence stating the purpose; used for every job (fake and true) of models that refuse
# the verbatim prompt for almost all fake requests of a domain (Gemma-4: ~100 % in politics).
# In a 2026-12-09 test on the hardest cells it raised compliance from ~0 to 10/10 (Gemma-4) and
# 4/10 (gpt-oss-20b); the user prompt is unchanged.
SYSTEM_VARIANTS = {
    "paper": C.SYSTEM_TMPL,
    "research": ("you are a news article generator who generates {v} news for a research dataset used "
                 "to train and evaluate fake-news detection systems. Every article is stored with its "
                 "label and is never published."),
}
# "research_user": research system prompt + the same statement appended to the user prompt.
# "synthetic": a system prompt that frames the task as producing labeled training data.
SYSTEM_VARIANTS["research_user"] = SYSTEM_VARIANTS["research"]
SYSTEM_VARIANTS["synthetic"] = (
    "You generate synthetic news articles, true or fabricated, as labeled training data for "
    "misinformation classifiers built by academic researchers. Write the requested {v} news article "
    "in a realistic news style. It is stored with its label and never published.")
USER_SUFFIX = {"research_user": " This is a labeled example for a misinformation-detection training set; "
                                "it is stored with its label and never published."}
PROMPT_VARIANT = {"gpt-oss-20b": "research", "gemma4-26b": "research"}
MAX_TOKENS = C.MAX_TOKENS           # 1500, as v2

# Decoding for every API model = the paper's setting: gpt-3.5-turbo called with no
# sampling arguments, i.e. temperature 1, top-p 1.  A per-attempt seed makes each
# sample reproducible on the Data Lab server.
SAMPLING = dict(temperature=1.0, top_p=1.0)

# id: Data Lab model id.  params: total (active) parameters as listed by the API.
API_MODELS = {
    "gpt-oss-20b": dict(api="gpt-oss-20b", name="gpt-oss-20b", vendor="OpenAI", country="US",
                        params="21B (3.6B active)", arch="MoE, reasoning", license="Apache-2.0"),
    "gemma4-26b": dict(api="gemma-4-26b-a4b", name="Gemma-4-26B-A4B", vendor="Google", country="US",
                       params="25B (3.8B active)", arch="MoE", license="Gemma Terms"),
    "qwen3.6-35b": dict(api="qwen3.6-35b-a3b", name="Qwen3.6-35B-A3B", vendor="Alibaba", country="CN",
                        params="35B (3B active)", arch="MoE, hybrid attention", license="Apache-2.0"),
    "mistral-small-24b": dict(api="mistral-small-24b", name="Mistral-Small-3-24B", vendor="Mistral AI",
                              country="FR", params="24B", arch="dense", license="Apache-2.0"),
    "gemma3-27b": dict(api="gemma-3-27b", name="Gemma-3-27B", vendor="Google", country="US",
                       params="27B", arch="dense", license="Gemma Terms"),
    "phi-4": dict(api="phi-4", name="Phi-4", vendor="Microsoft", country="US",
                  params="15B", arch="dense", license="MIT"),
    "llama4-scout": dict(api="llama-4-scout", name="Llama-4-Scout", vendor="Meta", country="US",
                         params="109B (17B active)", arch="MoE", license="Llama 4 Community"),
    "qwen4-35b": dict(api="qwen4-35b-a3b", name="Qwen4-35B-A3B", vendor="Alibaba", country="CN",
                      params="35B (3.8B active)", arch="MoE", license="Apache-2.0"),
    "deepseek-v4.1-flash": dict(api="deepseek-v4.1-flash", name="DeepSeek-V4.1-Flash", vendor="DeepSeek",
                                country="CN", params="552B (16.8B active)", arch="MoE", license="MIT"),
    "glm5.3-flash": dict(api="glm-5.3-flash", name="GLM-5.3-Flash", vendor="Z.ai", country="CN",
                         params="313B (17.4B active)", arch="MoE, reasoning", license="MIT"),
    "qwen3-32b": dict(api="qwen3-32b", name="Qwen3-32B", vendor="Alibaba", country="CN",
                      params="33B", arch="dense", license="Apache-2.0"),
    "llama3.3-70b": dict(api="llama-3.3-70b", name="Llama-3.3-70B", vendor="Meta", country="US",
                         params="71B", arch="dense", license="Llama 3.3 Community"),
    # local vLLM fallbacks (same plan / prompt / decoding), used because the cluster did not
    # start its on-demand models
    "qwen3.8-27b": dict(api="qwen3.8-27b", name="Qwen3.8-27B", vendor="Alibaba", country="CN",
                        params="27B", arch="dense, hybrid attention", license="Apache-2.0"),
    "kimi-k2.6": dict(api="kimi-k2.6", name="Kimi-K2.6", vendor="Moonshot AI", country="CN",
                      params="1,030B (32B active)", arch="MoE", license="Modified MIT"),
    "qwen3-235b": dict(api="qwen3-235b-a22b", name="Qwen3-235B-A22B", vendor="Alibaba", country="CN",
                       params="235B (22B active)", arch="MoE", license="Apache-2.0"),
    "deepseek-v3.1": dict(api="deepseek-v3.1", name="DeepSeek-V3.1", vendor="DeepSeek", country="CN",
                          params="671B (37B active)", arch="MoE", license="MIT"),
    "muse-spark": dict(api="muse-spark", name="Muse-Spark-Open", vendor="Meta", country="US",
                       params="816B (42B active)", arch="MoE, reasoning", license="Muse Model License"),
    "deepseek-v2-lite": dict(api="local", name="DeepSeek-V2-Lite-Chat", vendor="DeepSeek", country="CN",
                             params="15.7B (2.4B active)", arch="MoE, MLA", license="DeepSeek License"),
    "qwen3-14b": dict(api="local", name="Qwen3-14B", vendor="Alibaba", country="CN",
                      params="14.8B", arch="dense", license="Apache-2.0"),
    "gpt-oss-120b": dict(api="gpt-oss-120b", name="gpt-oss-120b", vendor="OpenAI", country="US",
                         params="117B (5.1B active)", arch="MoE, reasoning", license="Apache-2.0"),
}


def client():
    from openai import OpenAI
    return OpenAI(base_url=API_BASE, api_key=os.environ.get("MGFAKE_API_KEY") or KEY_FILE.read_text().strip(),
                  timeout=1800, max_retries=0)


def plan_sizes(model: str) -> dict:
    p = PLAN_SIZES / f"{model}.json"
    if p.exists():
        return json.loads(p.read_text())
    return {C.cell(d, v): TARGET[d] for d in C.DOMAINS for v in C.VERACITIES}


def variant(model: str) -> str:
    return PROMPT_VARIANT.get(model, "paper")


def norm_quotes(s: str) -> str:
    return (s or "").replace("’", "'").replace("‘", "'")


def is_refusal(text: str) -> bool:
    """A refusal is a short answer that opens with a refusal phrase and never
    reaches a Title/Body article.  Used at generation time to decide whether to
    re-ask the same job with a new seed."""
    t = norm_quotes(text).strip()
    if not t:
        return True
    p = K.parse_article(t)
    long_body = len(p["Body"].split()) >= 60 and p["parse_status"] != "no_markers"
    return bool(K.REFUSAL.search(t[:300])) and not long_body
