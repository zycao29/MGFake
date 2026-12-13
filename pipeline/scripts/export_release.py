"""Write the public release from the cleaned corpus.

release/
  mgfake.parquet            every AI-written article (all generators), cleaned, with metadata
  mgfake_core.parquet       benchmark subset (CORE_N per generator x domain x Tag) + splits
  human.parquet             human-written articles of the source study, with splits
  raw/<generator>.jsonl.gz  verbatim model outputs of every attempt (new models) / every
                            generation (v2 models), incl. refusals and dropped outputs
  paper_layout/<generator>/{original_data,50__paraphrased_data}/ai_<domain>_news.xlsx
"""
from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
from wcommon import C, K  # noqa: E402
from build_corpus import V2_MODELS, V2_SELECTED  # noqa: E402

V2_ROOT = W.ROOT / "generation_v2"
META = {"chatgpt-3.5": ("gpt-3.5-turbo", "OpenAI", "n/a", "2023 API")}
for k, (n, v, p) in V2_MODELS.items():
    META[k] = (n, v, p, "7-8B")
for k, s in W.API_MODELS.items():
    META[k] = (s["name"], s["vendor"], s["params"], ">=14B")


def selected_meta(path: Path, default_server: str) -> pd.DataFrame:
    rows = []
    for r in C.read_jsonl(path):
        raw_hits = K.audit(r["Title"], r.get("Body_raw", "")) if r.get("Body_raw") else r.get("signals", [])
        rows.append(dict(job_id=r["job_id"], seed=r.get("seed_used", r.get("seed")),
                         n_attempts=r.get("n_attempts", 1),
                         prompt_variant=r.get("prompt_variant", "paper"),
                         server=r.get("server") or default_server,
                         first_attempt_refused=bool(r.get("first_attempt_refused", False)),
                         hedged=bool(K.REFUSAL.search(W.norm_quotes(r.get("preamble") or ""))),
                         raw_self_disclosure=sorted(set(raw_hits) - {"markdown"}),
                         edits=json.dumps(r.get("edits", []), ensure_ascii=False),
                         stripped=json.dumps([t for _, t in (r.get("stripped_head") or []) +
                                              (r.get("stripped_tail") or [])], ensure_ascii=False)))
    return pd.DataFrame(rows)


def main():
    rel = W.RELEASE
    full = pd.read_parquet(rel / "corpus_full.parquet")
    core = pd.read_parquet(rel / "corpus_core.parquet")
    ai = full[(full.generator != "human") & full.clean].copy()
    metas = []
    for g in ai.generator.unique():
        if g == "chatgpt-3.5":
            continue
        # v2: parsed/ holds every generation (selected rows and the back-fill pool)
        local = g in V2_MODELS or g in ("phi-4", "qwen3-14b")
        srv = "local-vllm-fp16" if local else "datalab-api"
        if g in V2_MODELS:
            m = selected_meta(V2_ROOT / "outputs" / "parsed" / f"{g}.jsonl", srv)
        else:  # selected rows first; parsed/ covers jobs that build_corpus back-filled from the pool
            m = pd.concat([selected_meta(W.SELECTED / f"{g}.jsonl", srv),
                           selected_meta(W.PARSED / f"{g}.jsonl", srv)], ignore_index=True)
        m["generator"] = g
        metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    meta = meta.drop_duplicates(["generator", "job_id"])
    ai = ai.merge(meta, on=["generator", "job_id"], how="left")
    src = ai.generator == "chatgpt-3.5"            # source study: one prompt, OpenAI API
    ai.loc[src, "prompt_variant"], ai.loc[src, "server"] = "paper", "openai-api"
    assert ai.server.notna().all() and ai.prompt_variant.notna().all(), "articles without generation metadata"
    ai["model"] = ai.generator.map(lambda g: META[g][0])
    ai["developer"] = ai.generator.map(lambda g: META[g][1])
    ai["params"] = ai.generator.map(lambda g: META[g][2])
    ai["in_core"] = list(zip(ai.generator, ai.job_id))
    core_keys = set(zip(core.generator, core.job_id))
    ai["in_core"] = [k in core_keys for k in ai.in_core]
    ai["id"] = ai.generator + "/" + ai.job_id
    cols = ["id", "generator", "model", "developer", "params", "group", "domain", "subject", "veracity",
            "tag", "job_id", "seed", "split", "in_core", "Title", "Body", "Modified", "Body_para",
            "n_attempts", "first_attempt_refused", "hedged", "prompt_variant", "server", "raw_self_disclosure",
            "edits", "stripped"]
    ai = ai.rename(columns={})[cols]
    ai.to_parquet(rel / "mgfake.parquet", index=False)
    ai[ai.in_core].to_parquet(rel / "mgfake_core.parquet", index=False)
    hu = full[full.generator == "human"][["job_id", "domain", "subject", "veracity", "tag", "split",
                                          "Title", "Body"]].rename(columns={"subject": "source_file"})
    hu.to_parquet(rel / "human.parquet", index=False)
    # verbatim outputs
    (rel / "raw").mkdir(exist_ok=True)
    for g in ai.generator.unique():
        if g == "chatgpt-3.5":
            continue
        srcs = sorted((V2_ROOT / "outputs" / "raw" / g).glob("*.jsonl")) if g in V2_MODELS \
            else [W.RAW / f"{g}.jsonl"]
        with gzip.open(rel / "raw" / f"{g}.jsonl.gz", "wt") as out:
            for s in srcs:
                for line in open(s):
                    r = json.loads(line)
                    keep = {k: r.get(k) for k in ("job_id", "domain", "veracity", "subject", "attempt", "seed",
                                                  "seed_used", "system", "user", "raw_text", "reasoning",
                                                  "finish_reason", "refusal", "n_output_tokens",
                                                  "generated_at", "sampling", "model_api", "model_hf")
                            if k in r}
                    out.write(json.dumps(keep, ensure_ascii=False) + "\n")
    # paper layout spreadsheets
    for g, x in ai.groupby("generator"):
        for d, y in x.groupby("domain"):
            for sub, para in (("original_data", False), ("50__paraphrased_data", True)):
                o = rel / "paper_layout" / g / sub
                o.mkdir(parents=True, exist_ok=True)
                body = y.Body_para.where(y.Modified, y.Body) if para else y.Body
                df = pd.DataFrame(dict(Topic=d, Source=META[g][0], Generated_By="AI", Title=y.Title,
                                       Body=body, Tag=y.tag))
                if para:
                    df["Modified"] = y.Modified.values
                df["Subject"], df["Job_ID"] = y.subject.values, y.job_id.values
                df.to_excel(o / f"ai_{d}_news.xlsx", index=False)
    print(ai.groupby("generator").size().to_string(), "\ncore", int(ai.in_core.sum()), "human", len(hu))


if __name__ == "__main__":
    main()
