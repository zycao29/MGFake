"""vLLM driver: one model, one shard per invocation.

  --stage gen   the paper's generation prompt (Listing 3.2) over this model's plan
  --stage para  the paper's paraphrase prompt (Appendix A.9) over ~50% of this
                model's *selected* (final, cleaned) articles, by the same model

Jobs are split into --nshards disjoint shards by sha1(job_id); each shard
appends to its own file, finished job_ids (in any file of this model) are
skipped, so a crashed or pre-empted shard resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def body_hash(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def para_jobs(model_key: str) -> list[dict]:
    jobs = []
    for r in C.read_jsonl(C.SELECTED / f"{model_key}.jsonl"):
        if C.para_selected(model_key, r["job_id"]):
            jobs.append(dict(job_id=r["job_id"], domain=r["domain"], veracity=r["veracity"],
                             seed=r["seed"] + 7_000_000, body_sha=body_hash(r["Body"]),
                             system=C.PARA_SYSTEM,
                             user=C.PARA_USER_TMPL.format(body=r["Body"])))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(C.ALL_MODELS))
    ap.add_argument("--stage", default="gen", choices=["gen", "para"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--sub", type=int, default=0, help="split a shard further: part --sub of --nsub")
    ap.add_argument("--nsub", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke test: only the first K jobs of every cell")
    ap.add_argument("--out-dir", default=None, help="override output directory")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--gpu-frac", type=float, default=0.92)
    ap.add_argument("--max-model-len", type=int, default=4096)
    a = ap.parse_args(argv)

    m = C.ALL_MODELS[a.model]
    if a.stage == "gen":
        jobs = C.build_plan(C.plan_sizes(a.model))
        if a.limit:
            jobs = [j for j in jobs if j["idx"] < a.limit]
        out_dir = Path(a.out_dir) if a.out_dir else C.RAW / a.model
    else:
        jobs = para_jobs(a.model)
        if not jobs:
            sys.exit(f"[para] {a.model}: no selected rows; run postprocess.py --stage select first")
        out_dir = Path(a.out_dir) if a.out_dir else C.PARA / a.model
    jobs = [j for j in jobs if C.shard_of(j["job_id"], a.nshards) == a.shard
            and C.shard_of(j["job_id"] + "#sub", a.nsub) == a.sub]
    out_dir.mkdir(parents=True, exist_ok=True)
    part = f"-p{a.sub}of{a.nsub}" if a.nsub > 1 else ""
    out = out_dir / f"{a.stage}-s{a.shard}of{a.nshards}{part}.jsonl"

    existing = C.read_dir(out_dir)
    if a.stage == "gen":
        done = {r["job_id"] for r in existing}
    else:                          # a paraphrase only counts if it was of the current body
        allp = C.read_dir_all(out_dir)
        done = {j["job_id"] for j in jobs
                if any(r.get("body_sha") == j["body_sha"] for r in allp.get(j["job_id"], []))}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"[{a.stage}] {a.model} shard {a.shard}/{a.nshards} ({m['hf']}): plan={len(jobs)} "
          f"done={len(jobs) - len(todo)} todo={len(todo)} -> {out}", flush=True)
    if not todo:
        return

    import vllm
    from vllm import LLM, SamplingParams

    tmpl = (C.SCRIPTS / "templates" / m["chat_template"]).read_text() \
        if m.get("chat_template") else None
    # fp16: Quadro RTX 6000 is sm_75 (no bf16 fast path, no FlashAttention-2)
    llm = LLM(model=m.get("load", m["hf"]), dtype="float16", gpu_memory_utilization=a.gpu_frac,
              max_model_len=a.max_model_len, seed=C.BASE_SEED)

    t0 = time.time()
    n_tok = 0
    with open(out, "a") as fh:
        for s in range(0, len(todo), a.chunk):
            chunk = todo[s: s + a.chunk]
            convs = [[{"role": "system", "content": j["system"]},
                      {"role": "user", "content": j["user"]}] for j in chunk]
            sps = [SamplingParams(max_tokens=C.MAX_TOKENS, seed=j["seed"], **m["sampling"])
                   for j in chunk]
            outs = llm.chat(convs, sps, use_tqdm=False, chat_template=tmpl,
                            chat_template_kwargs=m["chat_kwargs"] or None)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for j, o in zip(chunk, outs):
                g = o.outputs[0]
                n_tok += len(g.token_ids)
                rec = dict(j)
                rec.update(model_key=a.model, model_hf=m["hf"], model_loaded=m.get("load", m["hf"]),
                           vendor=m["vendor"], source=m["source"], stage=a.stage,
                           sampling=m["sampling"], max_tokens=C.MAX_TOKENS,
                           chat_kwargs=m["chat_kwargs"],
                           raw_text=g.text, finish_reason=g.finish_reason,
                           n_prompt_tokens=len(o.prompt_token_ids),
                           n_output_tokens=len(g.token_ids),
                           vllm_version=vllm.__version__, generated_at=now)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            el = time.time() - t0
            print(f"[{a.stage}] {a.model} s{a.shard} {s + len(chunk)}/{len(todo)}  "
                  f"{el:.0f}s  {n_tok / el:.0f} out-tok/s", flush=True)
    print(f"[{a.stage}] {a.model} s{a.shard} finished {len(todo)} jobs in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
