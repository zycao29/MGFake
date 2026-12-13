"""Local vLLM fallback for >=15B generators the Data Lab cluster could not start.

Same plan, prompts, decoding (temperature 1, top-p 1, per-attempt seed), rejection
sampling and record format as gen_api.py, so post.py treats both identically.

  CUDA_VISIBLE_DEVICES=0,1 python gen_local.py --model phi-4 --stage gen [--limit 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wcommon as W  # noqa: E402
from wcommon import C  # noqa: E402
from gen_api import gen_jobs, para_jobs  # noqa: E402

LOCAL = {
    "deepseek-v2-lite": dict(hf="deepseek-ai/DeepSeek-V2-Lite-Chat", tp=2, max_len=4096),
    # thinking off, as for Qwen3-8B in v2 (gpt-3.5-turbo is not a reasoning model)
    "qwen3-14b": dict(hf="Qwen/Qwen3-14B", tp=2, max_len=4096, chat_kwargs={"enable_thinking": False}),
    "phi-4": dict(hf="microsoft/phi-4", tp=2, max_len=4096),
    # text-only Mistral Small 3 (2501) = the Data Lab API's "mistral-small-24b"; 48 GB in fp16,
    # so 8 GB per GPU are kept in CPU memory
    "mistral-small-24b": dict(hf="mistralai/Mistral-Small-24B-Instruct-2501", tp=2, max_len=4096,
                              cpu_offload_gb=8),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["gen", "para"], default="gen")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first K jobs per cell")
    ap.add_argument("--gpu-frac", type=float, default=0.90)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    spec, loc = W.API_MODELS[a.model], LOCAL[a.model]

    from vllm import LLM, SamplingParams
    import vllm
    kw = {k: loc[k] for k in ("tokenizer_mode", "config_format", "load_format", "cpu_offload_gb",
                              "limit_mm_per_prompt") if k in loc}
    llm = LLM(model=loc["hf"], dtype="float16", tensor_parallel_size=loc["tp"],
              gpu_memory_utilization=a.gpu_frac, max_model_len=loc["max_len"], seed=C.BASE_SEED,
              enforce_eager=False, **kw)
    out_path = Path(a.out) if a.out else (W.RAW if a.stage == "gen" else W.PARA) / f"{a.model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    limit = W.MAX_ATTEMPTS if a.stage == "gen" else W.PARA_ATTEMPTS
    rnd = 0
    while True:
        todo = gen_jobs(a.model) if a.stage == "gen" else para_jobs(a.model)
        if a.limit is not None:
            todo = [j for j in todo if j["idx"] < a.limit]
        if a.out:                                   # smoke test into a side file: one round
            todo = [j for j in todo if j["attempt"] == 0] if rnd == 0 else []
        if not todo:
            break
        print(f"[{a.stage}] {a.model} round {rnd}: {len(todo)} jobs", flush=True)
        t0, ntok = time.time(), 0
        for s in range(0, len(todo), 512):
            chunk = todo[s:s + 512]
            convs = [[{"role": "system", "content": j["system"]}, {"role": "user", "content": j["user"]}]
                     for j in chunk]
            sps = [SamplingParams(max_tokens=W.MAX_TOKENS, seed=j["seed"] + 10_000_000 * j["attempt"],
                                  **W.SAMPLING) for j in chunk]
            outs = llm.chat(convs, sps, use_tqdm=False, chat_template_kwargs=loc.get("chat_kwargs"))
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with open(out_path, "a") as fh:
                for j, o in zip(chunk, outs):
                    g = o.outputs[0]
                    ntok += len(g.token_ids)
                    rec = dict(j)
                    rec.update(model_key=a.model, model_api=f"local:{loc['hf']}", model_name=spec["name"],
                               vendor=spec["vendor"], stage=a.stage, sampling=W.SAMPLING,
                               max_tokens=W.MAX_TOKENS, refusal=W.is_refusal(g.text),
                               generated_at=now, raw_text=g.text, reasoning="",
                               finish_reason=g.finish_reason, n_prompt_tokens=len(o.prompt_token_ids),
                               n_output_tokens=len(g.token_ids), latency_s=None,
                               seed_used=j["seed"] + 10_000_000 * j["attempt"],
                               served_model=f"vllm-{vllm.__version__}-fp16-tp{loc['tp']}")
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            el = time.time() - t0
            print(f"  {s + len(chunk)}/{len(todo)}  {el:.0f}s  {ntok / el:.0f} tok/s", flush=True)
        rnd += 1
        if rnd >= limit:
            break
    print("done", flush=True)


if __name__ == "__main__":
    main()
