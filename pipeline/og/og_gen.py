"""OrangeGrid driver: gen_api.py's scheduler against a vLLM server on the GPU node.

Plan, prompts, prompt variant, decoding (T=1, top-p=1, per-attempt seed, max 1,500 tokens),
rejection sampling and the record format are gen_api.py's, unchanged; only the endpoint
differs.  Every record gets `server` ("orangegrid:vllm-<v>:<GPU>x<n>") and `request_extra`.

  python og_gen.py --model qwen3.6-35b --stage gen  --base http://127.0.0.1:PORT/v1 --tag ...
  python og_gen.py --model gpt-oss-20b --calib 48   --base ...     # match the Data Lab setting

--calib re-asks the first N jobs the Data Lab API answered (same prompts, same seeds) under each
candidate request setting and keeps the one whose median reasoning length / output length is
closest to the API's on those jobs (gpt-oss: reasoning effort low vs medium).  The result is
written to og/out/calib_<model>.json and used by the later --stage runs.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OG = Path(__file__).resolve().parent
sys.path.insert(0, str(OG.parent / "scripts"))
import wcommon as W  # noqa: E402
import gen_api as G  # noqa: E402
from post import read_jsonl_safe  # noqa: E402

# Candidate request settings.  The Data Lab records show no thinking for Qwen and Gemma
# (no reasoning field, no think tags) and short reasoning for gpt-oss (median 92 chars).
CANDIDATES = {
    "gpt-oss-20b": [{"reasoning_effort": "low"}, {"reasoning_effort": "medium"}],
    "gemma4-26b": [{}],
    "qwen3.6-35b": [{"chat_template_kwargs": {"enable_thinking": False}}],
    # vLLM recipe: thinking is on by default, reasoning_effort "none" turns it off
    "qwen4-35b": [{"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}],
}


def make_call(extra: dict, tag: str):
    def call(cl, model_key: str, j: dict):
        spec = W.API_MODELS[model_key]
        seed = j["seed"] + 10_000_000 * j["attempt"]
        t = time.time()
        r = cl.chat.completions.create(
            model=spec["api"],
            messages=[{"role": "system", "content": j["system"]}, {"role": "user", "content": j["user"]}],
            max_tokens=W.MAX_TOKENS, seed=seed, extra_body=extra or None, **W.SAMPLING)
        el = time.time() - t
        msg = r.choices[0].message
        ex = msg.model_extra or {}
        reasoning = ex.get("reasoning_content") or ex.get("reasoning") or ""
        return dict(raw_text=msg.content or "", reasoning=reasoning, finish_reason=r.choices[0].finish_reason,
                    n_prompt_tokens=r.usage.prompt_tokens, n_output_tokens=r.usage.completion_tokens,
                    latency_s=round(el, 2), seed_used=seed, served_model=r.model, server=tag,
                    request_extra=extra)
    return call


def _med(xs):
    return statistics.median(xs) if xs else 0.0


def calibrate(model: str, n: int, cl, tag: str, conc: int) -> dict:
    api = [r for r in read_jsonl_safe(W.RAW / f"{model}.jsonl")
           if not r.get("error") and not r.get("server") and r.get("attempt") == 0]
    api.sort(key=lambda r: (r["idx"], r["domain"], r["veracity"]))
    api = api[:n]
    ref = dict(reasoning_chars=_med([len(r.get("reasoning") or "") for r in api]),
               out_tokens=_med([r["n_output_tokens"] for r in api]),
               refusal=sum(r["refusal"] for r in api) / max(1, len(api)))
    report = dict(model=model, n=len(api), api=ref, options=[])
    best, best_d = None, math.inf
    for extra in CANDIDATES[model]:
        call = make_call(extra, tag)
        with ThreadPoolExecutor(conc) as ex:
            outs = list(ex.map(lambda r: call(cl, model, r), api))
        got = dict(reasoning_chars=_med([len(o["reasoning"]) for o in outs]),
                   out_tokens=_med([o["n_output_tokens"] for o in outs]),
                   refusal=sum(W.is_refusal(o["raw_text"]) for o in outs) / max(1, len(outs)))
        # distance: log-ratio of median reasoning length (gpt-oss) or of output length
        key = "reasoning_chars" if ref["reasoning_chars"] > 0 else "out_tokens"
        d = abs(math.log((got[key] + 1) / (ref[key] + 1)))
        if ref["reasoning_chars"] == 0 and got["reasoning_chars"] > 50:    # thinking leaked
            d += 10
        report["options"].append(dict(extra=extra, got=got, distance=round(d, 3)))
        print(f"[calib] {model} {extra}: {got}  vs API {ref}  d={d:.3f}", flush=True)
        if d < best_d:
            best, best_d = extra, d
    report["chosen"] = best
    (OG / "out").mkdir(exist_ok=True)
    (OG / "out" / f"calib_{model}.json").write_text(json.dumps(report, indent=1))
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--stage", choices=["gen", "para"], default="gen")
    ap.add_argument("--base", required=True)
    ap.add_argument("--tag", default="orangegrid")
    ap.add_argument("--conc", type=int, default=128)
    ap.add_argument("--calib", type=int, default=0)
    a = ap.parse_args(argv)

    from openai import OpenAI
    W.client = lambda: OpenAI(base_url=a.base, api_key="EMPTY", timeout=1800, max_retries=0)
    if a.calib:
        calibrate(a.model, a.calib, W.client(), a.tag, min(a.conc, 64))
        return
    cands = CANDIDATES[a.model]
    cf = OG / "out" / f"calib_{a.model}.json"
    extra = json.loads(cf.read_text())["chosen"] if cf.exists() else cands[0]
    print(f"[og] {a.model} {a.stage}: request extra = {extra}", flush=True)
    G.call = make_call(extra, a.tag)
    G.main(["--stage", a.stage, "--models", a.model, "--max-concurrent", str(a.conc)])


if __name__ == "__main__":
    main()
