# Cluster runs (HTCondor + vLLM)

Four of the >=14B generators (gpt-oss-20b, Gemma-4-26B-A4B, Qwen3.6-35B-A3B, Qwen4-35B-A3B) were
served partly by a university LLM service and partly by vLLM on an HTCondor GPU cluster. The cluster
runs reuse `gen_api.py` unchanged (same job manifest, prompts, prompt variant, decoding, seeds,
rejection sampling and record format); `og_gen.py` only points the client at a vLLM server started
inside the job. Every row records its serving stack in `server`
(`orangegrid:vllm-<version>:<GPU>x<n>[:fp8]`, `datalab-api`, `local-vllm-fp16`).

For gpt-oss, `og_gen.py --calib 48` re-asks 48 already-answered jobs with the same seeds at reasoning
effort low and medium and keeps the setting whose median reasoning length matches the service's
(result: low).

```
og_gen.py    driver: calibration + generation/paraphrase through gen_api's scheduler
og_job.sh    condor executable: start vLLM -> calibrate -> generate/select -> paraphrase
submit.sh    queue one model:  bash og/submit.sh <model> <n_gpus> <min_gpu_mem_MB> [host_mem_GB] [bf16|fp8]
pull_og.sh   copy cluster outputs back (set OG_REMOTE=user@login-node:path/to/pipeline)
merge_og.py  append the cluster rows to outputs/raw*/<model>.jsonl (append-only; dedup key includes body hash and timestamp)
```

Environment used: Python 3.12, `vllm==0.35.0`, `cuda-compat=13.0` on nodes with a CUDA 12.8 driver.
