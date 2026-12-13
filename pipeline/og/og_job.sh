#!/bin/bash
# HTCondor job: one model, full pipeline on this GPU node, like scripts/run_local.sh:
#   vLLM server -> calibrate request setting -> gen (rejection rounds) -> select/backfill (<=4x)
#   -> paraphrase.  `post.py final` and the merge into the lab copy run on the lab machine.
# usage: og_job.sh <model> [bf16|fp8]   (fp8 = the vendor FP8 checkpoint, for one 48 GB GPU)
# Several submissions of the same model (different GPU shapes) may be queued as a hedge: the
# first to start takes locks/<model> (mkdir is atomic on NFS); the others wait <= 6 min, exit.
set -u
M=$1
VAR=${2:-bf16}
# condor starts jobs without HOME
export HOME=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
export USER=${USER:-$(id -un)}
[ -n "$HOME" ] || export HOME=$(cd "$(dirname "$0")/../../../../.." && pwd)   # .../og -> ~
OG=$(cd "$(dirname "$0")" && pwd)
PIPE=$(dirname "$OG")
ENV=$HOME/envs/vllm035
[ "$M" = qwen4-35b ] && ENV=$HOME/envs/vllmnightly   # Qwen4 needs vLLM >= 0.36 (nightly)
PY=$ENV/bin/python
mkdir -p "$OG/locks" "$OG/logs" "$OG/done"
[ -f "$OG/done/$M" ] && { echo "$M already finished"; exit 0; }

# every run keeps its own log (condor overwrites .out/.err when it re-runs a job)
RUNLOG=$OG/logs/run_${M}_${VAR}_$(hostname -s)_$(date -u +%m%d_%H%M%S).log
exec > >(tee -a "$RUNLOG") 2>&1

LOCK=$OG/locks/$M
got=0
for t in 1 2 3 4 5 6; do   # a holder killed without cleanup goes stale (heartbeat every 60 s)
  if mkdir "$LOCK" 2>/dev/null; then got=1; break; fi
  hb=$(stat -c %Y "$LOCK/heartbeat" 2>/dev/null || echo 0)
  if [ $(( $(date +%s) - hb )) -gt 180 ]; then
    echo "[job] stale lock ($(cat "$LOCK/owner" 2>/dev/null)), taking over"; rm -rf "$LOCK"; continue
  fi
  [ -f "$OG/done/$M" ] && { echo "$M already finished"; exit 0; }
  sleep 60
done
[ $got = 1 ] || { echo "another job is running $M ($(cat "$LOCK/owner" 2>/dev/null))"; exit 0; }
touch "$LOCK/heartbeat"
echo "$(hostname -s) pid=$$ start=$(date -u +%FT%TZ) gpus=${CUDA_VISIBLE_DEVICES:-?}" > "$LOCK/owner"
( while true; do touch "$LOCK/heartbeat"; sleep 60; done ) &
HB=$!
# resource monitor (the 2026-12-10 gpt-oss run was killed from outside with no message)
MON=${RUNLOG%.log}.mon
( cg=$(grep -E '^0::|:memory:' /proc/self/cgroup | head -1 | cut -d: -f3)
  while true; do
    m=$(cat /sys/fs/cgroup$cg/memory.current /sys/fs/cgroup/memory$cg/memory.usage_in_bytes 2>/dev/null | head -1)
    ev=$(grep -h oom_kill /sys/fs/cgroup$cg/memory.events /sys/fs/cgroup/memory$cg/memory.oom_control 2>/dev/null | tr '\n' ' ')
    d=$(du -sm "${_CONDOR_SCRATCH_DIR:-/tmp}" 2>/dev/null | cut -f1)
    echo "$(date -u +%T) cgroup_mem_MB=$(( ${m:-0} / 1048576 )) scratch_MB=${d:-?} $ev"
    sleep 60
  done ) >> "$MON" 2>&1 &
MP=$!
VP=""
cleanup() { [ -n "$VP" ] && kill "$VP" 2>/dev/null; sleep 5; [ -n "$VP" ] && kill -9 "$VP" 2>/dev/null; kill "$HB" "$MP" 2>/dev/null; rm -rf "$LOCK"; }
trap cleanup EXIT

for i in $(seq 1 90); do [ -f "$ENV/.ready" ] && break; sleep 20; done   # env verified by hand
[ -f "$ENV/.ready" ] || { echo "[job] $ENV not ready"; exit 1; }
export HF_HOME=$HOME/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
SCR=${_CONDOR_SCRATCH_DIR:-/tmp/mgfake_$$}; mkdir -p "$SCR"
# compile caches on the NFS home, not in the slot's small scratch disk (request_disk 3 GB)
CC=$HOME/.cache/og_cache/$(hostname -s); mkdir -p "$CC"
export TRITON_CACHE_DIR=$CC/triton VLLM_CACHE_ROOT=$CC/vllm TORCHINDUCTOR_CACHE_DIR=$CC/inductor \
       XDG_CACHE_HOME=$CC/cache FLASHINFER_WORKSPACE_BASE=$CC TMPDIR=$SCR
export PATH=$ENV/bin:$PATH
# the nodes' driver is CUDA 12.8; the vLLM 0.35 / nightly wheels are CUDA 13 -> forward-compat libcuda
DRV=$(nvidia-smi | grep -o "CUDA Version: [0-9]*" | awk '{print $3}')
if [ "${DRV:-0}" -lt 13 ]; then
  export LD_LIBRARY_PATH=$ENV/cuda-compat:${LD_LIBRARY_PATH:-} TRITON_LIBCUDA_PATH=$ENV/cuda-compat
fi
export VLLM_USE_FLASHINFER_SAMPLER=0   # torch sampler: no FlashInfer JIT (no nvcc on the nodes); same distribution

# condor gives short UUIDs (GPU-c9c9d4a9); vLLM looks them up in NVML, which needs the full UUID
if [[ "${CUDA_VISIBLE_DEVICES:-}" == GPU-* ]]; then
  full=""
  for g in $(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' '); do
    u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | tr -d ' ' | grep -m1 "^$g")
    full="${full:+$full,}${u:-$g}"
  done
  export CUDA_VISIBLE_DEVICES=$full
fi
NG=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ /-/g')
VV=$($PY -c "import vllm; print(vllm.__version__)" 2>/dev/null)
TAG="orangegrid:vllm-$VV:${GPU}x$NG"
[ "$VAR" = fp8 ] && TAG="$TAG:fp8"
echo "[job] $M on $(hostname -s): $TAG driver-cuda=$DRV CVD=${CUDA_VISIBLE_DEVICES:-}"

UTIL=0.92
case $M in
  gpt-oss-20b) HF=openai/gpt-oss-20b;        SERVED=gpt-oss-20b;     MM=() ;;
  gemma4-26b)  HF=google/gemma-4-26B-A4B-it; SERVED=gemma-4-26b-a4b; MM=(--language-model-only) ;;
  qwen3.6-35b) HF=Qwen/Qwen3.6-35B-A3B;      SERVED=qwen3.6-35b-a3b; MM=(--language-model-only) ;;
  qwen4-35b)   HF=Qwen/Qwen4-35B-A3B;        SERVED=qwen4-35b-a3b
               MM=(--language-model-only --trust-remote-code --reasoning-parser qwen4)   # vLLM recipe
               export VLLM_ENGINE_READY_TIMEOUT_S=3600 ;;
  *) echo "unknown model $M"; exit 2 ;;
esac
[ "$NG" = 1 ] && [ "$M" = qwen3.6-35b ] && UTIL=0.95   # 67 GiB of weights on one 80 GB card
NSEQ=256
if [ "$VAR" = fp8 ]; then   # official Qwen FP8 checkpoints; Gemma: RedHatAI FP8-dynamic (no Google FP8)
  case $M in
    gemma4-26b)  HF=RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic ;;
    qwen3.6-35b) HF=Qwen/Qwen3.6-35B-A3B-FP8; UTIL=0.95 ;;
    qwen4-35b)   HF=Qwen/Qwen4-35B-A3B-FP8;   UTIL=0.95; [ "$NG" = 1 ] && NSEQ=64 ;;   # ~40 GB on the GPU
  esac
fi

PORT=$(( 20000 + RANDOM % 20000 ))
VLOG=$OG/logs/vllm_${M}_$(hostname -s)_$(date -u +%m%d_%H%M).log
vllm serve "$HF" --served-model-name "$SERVED" --host 127.0.0.1 --port $PORT \
  --tensor-parallel-size "$NG" --max-model-len 4096 --gpu-memory-utilization $UTIL \
  --max-num-seqs $NSEQ --seed 20240513 "${MM[@]}" > "$VLOG" 2>&1 &
VP=$!
for i in $(seq 1 270); do
  $PY -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5)" 2>/dev/null && break
  kill -0 $VP 2>/dev/null || { echo "[job] vLLM died during start-up"; tail -40 "$VLOG"; exit 1; }
  sleep 10
done
echo "[job] vLLM up after $((i * 10)) s"
BASE=http://127.0.0.1:$PORT/v1

run() {   # run a python step; abort the job if vLLM dies meanwhile
  "$@" & local p=$!
  while kill -0 $p 2>/dev/null; do
    kill -0 $VP 2>/dev/null || { echo "[job] vLLM died"; kill $p; tail -40 "$VLOG"; exit 1; }
    sleep 20
  done
  wait $p
}

[ -f "$OG/out/calib_$M.json" ] || run $PY "$OG/og_gen.py" --model "$M" --calib 48 --base $BASE --tag "$TAG"
for it in 1 2 3 4; do
  run $PY "$OG/og_gen.py" --model "$M" --stage gen --base $BASE --tag "$TAG" --conc 160
  out=$(cd "$PIPE" && $PY scripts/post.py select --models "$M" --update-plan 2>/dev/null | tail -1)
  echo "[select $it] $out"
  echo "$out" | grep -q '"short": {}' && break
done
run $PY "$OG/og_gen.py" --model "$M" --stage para --base $BASE --tag "$TAG" --conc 160
(cd "$PIPE" && $PY scripts/post.py select --models "$M" | tail -1)
date -u +%FT%TZ > "$OG/done/$M"
echo "[job] $M finished"
