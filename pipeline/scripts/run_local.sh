#!/bin/bash
# Full local pipeline for one model on the given GPUs:
#   gen (rejection rounds) -> select/backfill (up to 4x) -> paraphrase -> final export
# usage: bash scripts/run_local.sh phi-4 0,1
set -u
M=$1; GPUS=$2
cd "$(dirname "$0")/.."
PY=../.venv/bin/python
export CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1
for it in 1 2 3 4; do
  $PY scripts/gen_local.py --model $M --stage gen
  out=$($PY scripts/post.py select --models $M --update-plan 2>/dev/null | tail -1)
  echo "[select $it] $out"
  echo "$out" | grep -q '"short": {}' && break
done
$PY scripts/gen_local.py --model $M --stage para
$PY scripts/post.py final --models $M
echo "[run_local] $M finished"
