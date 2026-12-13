#!/bin/bash
# Full v2 run (resumable: rerun this script after any interruption).
cd "$(dirname "$0")/../.."
nohup .venv/bin/python generation_v2/scripts/run_v2.py --gpus ${GPUS:-2,3,4,5,6,7,8,9} \
    --gen-split granite3.3-8b=2 --para-shards-for granite3.3-8b=8,qwen3-8b=4,falcon3-7b=4 \
    >> generation_v2/logs/orchestrator.log 2>&1 &
echo "orchestrator pid $!"
