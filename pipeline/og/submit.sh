#!/bin/bash
# Queue one og_job.sh for <model> on <n> GPUs with >= <min GPU MB> each (A40/L40S = 46 GB,
# A100 = 80 GB; compute capability >= 8.0, CUDA >= 12 driver).  Queue the same model in two
# shapes as a hedge; the first to start runs, the other exits (see og_job.sh).
# The GPU nodes' START is (request_gpus >= 1) on a custom job attribute, hence +request_gpus.
# usage: bash og/submit.sh <model> <n_gpus> <min_gpu_mem_MB> [host_mem_GB] [bf16|fp8]
set -eu
M=$1; N=$2; GM=$3; HM=${4:-80}; VAR=${5:-bf16}
OG=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OG/logs" "$OG/sub"
SUB=$OG/sub/${M}_g${N}_m${GM}_${VAR}.sub
cat > "$SUB" <<SUBEOF
universe = vanilla
executable = $OG/og_job.sh
arguments = $M $VAR
initialdir = $OG
output = $OG/logs/condor_${M}_g${N}_${VAR}_\$(Cluster).out
error = $OG/logs/condor_${M}_g${N}_${VAR}_\$(Cluster).err
log = $OG/logs/condor.log
request_gpus = $N
+request_gpus = $N
request_cpus = $((4 * N + 4))
request_memory = ${HM}GB
request_disk = 3GB
# Ubuntu20 only: the AlmaLinux 9 nodes (H100, some A100) have no C compiler, which Triton needs
requirements = (CUDACapability >= 8.0) && (CUDAGlobalMemoryMb >= $GM) && (CUDADriverVersion >= 12.0) && (OpSysAndVer =?= "Ubuntu20")
should_transfer_files = NO
max_retries = 2
batch_name = manypens_$M
queue
SUBEOF
condor_submit "$SUB"
