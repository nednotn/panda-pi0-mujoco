#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/activate_openpi.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=offline JAX_COMPILATION_CACHE_DIR="$PWD/outputs/g1_setup/jax_cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
unset XLA_PYTHON_CLIENT_MEM_FRACTION
gpu="${1:?GPU index required}"
case "$gpu" in 0|1|3|4|5|6|7) ;; *) echo "GPU selection refused"; exit 1;; esac
export G1_INDEX="$gpu"
IFS=, read -r idx uuid free total < <(nvidia-smi --id="$gpu" --query-gpu=index,uuid,memory.free,memory.total --format=csv,noheader,nounits)
uuid="${uuid// /}"
[[ "$idx" == "$gpu" && "$uuid" == GPU-* && "$uuid" != "${PANDA_EXCLUDED_GPU_UUID:-}" ]]
export CUDA_VISIBLE_DEVICES="$uuid"
export JAX_PLATFORMS=cuda,cpu
budget=$((free-1150))
if ((budget>8000)); then budget=8000; fi
if ((budget<2400)); then echo "Insufficient headroom on selected card: $free"; exit 3; fi
export G1_BUDGET="$budget"
total="${total// /}"
fraction=$(awk -v b="$budget" -v t="$total" 'BEGIN{printf "%.6f",b/t}')
[[ "$fraction" =~ ^0\.[0-9]+$ ]]
export XLA_CLIENT_MEM_FRACTION="$fraction"
echo "$(date -Is) GPU=$idx uuid=$CUDA_VISIBLE_DEVICES free=$free MiB pool=$G1_BUDGET MiB"
