#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec >>outputs/panda_pi0_g3.console.log 2>&1
echo "$(date -Is) G3 bootstrap"
gpu_index="${1:?Physical GPU required}"
shift
source scripts/pi0_g1_env.sh "$gpu_index"
# Match G1's convolution autotuning and use its existing compiled kernels.
unset XLA_FLAGS
export TMPDIR=/tmp
if (( G1_BUDGET < 4700 )); then echo 'Low GPU headroom'; exit 2; fi
resident=0
if (( G1_BUDGET >= 7200 )); then resident=3; fi
cache="$(cat outputs/g3_setup/cache_path)"
if [[ ! -f "$cache/rgb.npy" ]] && ! tmux has-session -t '=g3_rgb' 2>/dev/null; then
    cache="$(mktemp -d /dev/shm/pi0_g3_XXXXXXXX)"
    echo "$cache" > outputs/g3_setup/cache_path
    CUDA_VISIBLE_DEVICES="" python -B -u scripts/pi0_g3_data.py "$cache"
fi
exec python -B -u scripts/train_pi0_g3.py --width 2 --resident "$resident" --cache "$cache" "$@"
