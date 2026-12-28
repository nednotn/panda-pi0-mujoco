#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec >>outputs/panda_pi0_g3_raw10k.console.log 2>&1
echo "$(date -Is) raw_dataset finetune from G3 025000"
case "$1" in 1|3|4|5|6|7) gpu_id="$1";; *) echo "Refusing GPU selection"; exit 2;; esac
shift
source scripts/pi0_g1_env.sh "$gpu_id"
unset XLA_FLAGS
export TMPDIR=/tmp
if (( G1_BUDGET < 5600 )); then echo 'Low GPU headroom'; exit 2; fi
resident=0
if (( G1_BUDGET >= 7200 )); then resident=3; fi
setup=outputs/raw10k_setup
cache="$(cat "$setup/cache_path")"
if [[ -f "$setup/data.failed" ]]; then echo 'Check data.log'; exit 1; fi
if [[ ! -f "$cache/rgb.npy" ]] && ! tmux has-session -t '=raw10k_rgb' 2>/dev/null; then
    cache="$(mktemp -d /dev/shm/pi0_raw10k_XXXXXXXX)"
    echo "$cache" > "$setup/cache_path"
    CUDA_VISIBLE_DEVICES="" python -B -u scripts/pi0_raw10k_data.py "$cache"
fi
exec python -B -u scripts/train_pi0_raw10k.py --width 2 --resident "$resident" --cache "$cache" "$@"
