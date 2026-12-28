#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec > >(tee -a outputs/panda_pi0_g1.console.log) 2>&1
echo "$(date -Is) Preparing pi0 G1 single GPU"
while tmux has-session -t '=g1_fast' 2>/dev/null; do sleep 4; done
test -f datasets/panda_pi0_g1/features.json || { echo 'Features missing'; exit 1; }
test -f outputs/g1_setup/reference.json
source scripts/pi0_g1_env.sh "${1:?specify GPU}"
shift
exec python -u -B scripts/train_pi0_g1.py "$@"
