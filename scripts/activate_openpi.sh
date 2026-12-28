# Source in bash after the OpenPI setup check succeeds.
source "$PWD"/pi_setup/runtime/bin/activate
export OPENPI_DATA_HOME="$PWD"/models/openpi
export UV_CACHE_DIR="$PWD"/pi_setup/cache
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export GIT_LFS_SKIP_SMUDGE=1
export WANDB_MODE=offline
export PYTHONNOUSERSITE=1
