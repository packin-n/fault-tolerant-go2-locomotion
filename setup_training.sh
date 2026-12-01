#!/usr/bin/env bash
# Install the simulator and the Python packages needed to train the agent, from scratch (Linux, NVIDIA GPU with about 8 GB, about 25 GB of disk).
# All other code is already in source/ (see source/THIRD_PARTY.md).
#     ./setup_training.sh [folder for the Isaac Lab checkout, default ./isaac_deps]
# ENV_NAME overrides the conda environment's name (default me5418train). Needs conda, git and internet access. No sudo.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEPS="$(mkdir -p "${1:-$HERE/isaac_deps}" && cd "${1:-$HERE/isaac_deps}" && pwd)"
ENV_NAME="${ENV_NAME:-me5418train}"
ISAACLAB_COMMIT=37ddf626871758333d6ed89cf64ad702aef127d0    # Isaac Lab, tag v2.3.2

# 1. Python, PyTorch for CUDA 12.8 and Isaac Sim 5.1.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env create -n "$ENV_NAME" -f "$HERE/environment_training.yml"
conda activate "$ENV_NAME"

# 2. Isaac Lab's own installer wants sudo apt; flatdict needs pkg_resources at build time, so it is built first
pip install --no-build-isolation flatdict==4.0.1

# 3. Isaac Lab, at a fixed commit
[[ -d "$DEPS/IsaacLab/.git" ]] || git clone https://github.com/isaac-sim/IsaacLab.git "$DEPS/IsaacLab"
git -C "$DEPS/IsaacLab" checkout --detach "$ISAACLAB_COMMIT"
pip install -e "$DEPS/IsaacLab/source/isaaclab" -e "$DEPS/IsaacLab/source/isaaclab_assets" \
  -e "$DEPS/IsaacLab/source/isaaclab_tasks" -e "$DEPS/IsaacLab/source/isaaclab_rl"

# 4. The exact versions of the training runs. --no-deps: rsl-rl-lib would otherwise pull a torch and numpy Isaac Sim 5.1 cannot use
pip install --no-deps -r "$HERE/requirements_training_lock.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.nvidia.com

python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"
echo "Done. Next: conda activate $ENV_NAME, then the short training run in README.md."
