#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
runtime="${VLA_VALIDATION_ROOT:-$(dirname "$project")/vla-state-action-validation}"
benchmark="$1"
shift
shared_packages="$runtime/client/venv/lib/python3.12/site-packages"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

case "$benchmark" in
  libero)
    base="$runtime/libero"
    python="$base/.venv-lean/bin/python"
    export PYTHONPATH="$base/asset-source/robosuite-native:$base/lerobot070_overlay:$shared_packages"
    export LIBERO_CONFIG_PATH="$base/libero-config"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$base/nvidia-egl.json"
    export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${VLA_SIM_GPU:-0}"
    export NUMBA_CACHE_DIR="$base/numba-cache"
    ;;
  robotwin)
    base="$runtime/robotwin"
    python="$base/env/bin/python"
    cuda="$base/cuda-12.8/targets/x86_64-linux"
    torch_lib="${VLA_TORCH_LIB:-$(dirname "$runtime")/miniforge3/envs/lerobot/lib/python3.12/site-packages/torch/lib}"
    export CUDA_VISIBLE_DEVICES="${VLA_SIM_GPU:-1}"
    export VK_DRIVER_FILES="$base/nvidia-vulkan.json" VK_ICD_FILENAMES="$base/nvidia-vulkan.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES="$base/nvidia-egl.json"
    export PYTHONPATH="$base/RoboTwin:$base/RoboTwin/envs/curobo/src:$base/lerobot070-overlay:$shared_packages"
    export LD_LIBRARY_PATH="$torch_lib:$cuda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export WARP_CACHE_PATH="$base/cache/warp" XDG_CACHE_HOME="$base/cache/xdg"
    export LEROBOT_ROBOTWIN_OFFICIAL_INSTRUCTION=1
    export LEROBOT_ROBOTWIN_INSTRUCTION_MAX="${LEROBOT_ROBOTWIN_INSTRUCTION_MAX:-100}"
    cd "$base/RoboTwin"
    ;;
  *)
    printf 'Unknown simulation backend: %s\n' "$benchmark" >&2
    exit 2
    ;;
esac
exec "$python" -c 'from lerobot.scripts.lerobot_env_server import main; main()' "$@"
