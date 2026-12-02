#!/usr/bin/env bash
set -euo pipefail

project="$(cd "$(dirname "$0")/.." && pwd)"
runtime="${VLA_VALIDATION_ROOT:-$(dirname "$project")/vla-state-action-validation}"
case "${1:-}" in
  libero)
    exec "$runtime/libero/run_smoke.sh" lerobot-adapter
    ;;
  robotwin)
    export VLA_GPU="${VLA_GPU:-1}"
    export VLA_SMOKE_TARGET=adapter LEROBOT_ROBOTWIN_OFFICIAL_INSTRUCTION=1
    export LEROBOT_ROBOTWIN_INSTRUCTION_MAX="${LEROBOT_ROBOTWIN_INSTRUCTION_MAX:-100}"
    exec "$runtime/robotwin/bin/run_probe.sh"
    ;;
  *)
    printf 'Usage: %s {libero|robotwin}\n' "$0" >&2
    exit 2
    ;;
esac
