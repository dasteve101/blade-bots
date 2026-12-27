#!/usr/bin/env bash
# ./run.sh train [--run NAME] [--rivals] [--minutes M]   learn on the GPU
# ./run.sh getup                                        evolve poses to practise getting up from (processor)
# ./run.sh watch [--run NAME] [--port P]                 serve the game
# ./run.sh export [--run NAME]                           static copy in dist/, no Python needed
# ./run.sh check [cpu]                                   physics and browser-port checks
set -euo pipefail
cd "$(dirname "$0")"
# The RX 6700 XT (gfx1031) is not on ROCm's support list but runs gfx1030 code.
export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"
export PYTHONPATH=. PYTHONUNBUFFERED=1
cmd="${1:-watch}"; shift || true
case "$cmd" in
  train) exec .venv/bin/python -m combat.train "$@" ;;
  # neither of these needs the GPU, so keep it free for training
  getup|watch|export) export HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
    [ "$cmd" = getup ] && exec nice -n 10 .venv/bin/python -m combat.getup "$@"
    [ "$cmd" = watch ] && exec .venv/bin/python -m combat.serve "$@"
    exec .venv/bin/python -m combat.export "$@" ;;
  check) d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
    .venv/bin/python tests/check_physics.py "$@"
    .venv/bin/python tests/check_kernel.py
    if ls runs/*/latest.pt >/dev/null 2>&1; then     # browser port vs Python
      HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 .venv/bin/python tests/golden.py "$d" && node tests/check_port.mjs "$d"
    fi ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
