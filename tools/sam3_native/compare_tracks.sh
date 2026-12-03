#!/usr/bin/env bash
set -euo pipefail
SPJ_ROOT=${SPJ_ROOT:-/xs-train-nas/LingXiTeam/workspace/msh/my_code/spj}
source "$SPJ_ROOT/config/activate-sam3-native.sh"
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$PYTHON" -B "$SCRIPT_DIR/compare_tracks.py" "$@"
