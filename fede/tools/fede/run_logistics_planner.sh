#!/usr/bin/env bash
# Isolated source-model ASPIRE/cuRobo adapter. This does not start a campaign.
set -euo pipefail
planner_project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p "$planner_project_root/.cache/warp" "$planner_project_root/.runtime/tmp"
export PYTHONPATH="$planner_project_root/src:$planner_project_root/renference/code/ASPIRE/src"
export PYTHONPYCACHEPREFIX="$planner_project_root/.cache/pycache"
export XDG_CACHE_HOME="$planner_project_root/.cache"
export WARP_CACHE_PATH="$planner_project_root/.cache/warp"
export TMPDIR="$planner_project_root/.runtime/tmp"
exec "$planner_project_root/.venv-logistics-planning/bin/python" -m fede.eal.logistics_planning_service "$@"
