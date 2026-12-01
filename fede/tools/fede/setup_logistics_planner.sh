#!/usr/bin/env bash
# Reproducible planner-only environment in Public; never touches the Isaac venv.
set -euo pipefail
planner_project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
planner_entry="$planner_project_root/.venv-logistics-planning"
planner_source="$planner_project_root/renference/code/ASPIRE/third_party/curobo"
planner_commit=$(git -C "$planner_source" rev-parse HEAD)
[[ "$planner_commit" == a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9 ]] || {
  printf 'Pinned cuRobo source differs: %s\n' "$planner_commit" >&2
  exit 1
}
python3 - "$planner_entry" <<'PY'
import os,sys
from pathlib import Path
entry=Path(sys.argv[1])
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
    try:
        args=(proc/'cmdline').read_bytes().split(b'\0')
        if args and str(entry).encode() in args[0]:
            raise SystemExit('Planner runtime is active; preserve it until its process exits: PID '+proc.name)
    except (FileNotFoundError,PermissionError,ProcessLookupError): pass
PY
bash /workspace/.storage/create-public-venv.sh "$planner_entry" python3.12
export UV_CACHE_DIR="$planner_project_root/.cache/uv"
export TMPDIR="$planner_project_root/.runtime/tmp"
mkdir -p "$TMPDIR"
uv pip install --python "$planner_entry/bin/python" -r "$planner_project_root/configs/eal/logistics_planning_runtime.txt" -e "$planner_source"
