from __future__ import annotations

from pathlib import Path


def render_replay(runtime, request, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return (
        runtime.render({**request, "out_dir": str(out_dir)})
        if hasattr(runtime, "render")
        else {"status": "unavailable"}
    )
