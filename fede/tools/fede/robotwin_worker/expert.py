from __future__ import annotations

from .executor import BlockExecutor


def run_expert(facade, source, **kwargs):
    return BlockExecutor(facade, **kwargs).run(source, attempt_id="expert")
