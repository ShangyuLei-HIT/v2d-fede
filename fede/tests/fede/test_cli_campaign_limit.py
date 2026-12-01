"""Exercise CLI cell selection with an executor-free campaign runner."""
from __future__ import annotations

import asyncio
from collections import Counter

import pytest

from fede import cli


@pytest.mark.parametrize("command,task", [("batch", "stack_blocks_two"),
                                           ("calibrate", "stack_blocks_two"),
                                           ("calibrate", None)])
def test_seed_limit_executes_every_requested_group(tmp_path, monkeypatch, command, task):
    executed = []
    closed = []

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        async def execute_cell(self, cell, directory):
            executed.append((cell["group"], cell["seed"]))

        def close(self):
            closed.append(True)

    class Runner:
        def __init__(self, output, cells, **kwargs):
            self.cells = sorted(cells, key=lambda cell: cell["group"] != "E0")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        async def run(self, execute, *, limit, **kwargs):
            for cell in self.cells[:limit]:
                await execute(cell, tmp_path / cell["cell_id"])
            return {"executed": len(executed)}

    monkeypatch.setattr(cli, "_source_hashes", dict)
    monkeypatch.setattr(cli, "NativeExecutor", Executor)
    monkeypatch.setattr("fede.evaluation.campaign.CampaignRunner", Runner)
    argv = [command, "--seed", "10", "--limit", "5", "--groups", "E0", "B"]
    if task:
        argv += ["--task", task]
    args = cli.build_parser().parse_args(argv)
    result = asyncio.run(cli._campaign(args, {"backend": {}}, tmp_path))
    assert result == {"executed": 10}
    assert Counter(group for group, _ in executed) == {"E0": 5, "B": 5}
    assert {seed for _, seed in executed} == set(range(10, 15))
    assert closed == [True]


def test_matrix_limit_remains_global_cell_cap(tmp_path, monkeypatch):
    executed = []

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        async def execute_cell(self, cell, directory):
            executed.append(cell["cell_id"])

        def close(self):
            pass

    class Runner:
        def __init__(self, output, cells, **kwargs):
            self.cells = cells

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        async def run(self, execute, *, limit, **kwargs):
            for cell in self.cells[:limit]:
                await execute(cell, tmp_path / cell["cell_id"])
            return {"executed": len(executed)}

    monkeypatch.setattr(cli, "_source_hashes", dict)
    monkeypatch.setattr(cli, "NativeExecutor", Executor)
    monkeypatch.setattr("fede.evaluation.campaign.CampaignRunner", Runner)
    args = cli.build_parser().parse_args(["matrix", "--limit", "5", "--groups", "E0", "B"])
    result = asyncio.run(cli._campaign(args, {"backend": {}}, tmp_path))
    assert result == {"executed": 5}
    assert len(set(executed)) == 5
