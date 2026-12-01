from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_robotwin_30_task_split_is_frozen_and_disjoint():
    config_path = ROOT / "configs/fede/splits/robotwin_v1_30task.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source = Path(config["source"]["path"])
    source_tasks = []
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if (
                isinstance(key, ast.Constant)
                and key.value == "task_name"
                and isinstance(value, ast.Constant)
            ):
                source_tasks.append(value.value)

    assert hashlib.sha256(source.read_bytes()).hexdigest() == config["source"]["sha256"].split(":", 1)[1]
    assert len(source_tasks) == config["source"]["task_count"] == 50
    assert len(config["tasks"]) == 30
    split_tasks = config["splits"]
    assert {name: len(items) for name, items in split_tasks.items()} == {
        "train": 18,
        "dev": 6,
        "test": 6,
    }
    assert set().union(*map(set, split_tasks.values())) == set(config["tasks"])
    assert sum(map(len, split_tasks.values())) == len(set().union(*map(set, split_tasks.values())))
    ranges = config["seed_ranges"]
    assert ranges["train"][1] < ranges["dev"][0] < ranges["dev"][1] < ranges["test"][0]
