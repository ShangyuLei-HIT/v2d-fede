from __future__ import annotations

from types import SimpleNamespace

from robotwin_worker.server import WorkerState
from robotwin_worker.task_runtime import RoboTwinTaskRuntime


def test_worker_reuses_runtime_across_episode_boundaries(monkeypatch):
    created = []

    class Runtime:
        def __init__(self, root):
            self.starts = []
            created.append(self)

        def start(self, spec):
            self.starts.append(spec)
            return {"setup_digest": str(spec["seed"])}

        def close(self):
            pass

    monkeypatch.setattr("robotwin_worker.task_runtime.RoboTwinTaskRuntime", Runtime)
    worker = WorkerState(".")
    worker.start({"load_simulator": True, "seed": 0})
    worker.handle({"op": "episode.close"})
    worker.start({"load_simulator": True, "seed": 1})
    assert len(created) == 1
    assert [spec["seed"] for spec in created[0].starts] == [0, 1]


def test_close_preserves_one_healthy_task_but_clears_scene_state():
    runtime = RoboTwinTaskRuntime(".")
    closed = []
    task = SimpleNamespace(close_env=lambda **kw: closed.append(kw))
    runtime.task = task
    runtime._task_key = ("task", "config", ("aloha",))
    runtime._setup_complete = True
    runtime.actors = {"old": object()}
    runtime.tick = 123
    runtime.spec = {"clear_cache_freq": 1}
    runtime.close()
    runtime.close()  # pool release may repeat an explicit episode.close
    assert runtime._cached_task is task
    assert runtime.actors == {}
    assert runtime.tick == 0
    assert runtime.task is None
    assert closed == [{"clear_cache": True}]


def test_failed_setup_is_not_retained_for_reuse():
    runtime = RoboTwinTaskRuntime(".")
    runtime.task = SimpleNamespace(close_env=lambda **kw: None)
    runtime._setup_complete = False
    runtime._cached_task = object()
    runtime._cached_task_key = ("old",)
    runtime.close()
    assert runtime._cached_task is None
    assert runtime._cached_task_key is None


def test_cached_task_clears_expert_actor_aliases_but_reuses_robot_planners():
    class Task:
        def __init__(self):
            self.defaults = ["fresh"]

    task = Task()
    robot = task.robot = SimpleNamespace(left_planner=object(), right_planner=object())
    task.last_actor = object()
    task.block1 = object()
    task.counter = 500
    task.defaults.append("dirty")
    original_identity = id(task)
    RoboTwinTaskRuntime._reset_cached_task(task)
    assert id(task) == original_identity and task.robot is robot
    assert vars(task) == {"defaults": ["fresh"], "robot": robot}
