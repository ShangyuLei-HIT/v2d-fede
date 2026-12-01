"""Wire server for the isolated RoboTwin process.

The worker handles one request at a time.  Simulator imports are deliberately
inside ``episode.start`` so the orchestrator can remain simulator-free.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .registry import discover_embodiments, discover_tasks


class WorkerState:
    def __init__(self, root: str, gpu: int | None = None, *, fake: bool = False):
        self.root = Path(root).resolve()
        self.gpu = gpu
        self.fake = fake or os.environ.get("FEDE_WORKER_MODE") == "fake"
        self.episode = None
        self.started = time.monotonic()
        self._runtime = None
        if self.fake:
            from fede_runtime.fake_world import FakeWorker

            self._runtime = FakeWorker()

    def hello(self):
        if self.fake:
            return self._runtime.hello()
        versions = {}
        for name in ("sapien", "torch", "mplib", "curobo", "pytorch3d"):
            try:
                mod = __import__(name)
                versions[name] = getattr(mod, "__version__", "available")
            except Exception as exc:  # noqa: BLE001
                versions[name] = f"unavailable:{type(exc).__name__}"
        return {
            "schema": "fede.eal.worker.hello.v1",
            "worker": "robotwin",
            "pid": os.getpid(),
            "robotwin_root": str(self.root),
            "gpu": self.gpu,
            "python": sys.version.split()[0],
            "versions": versions,
            "tasks": discover_tasks(self.root),
            "embodiments": discover_embodiments(self.root),
            "capabilities": {
                "native_clone": "unavailable",
                "replay_prefix": "available",
                "recovery_endpoint": "attempt.recover",
                "checkpoint_capability": "prefix_replay",
                "branch_isolation": "fresh_episode_context",
                "native_injection": {
                    "scope": "expert.run and attempt.run",
                    "modes": [
                        "no_grasp",
                        "slip",
                        "translation",
                        "rotation",
                        "no_rotation",
                        "wrong_action",
                        "wrong_object",
                    ],
                    "metadata": "injected_failure with canonical sha256",
                },
                "sensors": [],
                "determinism_tier": "T1_state_tolerance",
            },
        }

    def handle(self, request: dict[str, Any]):
        op = request.get("op") or request.get("kind") or request.get("type")
        if op == "hello":
            return self.hello()
        if op == "episode.start":
            return self.start(request.get("episode_spec", request.get("spec", {})))
        if op == "episode.close":
            if self._runtime is not None and hasattr(self._runtime, "close"):
                self._runtime.close()
            self.episode = None
            return {"closed": True}
        if op == "shutdown":
            return {"shutdown": True}
        # A pluggable runtime can be installed by tests or a backend adapter.
        if self._runtime is not None:
            method = {
                "attempt.run": "run_attempt",
                "attempt.recover": "recover",
                "expert.run": "run_expert",
                "episode.replay": "replay",
                "render.replay": "render",
            }.get(op)
            if method:
                handler = getattr(self._runtime, method, None)
                if handler is not None:
                    return handler(request)
                return {
                    "status": "infra_error",
                    "reason": f"worker runtime does not implement {method}",
                }
        if op == "episode.replay":
            return {"status": "unavailable", "reason": "worker runtime not initialized"}
        if op in {"attempt.run", "attempt.recover", "expert.run", "render.replay"}:
            return {
                "status": "infra_error",
                "reason": "RoboTwin task runtime unavailable in this worker build",
            }
        raise ValueError(f"unknown worker operation: {op}")

    def start(self, spec):
        self.episode = dict(spec)
        if self.fake:
            info = self._runtime.start_episode(spec)
            info["episode_token"] = "epw-" + str(os.getpid()) + "-" + str(int(time.time() * 1000))
            return info
        if spec.get("load_simulator") or os.environ.get("FEDE_WORKER_REAL") == "1":
            from .task_runtime import RoboTwinTaskRuntime

            if self._runtime is None:
                self._runtime = RoboTwinTaskRuntime(self.root)
            info = self._runtime.start(spec)
        else:
            self.episode.setdefault("setup_digest", "unavailable")
            info = {
                "setup_digest": self.episode["setup_digest"],
                "unstable": False,
                "actor_registry": [],
                "public_anchors": {},
                "camera_config": {},
            }
        info["episode_token"] = "epw-" + str(os.getpid()) + "-" + str(int(time.time() * 1000))
        return info


async def serve(socket_path: str, state: WorkerState):
    from fede_runtime.wire import serve_unix

    async def dispatch(message):
        try:
            # RoboTwin setup performs synchronous SAPIEN/CuRobo CUDA warmup and
            # can take ~50s on a cold process.  Run only that boundary off the
            # asyncio event loop.  Attempts stay on the main thread because
            # BlockExecutor uses SIGALRM for its wall-time budget.
            if (message.get("op") or message.get("kind") or message.get("type")) == "episode.start":
                result = await asyncio.to_thread(state.handle, message)
            else:
                result = state.handle(message)
            if asyncio.iscoroutine(result):
                result = await result
            return {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(limit=8),
                },
            }

    server = await serve_unix(socket_path, dispatch)
    async with server:
        await server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--root", default=os.getenv("FEDE_ROBOTWIN_ROOT", "."))
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args(argv)
    root_path = Path(args.root).resolve()
    os.chdir(root_path)
    sys.path.insert(0, str(root_path))
    sys.path.insert(0, str(root_path / "envs" / "curobo" / "src"))
    state = WorkerState(str(root_path), args.gpu, fake=args.fake)
    asyncio.run(serve(args.socket, state))
    return 0
