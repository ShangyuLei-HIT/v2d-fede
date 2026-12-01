"""RoboTwin backend boundary and asynchronous wire client.

The orchestrator imports this module without importing SAPIEN. Simulator
imports happen only in ``tools/fede/robotwin_worker``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..runtime import EaLRuntime


class RoboTwinWorkerClient:
    def __init__(self, client, *, start_timeout_s: float = 180.0):
        self.client = client
        self.start_timeout_s = float(start_timeout_s)

    @classmethod
    async def connect(cls, socket_path, *, start_timeout_s: float = 180.0):
        from fede_runtime.wire import WireClient

        client = await WireClient.connect(socket_path)
        await client.request("hello", timeout=start_timeout_s)
        return cls(client, start_timeout_s=start_timeout_s)

    async def hello(self):
        return await self.client.request("hello")

    async def start_episode(self, spec):
        return await self.client.request(
            "episode.start", {"episode_spec": spec}, timeout=self.start_timeout_s
        )

    async def run_attempt(self, request):
        timeout = float(request.get("budgets", {}).get("attempt_timeout_s", 600)) + 30
        return await self.client.request("attempt.run", request, timeout=timeout)

    async def recover(self, request, *, timeout=None):
        """Restore a checkpoint prefix and execute one recovery child.

        The worker keeps the restored scene live between the prefix replay and
        the child attempt.  Callers must still require an explicit checkpoint
        digest match before treating the branch as a verified recovery.
        """
        return await self.client.request("attempt.recover", request, timeout=timeout)

    async def run_expert(self, request):
        timeout = float(request.get("budgets", {}).get("attempt_timeout_s", 600)) + 30
        return await self.client.request("expert.run", request, timeout=timeout)

    async def replay(self, request):
        return await self.client.request("episode.replay", request,
                                         timeout=float(request.get("timeout_s", 600)))

    async def render(self, request):
        return await self.client.request("render.replay", request,
                                         timeout=float(request.get("timeout_s", 1800)))

    async def close_episode(self):
        return await self.client.request("episode.close")

    async def close(self):
        return await self.client.close()


class RoboTwinBackend(EaLRuntime):
    name = "robotwin2"

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        python: str | None = None,
        task_config: str = "demo_clean",
        start_timeout_s: float = 180.0,
    ):
        self.root = Path(root).expanduser()
        self.python = python or os.environ.get("FEDE_ROBOTWIN_PYTHON", "python")
        self.task_config = task_config
        self.start_timeout_s = float(start_timeout_s)
        self._worker: RoboTwinWorkerClient | None = None

    def validate_root(self) -> list[str]:
        return [
            name
            for name in ("envs", "scripts", "assets", "README.md")
            if not (self.root / name).exists()
        ]

    def dependency_probe(self) -> dict[str, Any]:
        """Probe the worker interpreter without importing simulator modules here."""

        names = ("sapien", "mplib", "curobo", "pytorch3d")
        script = (
            "import importlib.util,json; names=" + repr(names) + "; "
            "print(json.dumps({n: bool(importlib.util.find_spec(n)) for n in names}, sort_keys=True))"
        )
        try:
            proc = subprocess.run(
                [self.python, "-c", script],
                capture_output=True,
                text=True,
                check=False,
                timeout=20,
                env={**os.environ, "PYTHONNOUSERSITE": "1"},
            )
            modules = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
            modules = {str(name): bool(modules.get(name, False)) for name in names}
            error = None if proc.returncode == 0 else (proc.stderr or proc.stdout).strip()[-1000:]
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
            modules = {name: False for name in names}
            error = f"{type(exc).__name__}: {exc}"
        return {"python": self.python, "modules": modules, "missing": [name for name, ok in modules.items() if not ok], "error": error}

    def hello(self) -> dict[str, Any]:
        missing_paths = self.validate_root()
        dependencies = self.dependency_probe()
        missing = [*missing_paths, *dependencies["missing"]]
        status = "unavailable" if missing else "available"
        receipt = {
            "schema": "fede.eal.capability.receipt.v1",
            "backend": self.name,
            "status": status,
            "root": str(self.root),
            "python": self.python,
            "sys_executable": sys.executable,
            "python_version": platform.python_version(),
            "missing_dependencies": list(missing),
            "dependency_probe": dependencies,
            "protocol_version": "fede-wire-1",
            "capabilities": {
                "native_clone": "unavailable",
                "replay_prefix": "partial" if not missing else "unavailable",
                "sensors": [],
                "determinism_tier": "T2_tolerance",
            },
            "task_config": self.task_config,
        }
        receipt["config_sha256"] = "sha256:" + hashlib.sha256(
            json.dumps(
                {"root": str(self.root), "python": self.python, "task_config": self.task_config},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        return {
            "backend": self.name,
            "root": str(self.root),
            "python": self.python,
            "missing": missing,
            "task_config": self.task_config,
            "status": status,
            "capability_receipt": receipt,
        }

    async def connect(self, socket_path):
        self._worker = await RoboTwinWorkerClient.connect(
            socket_path, start_timeout_s=self.start_timeout_s
        )
        return self._worker

    def _require_worker(self) -> RoboTwinWorkerClient:
        missing = [*self.validate_root(), *self.dependency_probe()["missing"]]
        if missing:
            raise RuntimeError(f"RoboTwin root is incomplete: {', '.join(missing)}")
        if self._worker is None:
            raise RuntimeError("RoboTwin execution requires a connected RoboTwinWorkerClient")
        return self._worker

    async def start_episode(self, spec):
        return await self._require_worker().start_episode(spec)

    async def run_attempt(self, request):
        return await self._require_worker().run_attempt(request)

    async def recover(self, request, *, timeout=None):
        return await self._require_worker().recover(request, timeout=timeout)

    async def replay(self, request):
        return await self._require_worker().replay(request)

    async def close_episode(self):
        return await self._require_worker().close_episode()

    async def shutdown(self):
        if self._worker is not None:
            await self._worker.close()
            self._worker = None
