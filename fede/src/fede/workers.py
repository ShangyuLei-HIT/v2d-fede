"""Worker lifecycle supervision; simulator processes stay isolated."""

from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

try:
    from typing import Self
except ImportError:  # Python 3.10 used by the RoboTwin environment.
    from typing import Self


@dataclass
class WorkerSpec:
    root: str
    python: str = "python"
    gpu: int | None = None
    socket: str = ""
    recycle_after_episodes: int = 50
    log_dir: str | None = None


class WorkerProcess:
    def __init__(self, spec: WorkerSpec):
        self.spec = spec
        self.process = None
        self.episodes = 0

    def start(self):
        Path(self.spec.socket).parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["CUDA_VISIBLE_DEVICES"] = "" if self.spec.gpu is None else str(self.spec.gpu)
        project_root = Path(__file__).resolve().parents[2]
        worker_paths = [project_root / "src", project_root / "tools" / "fede"]
        inherited = [item for item in env.get("PYTHONPATH", "").split(os.pathsep) if item]
        env["PYTHONPATH"] = os.pathsep.join(
            [*(str(item) for item in worker_paths), *inherited]
        )
        cmd = [
            self.spec.python,
            "-u",
            "-m",
            "robotwin_worker",
            "--socket",
            self.spec.socket,
            "--root",
            self.spec.root,
        ]
        if self.spec.gpu is not None:
            cmd += ["--gpu", str(self.spec.gpu)]
        log_handle = None
        if self.spec.log_dir:
            log_path = Path(self.spec.log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            log_handle = (log_path / f"worker-{self.spec.gpu if self.spec.gpu is not None else 'cpu'}.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            cmd, cwd=self.spec.root, env=env, start_new_session=True,
            stdout=log_handle or subprocess.DEVNULL,
            stderr=subprocess.STDOUT if log_handle else subprocess.DEVNULL,
        )
        if log_handle:
            log_handle.close()
        return self

    def alive(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.process is None:
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.process = None

    def should_recycle(self):
        return self.episodes >= self.spec.recycle_after_episodes

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


class WorkerManager:
    """Manage one long-lived worker per configured GPU slot.

    The manager deliberately contains no simulator imports; workers are
    external processes and can therefore be replaced by the fake worker in
    M0 tests.
    """

    def __init__(self, specs: list[WorkerSpec] | tuple[WorkerSpec, ...] = ()) -> None:
        self.specs = tuple(specs)
        self.workers: list[WorkerProcess] = []

    def start(self) -> tuple[WorkerProcess, ...]:
        if self.workers:
            return tuple(self.workers)
        self.workers = [WorkerProcess(spec).start() for spec in self.specs]
        return tuple(self.workers)

    def stop(self) -> None:
        for worker in self.workers:
            worker.stop()
        self.workers.clear()

    def healthy(self) -> bool:
        return all(worker.alive() for worker in self.workers)

    def recycle(self) -> None:
        for worker in self.workers:
            if worker.should_recycle():
                worker.stop()
                worker.episodes = 0
                worker.start()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
