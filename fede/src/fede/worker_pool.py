"""Bounded long-lived worker slots with heartbeat, recycling and fresh replay isolation."""
from __future__ import annotations

import asyncio
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from .eal.backends.robotwin import RoboTwinWorkerClient
from .workers import WorkerProcess, WorkerSpec


class WorkerPool:
    def __init__(self, backend, output):
        self.backend = dict(backend)
        self.output = Path(output)
        self.queue = asyncio.Queue()
        self.slots = []
        for group in backend.get("gpu_slots", [{"gpu": 0, "workers": 1}]):
            group = group if isinstance(group, dict) else {"gpu": group}
            for _ in range(int(group.get("workers", 1))):
                slot = {"gpu": group.get("gpu", 0), "index": len(self.slots),
                        "worker": None, "client": None, "ipc": None,
                        "episodes": 0, "rss_baseline": None, "vram_baseline": None}
                self.slots.append(slot)
                self.queue.put_nowait(slot)
        if not self.slots:
            raise ValueError("worker pool requires at least one slot")

    @staticmethod
    def _rss(slot):
        worker = slot.get("worker")
        if not worker or not worker.process:
            return None
        try:
            for line in Path(f"/proc/{worker.process.pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            pass
        return None

    @staticmethod
    def _vram(slot):
        """Per-worker GPU bytes; unavailable NVML/driver/PID data returns None."""
        worker = slot.get("worker")
        if not worker or not worker.process or worker.process.pid <= 0:
            return None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                 "--format=csv,noheader,nounits"], check=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=3)
        except (OSError, subprocess.SubprocessError):
            return None
        memory = []
        for line in result.stdout.splitlines():
            try:
                pid, mib = (part.strip() for part in line.split(","))
                if int(pid) == worker.process.pid:
                    value = int(mib)
                    if value > 0:
                        memory.append(value * 1024 * 1024)
            except ValueError:  # N/A, unsupported drivers, unrelated headers.
                continue
        return sum(memory) if memory else None

    def _stop(self, slot):
        if slot.get("client"):
            slot["client"].client.writer.close()
        if slot.get("worker"):
            slot["worker"].stop()
        if slot.get("ipc"):
            slot["ipc"].cleanup()
        slot.update(worker=None, client=None, ipc=None, episodes=0, rss_baseline=None,
                    vram_baseline=None)

    async def _start(self, slot):
        slot["ipc"] = tempfile.TemporaryDirectory(prefix="fede-pool-")
        socket = Path(slot["ipc"].name) / "worker.sock"
        spec = WorkerSpec(root=self.backend["root"], python=self.backend["python"],
                          gpu=slot["gpu"], socket=str(socket),
                          log_dir=str(self.output / f"slot-{slot['index']}"))
        slot["worker"] = WorkerProcess(spec).start()
        deadline = time.monotonic() + self.backend.get("worker_timeout_s", 180)
        while not socket.exists():
            if not slot["worker"].alive():
                raise RuntimeError("worker exited during startup; inspect slot log")
            if time.monotonic() > deadline:
                raise TimeoutError("worker socket startup timeout")
            await asyncio.sleep(.1)
        slot["client"] = await RoboTwinWorkerClient.connect(socket,
            start_timeout_s=self.backend.get("episode_start_timeout_s", 360))

    @asynccontextmanager
    async def lease(self):
        slot = await self.queue.get()
        try:
            if slot["worker"] is not None and not slot["worker"].alive():
                self._stop(slot)
            if slot["worker"] is None:
                await self._start(slot)
            else:
                try:
                    await asyncio.wait_for(slot["client"].hello(), 15)
                except (TimeoutError, OSError, EOFError, ValueError):
                    self._stop(slot)
                    await self._start(slot)
            yield slot["client"]
            slot["episodes"] += 1
            rss = self._rss(slot)
            if slot["rss_baseline"] is None:
                slot["rss_baseline"] = rss
            growth = self.backend.get("max_rss_growth_ratio", 1.5)
            recycle = slot["episodes"] >= self.backend.get("recycle_after_episodes", 50)
            recycle |= bool(rss and slot["rss_baseline"] and rss > slot["rss_baseline"] * growth)
            vram_growth = self.backend.get("max_vram_growth_ratio", 1.5)
            if vram_growth is not None and vram_growth > 0:
                # Bound external command latency without blocking other slots.
                vram = await asyncio.to_thread(self._vram, slot)
                if slot["vram_baseline"] is None:
                    slot["vram_baseline"] = vram
                recycle |= bool(vram and slot["vram_baseline"]
                                and vram > slot["vram_baseline"] * vram_growth)
            if recycle:
                self._stop(slot)
        except BaseException:
            self._stop(slot)
            raise
        finally:
            self.queue.put_nowait(slot)

    def close(self):
        for slot in self.slots:
            self._stop(slot)
