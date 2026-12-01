from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from fede.worker_pool import WorkerPool


class Worker:
    instances: ClassVar[list] = []

    def __init__(self, spec):
        self.spec = spec
        self.process = SimpleNamespace(pid=-1)
        self.running = False
        self.stops = 0
        self.instances.append(self)

    def start(self):
        self.running = True
        Path(self.spec.socket).touch()
        return self

    def alive(self):
        return self.running

    def stop(self):
        self.stops += 1
        self.running = False


class Client:
    instances: ClassVar[list] = []

    def __init__(self):
        self.hellos = 0
        self.disconnected = False
        self.writer_closed = False
        self.client = SimpleNamespace(writer=SimpleNamespace(close=self._close))
        self.instances.append(self)

    def _close(self):
        self.writer_closed = True

    async def hello(self):
        self.hellos += 1
        if self.disconnected:
            raise EOFError("worker disconnected")
        return {"worker": "robotwin"}

    @classmethod
    async def connect(cls, *args, **kwargs):
        return cls()


@pytest.fixture
def pool(tmp_path, monkeypatch):
    Worker.instances, Client.instances = [], []
    monkeypatch.setattr("fede.worker_pool.WorkerProcess", Worker)
    monkeypatch.setattr("fede.worker_pool.RoboTwinWorkerClient", Client)
    result = WorkerPool({"root": "/unused", "python": "/unused",
                         "gpu_slots": [{"gpu": 2, "workers": 1}],
                         "recycle_after_episodes": 50}, tmp_path)
    monkeypatch.setattr(result, "_rss", lambda slot: None)
    yield result
    result.close()


def test_successful_leases_reuse_worker_and_heartbeat(pool):
    async def scenario():
        async with pool.lease() as first:
            assert len(Worker.instances) == 1
        async with pool.lease() as second:
            assert first is second
            assert second.hellos == 1
    asyncio.run(scenario())
    assert pool.slots[0]["episodes"] == 2
    assert Worker.instances[0].spec.gpu == 2
    assert pool.queue.qsize() == 1
    pool.close()
    assert Worker.instances[0].stops == 1 and Client.instances[0].writer_closed


@pytest.mark.parametrize("failure", ["dead_process", "disconnected_client"])
def test_failed_worker_is_replaced_before_the_next_lease(pool, failure):
    async def scenario():
        async with pool.lease() as first:
            pass
        if failure == "dead_process":
            Worker.instances[0].running = False
        else:
            first.disconnected = True
        async with pool.lease() as second:
            assert first is not second
    asyncio.run(scenario())
    assert len(Worker.instances) == 2
    assert Worker.instances[0].stops == 1
    assert Client.instances[0].writer_closed
    assert pool.queue.qsize() == 1


def test_episode_limit_recycles_after_successful_completed_leases(pool):
    pool.backend["recycle_after_episodes"] = 2

    async def scenario():
        async with pool.lease() as first:
            pass
        async with pool.lease() as second:
            assert first is second
        assert Worker.instances[0].stops == 1
        async with pool.lease() as third:
            assert third is not first
    asyncio.run(scenario())
    assert len(Worker.instances) == 2
    assert pool.slots[0]["episodes"] == 1


def test_failed_episode_releases_slot_and_discards_partial_worker(pool):
    async def scenario():
        with pytest.raises(ConnectionError, match="episode transport failed"):
            async with pool.lease():
                raise ConnectionError("episode transport failed")
        assert pool.queue.qsize() == 1
        assert Worker.instances[0].stops == 1
        async with pool.lease() as replacement:
            assert replacement is not Client.instances[0]
    asyncio.run(scenario())
    assert len(Worker.instances) == 2


def test_rss_growth_recycles_without_waiting_for_episode_limit(pool, monkeypatch):
    measurements = iter([100, 200])
    monkeypatch.setattr(pool, "_rss", lambda slot: next(measurements))

    async def scenario():
        async with pool.lease():
            pass
        async with pool.lease():
            pass
    asyncio.run(scenario())
    assert Worker.instances[0].stops == 1
    assert pool.slots[0]["worker"] is None


def test_vram_probe_selects_worker_pid_and_bounds_subprocess_latency(monkeypatch):
    calls = []

    def query(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout="201, 80\n42, 100\n42, 50\n42, [N/A]\ninvalid\n")

    monkeypatch.setattr("fede.worker_pool.subprocess.run", query)
    value = WorkerPool._vram({"worker": SimpleNamespace(process=SimpleNamespace(pid=42))})
    assert value == 150 * 1024 * 1024
    assert calls[0][0] == ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                           "--format=csv,noheader,nounits"]
    assert calls[0][1]["timeout"] <= 3


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 3)])
def test_vram_unavailable_falls_back_without_failing_worker(failure, monkeypatch):
    def query(*args, **kwargs):
        raise failure
    monkeypatch.setattr("fede.worker_pool.subprocess.run", query)
    assert WorkerPool._vram({"worker": SimpleNamespace(process=SimpleNamespace(pid=42))}) is None


def test_gpu_growth_recycles_and_resets_baseline(pool, monkeypatch):
    measurements = iter([100, 151, 80])
    monkeypatch.setattr(pool, "_vram", lambda slot: next(measurements))

    async def scenario():
        async with pool.lease():
            pass
        assert pool.slots[0]["vram_baseline"] == 100
        async with pool.lease():
            pass
        assert Worker.instances[0].stops == 1
        assert pool.slots[0]["vram_baseline"] is None
        async with pool.lease():
            pass
        assert pool.slots[0]["vram_baseline"] == 80

    asyncio.run(scenario())
    assert len(Worker.instances) == 2


def test_gpu_monitor_can_be_disabled_and_rss_still_recycles(pool, monkeypatch):
    pool.backend["max_vram_growth_ratio"] = None
    measurements = iter([100, 200])
    monkeypatch.setattr(pool, "_rss", lambda slot: next(measurements))

    def no_probe(slot):
        raise AssertionError("disabled VRAM probe called")

    monkeypatch.setattr(pool, "_vram", no_probe)

    async def scenario():
        for _ in range(2):
            async with pool.lease():
                pass

    asyncio.run(scenario())
    assert Worker.instances[0].stops == 1
