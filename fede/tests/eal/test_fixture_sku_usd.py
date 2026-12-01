"""Reopen real SDK USD after closure publication; GPU is explicitly unavailable."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from fede.eal.scenes.catalog import ROOT


@pytest.mark.parametrize("seed", [23001, 23002, 23003])
def test_natural_sku_compile_closure_support_materials_and_repeatability(tmp_path, seed):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = Path(__file__).parent / "fixtures/fixture_sku_cpu_check.py"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"),
               CUDA_VISIBLE_DEVICES="", PXR_WORK_THREAD_LIMIT="4")
    result = subprocess.run([str(sdk), str(script), str(tmp_path / "first"), str(seed)],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)
    (tmp_path / "first.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-5000:]
    report = json.loads(result.stdout.splitlines()[-1])
    assert report["V0"] == "passed" and report["V1"] == "unknown"
    if report["family"] != "source":
        assert len(report["negative_cases"]) == 10
    if seed != 23001:
        return
    # A second independent process must reproduce every sealed byte, including
    # local resources, sidecars, source snapshot, clutter, and the fidelity gate.
    result = subprocess.run([str(sdk), str(script), str(tmp_path / "second"), str(seed)],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=False)
    (tmp_path / "second.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-5000:] + result.stderr[-5000:]
    first = json.loads((tmp_path / "first/scene_manifest.json").read_text())
    second = json.loads((tmp_path / "second/scene_manifest.json").read_text())
    assert first == second
