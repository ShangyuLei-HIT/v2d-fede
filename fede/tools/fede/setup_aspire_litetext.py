"""Prepare the isolated author-published SAM3-LiteText runtime without weights.

Run with Python 3: ``python3 tools/fede/setup_aspire_litetext.py``.
Only .venv-aspire-litetext is installed into. The upstream checkouts remain clean,
and the final probe imports the model builder and paper service without building
a model, downloading weights, or starting a server.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "renference/code/EfficientSAM3"
SOURCE_URL = "https://github.com/SimonZeng7108/efficientsam3.git"
SOURCE_COMMIT = "bd0936c788fed8d51fa799437f05abd97b401b06"
PAPER = ROOT / "renference/code/ASPIRE-paper"
PAPER_COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
PYTHON = ROOT / ".venv-aspire-litetext/bin/python"
DEFAULT_OUTPUT = ROOT / "runs/test/aspire_litetext_setup"


def provenance(path: Path, expected: str) -> dict:
    commit = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    changed = subprocess.check_output(
        ["git", "-C", str(path), "diff", "--name-only", "HEAD"], text=True
    ).splitlines()
    if commit != expected or changed:
        raise ValueError(f"Expected clean pinned source at {path}")
    return {"path": str(path), "commit": commit, "tracked_diff": changed}


def import_probe() -> dict:
    if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
        raise ValueError("Import probe must run in .venv-aspire-litetext")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path[:0] = [str(SOURCE / "sam3"), str(SOURCE), str(PAPER)]
    report = {
        "python": sys.executable,
        "prefix": sys.prefix,
        "python_version": sys.version,
        "sources": {
            "efficientsam3": provenance(SOURCE, SOURCE_COMMIT),
            "paper": provenance(PAPER, PAPER_COMMIT),
        },
        "packages": {
            dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
        },
        "weights_loaded": False,
        "weights_downloaded": False,
        "service_started": False,
        "imports": [],
    }
    def import_builder():
        from sam3.model_builder import build_sam3_image_model
        return build_sam3_image_model

    def import_service():
        from aspire.sim.cap.serving import launch_sam3_server
        return launch_sam3_server

    for statement, check in (
        ("from sam3.model_builder import build_sam3_image_model", import_builder),
        ("from aspire.sim.cap.serving import launch_sam3_server", import_service),
    ):
        started = time.monotonic()
        result = {"statement": statement}
        try:
            check()
            result["status"] = "passed"
        except Exception as exc:  # noqa: BLE001 -- preserve complete import diagnostics
            result.update(status="failed", error_type=type(exc).__name__,
                          error=str(exc), traceback=traceback.format_exc())
        result["seconds"] = time.monotonic() - started
        report["imports"].append(result)
    import torch
    import torchvision

    report["torch"] = {
        "version": torch.__version__, "torchvision_version": torchvision.__version__,
        "cuda_version": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }
    sam3 = sys.modules.get("sam3")
    report["sam3_module_file"] = getattr(sam3, "__file__", None)
    report["status"] = (
        "passed" if all(item["status"] == "passed" for item in report["imports"]) else "failed"
    )
    return report


def setup(output: Path) -> dict:
    output = output.resolve()
    if not output.is_relative_to((ROOT / "runs/test").resolve()):
        raise ValueError("Setup diagnostics must be written under runs/test")
    output.mkdir(parents=True, exist_ok=True)
    stamp = str(time.time_ns())
    log_path = output / f"setup-{stamp}.log"
    override = output / f"overrides-{stamp}.txt"
    override.write_text("numpy==1.26.4\nscipy==1.15.3\nsetuptools<81\n")

    def run(command, log):
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    with log_path.open("w") as log:
        if not SOURCE.exists():
            run(["git", "clone", "--filter=blob:none", "--no-checkout",
                 SOURCE_URL, str(SOURCE)], log)
            run(["git", "-C", str(SOURCE), "checkout", "--detach", SOURCE_COMMIT], log)
        provenance(SOURCE, SOURCE_COMMIT)
        provenance(PAPER, PAPER_COMMIT)
        if not PYTHON.exists():
            run(["uv", "venv", "--python", "3.12", str(PYTHON.parent.parent)], log)
        prefix = subprocess.check_output(
            [str(PYTHON), "-c", "import sys; print(sys.prefix)"], text=True
        ).strip()
        if Path(prefix).resolve() != PYTHON.parent.parent.resolve():
            raise ValueError("Refusing installation into an unexpected Python environment")
        # This shared filesystem rejects hardlinks under its storage quota.
        # Keep the uv cache: symlink installs depend on its package archives.
        install = ["uv", "pip", "install", "--python", str(PYTHON), "--link-mode", "symlink"]
        run([*install, "--index-url", "https://download.pytorch.org/whl/cu126",
             "torch==2.9.1", "torchvision==0.24.1"], log)
        # LiteText retains the original ViT and uses the vendored MobileCLIP text
        # encoder. Stage-1 training extras (including mmcv) are unnecessary.
        run([*install, "--override", str(override), "-e", str(SOURCE / "sam3"),
             "fastapi", "uvicorn", "tyro", "pillow", "numpy==1.26.4", "scipy==1.15.3",
             "setuptools<81", "einops", "psutil", "decord==0.6.0", "pycocotools",
             "opencv-python-headless==4.11.0.86", "timm==1.0.17"], log)

    probe = subprocess.run(
        [str(PYTHON), str(Path(__file__).resolve()), "--probe"],
        capture_output=True, text=True, check=False,
    )
    (output / f"import-{stamp}.stderr.log").write_text(probe.stderr)
    (output / f"import-{stamp}.stdout.log").write_text(probe.stdout)
    report = json.loads(probe.stdout) if probe.stdout.strip() else {
        "status": "failed", "probe_returncode": probe.returncode
    }
    pip_check = subprocess.run(
        ["uv", "pip", "check", "--python", str(PYTHON)],
        capture_output=True, text=True, check=False,
    )
    (output / f"pip-check-{stamp}.log").write_text(pip_check.stdout + pip_check.stderr)
    freeze = subprocess.run(
        ["uv", "pip", "freeze", "--python", str(PYTHON)],
        capture_output=True, text=True, check=True,
    )
    (output / f"packages-{stamp}.txt").write_text(freeze.stdout)
    report.update(
        schema="fede.aspire.litetext-environment.v1", setup_log=str(log_path),
        installation_mode="uv symlink; preserve the uv package cache",
        pip_check={"exit_code": pip_check.returncode,
                   "output": pip_check.stdout + pip_check.stderr},
    )
    report_path = output / f"environment-{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return {"status": report["status"], "report": str(report_path),
            "pip_check_exit_code": pip_check.returncode, "setup_log": str(log_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    result = import_probe() if args.probe else setup(args.output)
    print(json.dumps(result, ensure_ascii=False))
    return int(result["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
