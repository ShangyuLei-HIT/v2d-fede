"""Download official SAM3 weights and serve the unchanged ASPIRE paper API.

Examples (model access must already be approved by Hugging Face):
  .venv-hf-client/bin/python tools/fede/aspire_sam3_service.py download
  python3 tools/fede/aspire_sam3_service.py setup
  python3 tools/fede/aspire_sam3_service.py serve

The download accepts only facebook/sam3 on huggingface.co. Tokens come from the
standard Hugging Face login/environment and are never printed or persisted here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER_COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
SAM3_COMMIT = "6fe87d64a5beb9084923d7a9e002741178635b09"
OFFICIAL_REPOSITORY = "facebook/sam3"
OFFICIAL_ENDPOINT = "https://huggingface.co"
DEFAULT_MODEL_ROOT = Path("/workspace/models/sam3")
DEFAULT_PYTHON = ROOT / ".venv-aspire-sam3/bin/python"
DEFAULT_STATE = ROOT / "runs/test/aspire_native_preflight/sam3-service.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def running(state: dict) -> bool:
    pid = state.get("pid")
    return bool(isinstance(pid, int) and state.get("start_ticks")
                and process_identity(pid) == state["start_ticks"])


def verify_sources(paper_root: Path) -> Path:
    sam3_root = paper_root / "aspire/sim/cap/third_party/sam3"
    for path, expected in ((paper_root, PAPER_COMMIT), (sam3_root, SAM3_COMMIT)):
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", "HEAD"], text=True).strip()
        if commit != expected or changed:
            raise ValueError(f"Expected a clean pinned source checkout at {path}")
    return sam3_root


def download_checkpoint(model_root: Path, revision: str = "main") -> dict:
    """Use the official gated endpoint; an authorization failure is terminal."""
    try:
        hub = importlib.import_module("huggingface_hub")
        download = hub.hf_hub_download  # Force the hub's lazy import while it can be classified.
        get_token = hub.get_token
    except ImportError:
        return {"status": "missing_dependency", "dependency": "huggingface_hub",
                "instruction": "Run download using .venv-hf-client/bin/python, or install huggingface_hub."}
    token = get_token()
    try:
        checkpoint = Path(download(
            repo_id=OFFICIAL_REPOSITORY, filename="sam3.pt", revision=revision,
            endpoint=OFFICIAL_ENDPOINT, cache_dir=str(model_root), token=token,
        ))
    except ImportError:
        return {"status": "missing_dependency", "dependency": "huggingface_hub network client",
                "instruction": "Use .venv-hf-client/bin/python, whose HTTP and SOCKS dependencies are isolated."}
    except Exception as exc:  # noqa: BLE001 -- summarize gated/network failures without exposing credentials
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        return {"status": "authorization_required" if status in {401, 403} else "download_failed",
                "repository": OFFICIAL_REPOSITORY, "endpoint": OFFICIAL_ENDPOINT,
                "http_status": status, "error_type": type(exc).__name__,
                "token_available": bool(token),
                "instruction": "Accept the official model access terms and use an authorized Hugging Face login or HF_TOKEN."}
    resolved_revision = checkpoint.parent.name if checkpoint.parent.parent.name == "snapshots" else None
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_relative_to(model_root.resolve()):
        raise ValueError("Hugging Face returned a checkpoint outside the selected model cache")
    digest = sha256(checkpoint)
    manifest = {"schema": "fede.aspire.sam3-checkpoint.v1", "status": "downloaded",
                "repository": OFFICIAL_REPOSITORY, "endpoint": OFFICIAL_ENDPOINT,
                "requested_revision": revision, "resolved_revision": resolved_revision,
                "filename": "sam3.pt", "path": str(checkpoint),
                "sha256": digest, "size_bytes": checkpoint.stat().st_size,
                "downloaded_unix": time.time()}
    write_json(model_root / "manifests" / f"{digest}.json", manifest)
    write_json(model_root / "checkpoint.json", manifest)
    return manifest


def verified_checkpoint(model_root: Path) -> tuple[Path, dict]:
    manifest = read_json(model_root / "checkpoint.json")
    if (manifest.get("repository") != OFFICIAL_REPOSITORY
            or manifest.get("endpoint") != OFFICIAL_ENDPOINT
            or manifest.get("status") != "downloaded"):
        raise ValueError("No official download manifest; run the download command after Hugging Face authorization")
    checkpoint = Path(manifest["path"]).resolve()
    if not checkpoint.is_relative_to(model_root.resolve()) or not checkpoint.is_file():
        raise ValueError("Checkpoint is missing or outside the authorized model directory")
    if sha256(checkpoint) != manifest.get("sha256"):
        raise ValueError("Checkpoint hash differs from its official download manifest")
    return checkpoint, manifest


def dependency_status(python: Path) -> dict:
    if not python.exists():
        return {"python_exists": False, "missing": ["isolated SAM3 environment"],
                "instruction": "Run the setup command; PyTorch and SAM3 dependencies are large."}
    code = (
        "import importlib.util,json; "
        "names=['torch','torchvision','sam3','fastapi','uvicorn','tyro','einops','decord','psutil','pycocotools']; "
        "print(json.dumps({x:importlib.util.find_spec(x) is not None for x in names}))"
    )
    proc = subprocess.run([str(python), "-c", code], capture_output=True, text=True, check=False)
    if proc.returncode:
        return {"python_exists": True, "probe_ok": False}
    modules = json.loads(proc.stdout)
    return {"python_exists": True, "probe_ok": True, "modules": modules,
            "missing": [key for key, value in modules.items() if not value]}


def setup_environment(python: Path, paper_root: Path, log_dir: Path) -> dict:
    """Install only into a dedicated serving environment; never the worker/main env."""
    env_root = python.absolute().parent.parent
    if env_root.name != ".venv-aspire-sam3":
        raise ValueError("setup only writes a dedicated .venv-aspire-sam3 environment")
    sam3_root = verify_sources(paper_root)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = f"{time.time_ns()}"
    log_path = log_dir / f"setup-{stamp}.log"
    overrides = log_dir / f"overrides-{stamp}.txt"
    overrides.write_text("numpy==1.26.4\nscipy==1.15.3\nsetuptools<81\n")
    commands = []
    if not python.exists():
        commands.append(["uv", "venv", "--python", "3.12", str(env_root)])
    # The image builder transitively imports decord through the training collator.
    # OpenCV 4.11 retains NumPy 1.26 compatibility; 4.12 requires NumPy >= 2.
    commands.extend([
        ["uv", "pip", "install", "--python", str(python), "--link-mode", "copy",
         "--index-url", "https://download.pytorch.org/whl/cu126",
         "torch==2.9.1", "torchvision==0.24.1"],
        ["uv", "pip", "install", "--python", str(python), "--link-mode", "copy",
         "--override", str(overrides), "-e", str(sam3_root), "fastapi", "uvicorn", "tyro",
         "pillow", "numpy==1.26.4", "scipy==1.15.3", "setuptools<81", "einops", "psutil", "decord==0.6.0",
         "pycocotools", "opencv-python-headless==4.11.0.86", "timm==1.0.17"],
    ])
    with log_path.open("w") as log:
        for command in commands:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
            if proc.returncode:
                return {"status": "setup_failed", "returncode": proc.returncode, "log": str(log_path)}
    return {"status": "setup_complete", "python": str(python), "log": str(log_path),
            "dependencies": dependency_status(python)}


def serve(args) -> int:
    expected_prefix = args.python.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() != expected_prefix:
        if not args.python.exists():
            raise ValueError("SAM3 environment missing; run setup before serve")
        os.execv(str(args.python), [str(args.python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sam3_root = verify_sources(args.paper_root.resolve())
    checkpoint, manifest = verified_checkpoint(args.model_root.resolve())
    state_path = args.state_file.resolve()
    if running(read_json(state_path)):
        raise ValueError("SAM3 service is already running; inspect status before starting another")
    sys.path[:0] = [str(args.paper_root.resolve()), str(sam3_root)]
    from aspire.sim.cap.serving import launch_sam3_server as upstream

    original_builder = upstream.build_sam3_image_model

    def local_checkpoint_builder(*args, **kwargs):
        kwargs.update(checkpoint_path=str(checkpoint), load_from_HF=False)
        return original_builder(*args, **kwargs)

    # Bind the original builder's explicit local-file option without editing the
    # paper service, model implementation, confidence threshold, or API handlers.
    upstream.build_sam3_image_model = local_checkpoint_builder
    state = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()), "state": "starting",
             "host": "127.0.0.1", "port": args.port, "paper_commit": PAPER_COMMIT,
             "sam3_commit": SAM3_COMMIT, "checkpoint_sha256": manifest["sha256"],
             "checkpoint": str(checkpoint), "model_repository": OFFICIAL_REPOSITORY,
             "device": args.device, "python": sys.executable, "started_unix": time.time()}
    write_json(state_path, state)
    try:
        upstream.main(device=args.device, host="127.0.0.1", port=args.port)
    finally:
        state.update(state="stopped", stopped_unix=time.time())
        write_json(state_path, state)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "setup", "status", "serve", "stop"))
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--paper-root", type=Path, default=ROOT / "renference/code/ASPIRE-paper")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--log-dir", type=Path, default=ROOT / "runs/test/aspire_sam3_setup")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8114)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if args.command == "serve":
        return serve(args)
    if args.command == "download":
        result = download_checkpoint(args.model_root.resolve(), args.revision)
    elif args.command == "setup":
        result = setup_environment(args.python, args.paper_root.resolve(), args.log_dir.resolve())
    else:
        state = read_json(args.state_file)
        if args.command == "stop" and running(state):
            os.kill(state["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 5
            while running(state) and time.monotonic() < deadline:
                time.sleep(0.1)
        result = {**state, "running": running(state), "state_file": str(args.state_file)}
        if args.command == "status":
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    accepting_connections = True
            except OSError:
                accepting_connections = False
            result.update(model_manifest=read_json(args.model_root / "checkpoint.json"),
                          dependencies=dependency_status(args.python),
                          accepting_connections=accepting_connections)
    print(json.dumps(result, ensure_ascii=False))
    return int(result.get("status") in {"authorization_required", "download_failed", "missing_dependency", "setup_failed"}
               or (args.command == "stop" and result.get("running", False)))


if __name__ == "__main__":
    raise SystemExit(main())
