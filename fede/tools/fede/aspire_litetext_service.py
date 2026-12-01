"""Serve the author-published SAM3-LiteText-L-16 through ASPIRE's paper API.

This is a disclosed perception substitution, not the original paper SAM3 model.
Weights are fetched anonymously from the author's pinned public repository.
The upstream SAM license remains applicable to vendored components.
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
SOURCE_COMMIT = "bd0936c788fed8d51fa799437f05abd97b401b06"
PAPER_COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
MODEL_REPOSITORY = "Simon7108528/EfficientSAM3"
MODEL_REVISION = "85b05896928f974e308f889d7ccb2eefc069de98"
MODEL_FILENAME = "sam3_litetext/sam3_litetext_mobileclip2_l_ctx16.pt"
DEFAULT_MODEL_ROOT = Path("/workspace/models/sam3_litetext")
DEFAULT_PYTHON = ROOT / ".venv-aspire-litetext/bin/python"
DEFAULT_SOURCE_ROOT = ROOT / "renference/code/EfficientSAM3"
DEFAULT_STATE = ROOT / "runs/test/aspire_litetext_setup/service.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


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


def model_identity(checkpoint_sha256: str, fully_loaded: bool) -> dict:
    return {"backend": "sam3-litetext", "variant": "LiteText-L-16",
            "model_repository": MODEL_REPOSITORY, "model_revision": MODEL_REVISION,
            "model_filename": MODEL_FILENAME, "source_commit": SOURCE_COMMIT,
            "checkpoint_sha256": checkpoint_sha256, "fully_loaded": fully_loaded}


def verify_sources(source_root: Path, paper_root: Path) -> dict:
    records = {}
    for name, path, expected in (("litetext", source_root, SOURCE_COMMIT),
                                 ("paper", paper_root, PAPER_COMMIT)):
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output(["git", "-C", str(path), "diff", "--name-only", "HEAD"], text=True).strip()
        if commit != expected or changed:
            raise ValueError(f"Expected clean pinned {name} source at {path}")
        records[name] = {"path": str(path), "commit": commit, "tracked_diff": changed}
    return records


def download_checkpoint(model_root: Path) -> dict:
    """Download only the author's pinned public model; no token or gated base."""
    hub = importlib.import_module("huggingface_hub")
    checkpoint = Path(hub.hf_hub_download(
        repo_id=MODEL_REPOSITORY, filename=MODEL_FILENAME, revision=MODEL_REVISION,
        endpoint="https://huggingface.co", cache_dir=str(model_root), token=False,
    )).resolve()
    if not checkpoint.is_relative_to(model_root.resolve()):
        raise ValueError("Downloaded model is outside its selected cache")
    digest = sha256(checkpoint)
    manifest = {"schema": "fede.aspire.litetext-checkpoint.v1", "status": "downloaded",
                **model_identity(digest, False), "path": str(checkpoint),
                "size_bytes": checkpoint.stat().st_size, "downloaded_unix": time.time(),
                "authentication": "anonymous; token=False",
                "license": "Author project declares Apache-2.0; vendored SAM components retain the SAM License"}
    write_json(model_root / "manifests" / f"{digest}.json", manifest)
    write_json(model_root / "checkpoint.json", manifest)
    return manifest


def verified_checkpoint(model_root: Path) -> tuple[Path, dict]:
    manifest = read_json(model_root / "checkpoint.json")
    expected = model_identity(manifest.get("checkpoint_sha256", ""), False)
    if manifest.get("status") != "downloaded" or any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError("No matching author-pinned checkpoint manifest; run download")
    path = Path(manifest["path"]).resolve()
    if not path.is_relative_to(model_root.resolve()) or not path.is_file():
        raise ValueError("Checkpoint is missing or outside its selected cache")
    if sha256(path) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash differs from the recorded download")
    return path, manifest


def checked_checkpoint_load(model, checkpoint_path, original_loader, report: dict) -> None:
    """Keep the author's key mapping but reject every missing model state entry."""
    original_load = model.load_state_dict
    previous_instance_method = model.__dict__.get("load_state_dict")

    def checked(state_dict, *args, **kwargs):
        expected, supplied = set(model.state_dict()), set(state_dict)
        missing, unexpected = sorted(expected - supplied), sorted(supplied - expected)
        report.update(required_keys=len(expected), supplied_keys=len(supplied),
                      missing_keys=missing, unexpected_keys=unexpected, fully_loaded=False)
        if missing or unexpected:
            raise ValueError(f"Incomplete LiteText checkpoint: {len(missing)} missing and {len(unexpected)} unexpected keys")
        result = original_load(state_dict, *args, **kwargs)
        if result.missing_keys or result.unexpected_keys:
            raise ValueError("LiteText load_state_dict reported incompatible keys")
        report["fully_loaded"] = True
        return result

    model.load_state_dict = checked
    try:
        original_loader(model, checkpoint_path)
        if not report.get("fully_loaded"):
            raise ValueError("Author checkpoint loader never supplied a full model state")
    finally:
        if previous_instance_method is None:
            del model.__dict__["load_state_dict"]
        else:
            model.load_state_dict = previous_instance_method


def serve(args) -> int:
    expected_prefix = args.python.absolute().parent.parent.resolve()
    if Path(sys.prefix).resolve() != expected_prefix:
        if not args.python.exists():
            raise ValueError("Dedicated LiteText environment is missing")
        os.execv(str(args.python), [str(args.python), str(Path(__file__).resolve()), *sys.argv[1:]])
    source_root, paper_root = args.source_root.resolve(), args.paper_root.resolve()
    sources = verify_sources(source_root, paper_root)
    checkpoint, manifest = verified_checkpoint(args.model_root.resolve())
    state_path = args.state_file.resolve()
    if running(read_json(state_path)):
        raise ValueError("LiteText service is already running")
    # Inference is self-contained in the pinned author checkpoint. An accidental
    # fallback cannot consult a gated base model or saved Hugging Face login.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    sys.path[:0] = [str(source_root / "sam3"), str(source_root), str(paper_root)]
    import sam3
    from sam3 import model_builder

    if not Path(sam3.__file__).resolve().is_relative_to(source_root):
        raise ValueError("Loaded sam3 package does not come from the pinned LiteText checkout")
    from aspire.sim.cap.serving import launch_sam3_server as upstream

    identity = model_identity(manifest["checkpoint_sha256"], False)
    loading_report = {}
    original_loader = model_builder._load_checkpoint
    original_builder = model_builder.build_sam3_image_model

    def checked_loader(model, checkpoint_path):
        # The pinned author's newer "fixed" L-16 checkpoint stores 16-position
        # embeddings. Its builder still initializes 77 positions then truncates
        # after loading. Resize the initialized architecture first so every
        # trained checkpoint tensor loads unchanged, with no missing weights.
        model.backbone.language_backbone.set_context_length(16)
        return checked_checkpoint_load(model, checkpoint_path, original_loader, loading_report)

    def litetext_builder(*args, **kwargs):
        kwargs.update(checkpoint_path=str(checkpoint), load_from_HF=False,
                      text_encoder_type="MobileCLIP2-L", text_encoder_context_length=16,
                      enable_inst_interactivity=True, device=args_device)
        model_builder._load_checkpoint = checked_loader
        try:
            model = original_builder(*args, **kwargs)
        finally:
            model_builder._load_checkpoint = original_loader
        if getattr(model, "inst_interactive_predictor", None) is None:
            raise ValueError("Required point-prompt predictor is absent")
        identity["fully_loaded"] = loading_report["fully_loaded"]
        state.update(state="model_loaded")
        write_json(state_path, state)
        return model

    args_device = args.device
    upstream.build_sam3_image_model = litetext_builder

    @upstream.app.get("/metadata")
    def metadata():
        return identity.copy()

    state = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()),
             "state": "starting", "host": "127.0.0.1", "port": args.port,
             "identity": identity, "sources": sources, "loading_report": loading_report,
             "checkpoint_compatibility": "Author ctx16 embeddings: resize initialized text context before strict full loading",
             "hub_offline_during_serving": True,
             "checkpoint": str(checkpoint), "device": args.device, "python": sys.executable,
             "service_sha256": sha256(Path(__file__)), "started_unix": time.time()}
    write_json(state_path, state)
    try:
        upstream.main(device=args.device, host="127.0.0.1", port=args.port)
    finally:
        state.update(state="stopped", stopped_unix=time.time())
        write_json(state_path, state)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "serve", "status", "stop"))
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--paper-root", type=Path, default=ROOT / "renference/code/ASPIRE-paper")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--port", type=int, default=8114)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if args.command == "serve":
        return serve(args)
    if args.command == "download":
        result = download_checkpoint(args.model_root.resolve())
    else:
        state = read_json(args.state_file)
        if args.command == "stop" and running(state):
            os.kill(state["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 5
            while running(state) and time.monotonic() < deadline:
                time.sleep(0.1)
        result = {**state, "running": running(state)}
        if args.command == "status":
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.5):
                    accepting_connections = True
            except OSError:
                accepting_connections = False
            result.update(accepting_connections=accepting_connections,
                          model_manifest=read_json(args.model_root / "checkpoint.json"))
    print(json.dumps(result, ensure_ascii=False))
    return int(args.command == "stop" and result.get("running", False))


if __name__ == "__main__":
    raise SystemExit(main())
