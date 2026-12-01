#!/usr/bin/env python3
"""Durably supervise GPT then DeepSeek research campaigns without replaying work."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import json
import os
import shlex
import signal
import stat
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.rsi.round_archive import write_once

MODELS = ("gpt-6.1-sol", "deepseek-v4.1-flash")
PUBLIC_ROOT = Path("/workspace")
DEEPSEEK_ENV_FILE = PUBLIC_ROOT / "fede/.secrets/fede.env"


def read(path):
    return json.loads(Path(path).read_text())


def file_hash(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _public(path):
    path = Path(path).resolve()
    if not path.is_relative_to(PUBLIC_ROOT):
        raise ValueError("campaign output must resolve to Public storage")
    return path


def _atomic_json(path, value):
    path = Path(path)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name, suffix=".part", dir=path.parent)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _event(output, event, **fields):
    row = {"event": event, "at_unix": time.time(), "pid": os.getpid(), **fields}
    with (output / "lifecycle.jsonl").open("a") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _manifest(path, output):
    path = Path(path).resolve()
    source = read(path)
    rows = source.get("models")
    if (not isinstance(rows, list) or len(rows) != 2
            or any(not isinstance(row, dict) for row in rows)
            or {row.get("model") for row in rows} != set(MODELS)):
        raise ValueError("manifest must register exactly GPT and DeepSeek")
    models = []
    for name in MODELS:
        row = next(row for row in rows if row["model"] == name)
        if not isinstance(row.get("config"), str) or not isinstance(row.get("campaign_output"), str):
            raise ValueError("model config and campaign_output must be file/directory paths")
        config = Path(row["config"])
        destination = Path(row["campaign_output"])
        config = (config if config.is_absolute() else path.parent / config).resolve()
        destination = _public(destination if destination.is_absolute() else path.parent / destination)
        if destination == output or output.is_relative_to(destination):
            raise ValueError("supervisor output cannot be inside a model campaign")
        models.append({"model": name, "config": str(config), "config_sha256": file_hash(config),
                       "campaign_output": str(destination)})
    first, second = (Path(row["campaign_output"]) for row in models)
    if first.is_relative_to(second) or second.is_relative_to(first):
        raise ValueError("model campaign outputs must be separate directories")
    return {"schema": "fede.eal.two_model_supervisor_manifest.v1", "manifest": str(path),
            "manifest_sha256": file_hash(path), "models": models,
            "supervisor_source_sha256": file_hash(__file__), "automatic_replay": False}


def _install_pyarrow_overlay(output):
    site = (ROOT / ".venv-production-export/lib" /
            f"python{sys.version_info.major}.{sys.version_info.minor}/site-packages").resolve()
    package = site / "pyarrow"
    if not (package / "__init__.py").is_file():
        raise FileNotFoundError("existing production PyArrow package is unavailable")
    overlay = output / ".runtime/pyarrow_only"
    overlay.mkdir(parents=True, exist_ok=True)
    link = overlay / "pyarrow"
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != package:
            raise ValueError("PyArrow overlay differs from the selected production package")
    else:
        link.symlink_to(package, target_is_directory=True)
    # Never give the SDK production NumPy or other site-packages through env.
    sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != site]
    sys.path.insert(0, str(overlay))
    if "PYTHONPATH" in os.environ:
        entries = [entry for entry in os.environ["PYTHONPATH"].split(os.pathsep)
                   if Path(entry or ".").resolve() != site]
        if entries:
            os.environ["PYTHONPATH"] = os.pathsep.join(entries)
        else:
            os.environ.pop("PYTHONPATH")
    pyarrow = importlib.import_module("pyarrow")
    importlib.import_module("pyarrow.parquet")
    if not Path(pyarrow.__file__).resolve().is_relative_to(package):
        raise ValueError("host imported a different PyArrow package")
    return {"overlay": str(overlay), "package": str(package), "version": pyarrow.__version__,
            "added_to_PYTHONPATH": False}


def _deepseek_credentials():
    fd = os.open(DEEPSEEK_ENV_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    with os.fdopen(fd) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("DeepSeek credential file must be private and owned by this user")
        values = {}
        for line in stream:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, value = line.partition("=")
            if separator != "=" or key.strip() != "DEEPSEEK_API_KEY" or values:
                raise ValueError("credential file must define only DEEPSEEK_API_KEY once")
            try:
                parsed = shlex.split(value, comments=True)
            except ValueError:
                raise ValueError("credential file contains an invalid quoted value") from None
            if len(parsed) != 1 or not parsed[0] or "\x00" in parsed[0]:
                raise ValueError("credential file contains an invalid value")
            values["DEEPSEEK_API_KEY"] = parsed[0]
    if not values:
        raise ValueError("credential file does not define DEEPSEEK_API_KEY")
    return values


@contextlib.contextmanager
def _phase_environment(model):
    keys = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "FEDE_API_KEY")
    saved = {key: os.environ[key] for key in keys if key in os.environ}
    for key in keys:
        os.environ.pop(key, None)
    try:
        if model == MODELS[1]:
            os.environ.update(_deepseek_credentials())
        yield
    finally:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(saved)


def _normally_complete(summary):
    if (summary.get("status") != "complete" or summary.get("all_trials_accounted") is not True
            or summary.get("all_trials_dispatched_once") is not True
            or any(summary.get(key) != 144 for key in ("planned_episodes", "committed_episodes", "registered_primary_intents"))
            or summary.get("stopped") or summary.get("interrupted_episode_ids")
            or set(summary.get("rounds", {})) != {"aspire", "cap"}):
        return False
    for row in summary["rounds"].values():
        seal = row.get("seal") or {}
        if (row.get("planned_cases") != 72 or row.get("recorded_slots") != 72
                or seal.get("status") != "complete" or seal.get("N_planned") != 72
                or type(seal.get("N_closed")) is not int or not 0 <= seal["N_closed"] <= 72):
            return False
    return True


def run_supervisor(manifest_path, output, *, runner=None, summarizer=None, prepare_runtime=None):
    """Only brand-new phases dispatch. Interrupted phases are inspected read-only."""
    output = _public(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".supervisor.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (output / "supervisor.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            state = {"schema": "fede.eal.two_model_supervisor_status.v1", "status": "running",
                     "pid": os.getpid(), "parent_pid": os.getppid(), "python": sys.executable,
                     "started_unix": time.time(), "models": [], "automatic_replay": False}
            current = None
            try:
                frozen = _manifest(manifest_path, output)
                write_once(output / "supervisor_manifest.json", frozen)
                if (output / "supervisor_seal.json").is_file():
                    sealed = read(output / "supervisor_seal.json")
                    if (sealed.get("lifecycle_sha256") != file_hash(output / "lifecycle.jsonl")
                            or sealed.get("status_sha256") != file_hash(output / "status.json")):
                        raise ValueError("sealed supervisor evidence changed")
                    return sealed
                if runner is None or summarizer is None:
                    from fede.eal.research_campaign import run_research_campaign, summarize_research_campaign
                    runner = runner or run_research_campaign
                    summarizer = summarizer or summarize_research_campaign
                state["runtime"] = (prepare_runtime or _install_pyarrow_overlay)(output)
                state["models"] = [{**row, "status": "not_started"} for row in frozen["models"]]
                _event(output, "supervisor_started", models=list(MODELS), automatic_replay=False)
                _atomic_json(output / "status.json", state)
                for index, current in enumerate(state["models"]):
                    model = current["model"]
                    directory = output / "phases" / f"{index:02d}_{model}"
                    directory.mkdir(parents=True, exist_ok=True)
                    destination = Path(current["campaign_output"])
                    intent = directory / "intent.json"
                    existing = intent.is_file() or destination.exists() and any(destination.iterdir())
                    if file_hash(current["config"]) != current["config_sha256"]:
                        raise ValueError("registered campaign config bytes changed")
                    if existing:
                        # Never enter run_research_campaign for an uncertain prior phase.
                        summary = summarizer(destination)
                        current["reconciled_read_only"] = True
                    else:
                        write_once(intent, {"model": model, "config_sha256": current["config_sha256"],
                            "campaign_output": str(destination), "automatic_replay": False})
                        current["status"] = "running"
                        _event(output, "phase_started", model=model, campaign_output=str(destination))
                        _atomic_json(output / "status.json", state)
                        with _phase_environment(model):
                            runner(read(current["config"]), destination)
                        summary = summarizer(destination)
                    write_once(directory / "summary.json", summary)
                    current["round_accounting"] = {agent: {
                        "N_planned": row.get("planned_cases"), "accounted_slots": row.get("recorded_slots"),
                        "N_closed": (row.get("seal") or {}).get("N_closed"),
                        "infrastructure_errors": (row.get("metrics") or {}).get("counts", {}).get("infrastructure_error", 0),
                        "unknown": (row.get("metrics") or {}).get("counts", {}).get("unknown", 0)}
                        for agent, row in summary.get("rounds", {}).items()}
                    if not _normally_complete(summary):
                        current["status"] = "stopped"
                        state.update(status="stopped", reason="prior model is not normally sealed with all 144 trials accounted")
                        _event(output, "phase_stopped", model=model, automatic_replay=False)
                        break
                    current["status"] = "complete"
                    current["summary_sha256"] = file_hash(directory / "summary.json")
                    write_once(directory / "completion.json", {"model": model, "status": "complete",
                        "summary_sha256": current["summary_sha256"], "all_144_accounted": True,
                        "both_rounds_normally_sealed": True,
                        "round_accounting": current["round_accounting"],
                        "physical_matrix_complete": summary.get("physical_matrix_complete")})
                    _event(output, "phase_complete", model=model, all_144_accounted=True)
                    _atomic_json(output / "status.json", state)
                else:
                    state["status"] = "complete"
            except BaseException as exc:
                if isinstance(exc, OSError) and exc.errno == 122:
                    raise  # Stop Public quota writes; never attempt another output filesystem.
                if (output / "supervisor_seal.json").is_file():
                    raise  # A rejected restart must not rewrite already sealed evidence.
                if current is not None:
                    current["status"] = "unknown"
                state.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                    error_type=type(exc).__name__, requires_reconciliation=True,
                    reason="supervisor stopped after an exception; no phase is automatically replayed")
                # Exception text/traceback could contain provider credentials.
                _event(output, "supervisor_exception", error_type=type(exc).__name__, automatic_replay=False)
            state["finished_unix"] = time.time()
            _atomic_json(output / "status.json", state)
            _event(output, "supervisor_sealed", status=state["status"], automatic_replay=False)
            seal = {**state, "lifecycle_sha256": file_hash(output / "lifecycle.jsonl"),
                    "status_sha256": file_hash(output / "status.json")}
            write_once(output / "supervisor_seal.json", seal)
            return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("supervisor termination requested")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = run_supervisor(args.manifest, args.output)
    except BaseException as exc:
        if not isinstance(exc, OSError) or exc.errno != 122:
            print(json.dumps({"status": "launcher_failed", "error_type": type(exc).__name__, "automatic_replay": False}), flush=True)
        return 2
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve()), "automatic_replay": False}), flush=True)
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
