#!/usr/bin/env python3
"""One pinned ASPIRE handover validation using SAM3.1 and the local model relay.

The official trial runner and its 1000-second timeout/retry policy are unchanged.
The only in-process binding is the segmentation service endpoint. Source files
in the pinned worktree are never edited by this launcher.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "renference/code/ASPIRE-paper"
COMMIT = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
SOURCE_CONFIG = PAPER / "aspire/sim/env_configs/robosuite/two_arm_handover_multimodel_aspire_traced.yaml"
SAM_SHA = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def get_json(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=15) as response:
        return json.load(response)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relay", default="http://127.0.0.1:18080")
    parser.add_argument("--sam31", default="http://127.0.0.1:8117")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(["git", "-C", str(PAPER), "rev-parse", "HEAD"], text=True).strip()
    if commit != COMMIT:
        raise ValueError("ASPIRE paper checkout identity differs")
    relay, sam = get_json(args.relay + "/health"), get_json(args.sam31 + "/metadata")
    if relay.get("model") != "gpt-6.1-sol" or relay.get("reasoning_effort") != "medium":
        raise ValueError("model relay identity differs")
    if not sam.get("fully_loaded") or sam.get("checkpoint_sha256") != SAM_SHA:
        raise ValueError("SAM3.1 identity or loading differs")
    if sam.get("final_model_state", {}).get("missing_keys") or sam.get("final_model_state", {}).get("unexpected_keys"):
        raise ValueError("incomplete SAM3.1 model state")
    original = SOURCE_CONFIG.read_text()
    lines = []
    for line in original.splitlines():
        if line.startswith("output_dir:"):
            line = "output_dir: " + str(output / "trials_seed101")
        elif line.startswith("trials:"):
            line = "trials: 101"
        elif line.startswith("resume_idx:"):
            line = "resume_idx: 101"
        elif line.startswith("num_workers:"):
            line = "num_workers: 1"
        lines.append(line)
    config = output / "official_seed101.yaml"
    config.write_text("\n".join(lines) + "\n")
    bootstrap = output / "bootstrap.py"
    bootstrap.write_text(
        "import runpy, json\n"
        "from aspire.sim.cap.integrations.vision import sam3\n"
        f"sam3.SERVICE_URL = {args.sam31!r}\n"
        "from aspire.sim.cap.envs.runner import TRIAL_TIMEOUT_SECONDS, MAX_TRIAL_RETRIES\n"
        "assert TRIAL_TIMEOUT_SECONDS == 1000\n"
        "print(json.dumps({'runner_timeout_s': TRIAL_TIMEOUT_SECONDS, 'original_max_trial_retries': MAX_TRIAL_RETRIES, 'sam31_endpoint': sam3.SERVICE_URL}), flush=True)\n"
        "runpy.run_module('aspire.sim.cap.envs.launch', run_name='__main__')\n"
    )
    registration = {"schema": "fede.aspire.official.validation.v1", "task": "two_arm_handover",
        "seed": 101, "paper_commit": commit, "runner_timeout_s": 1000,
        "harness_mutations": [], "service_binding": {"sam3.SERVICE_URL": args.sam31},
        "source_config": str(SOURCE_CONFIG),
        "source_config_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "config_overrides": ["output_dir", "trials", "resume_idx", "num_workers"],
        "relay": relay, "sam31": sam,
        "model_identity_difference": "official model aliases all route to the authorized gpt-6.1-sol account",
        "external_payload_authorization": "user explicitly approved this seed-101 validation in this chat",
        "started_unix": time.time()}
    write(output / "execution_registration.json", registration)
    if args.preflight_only:
        return 0
    command = [str(ROOT / ".venv-aspire-paper/bin/python"), "-u", str(bootstrap),
        "--config-path", str(config), "--server-url", args.relay + "/chat/completions",
        "--visual-differencing-model-server-url", args.relay + "/chat/completions",
        "--model", "openai/gpt-5.4", "--visual-differencing-model", "openai/gpt-5.4",
        "--reasoning-effort", "medium"]
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(PAPER), MUJOCO_GL="egl", PYTHONUNBUFFERED="1",
        NO_PROXY="127.0.0.1,localhost,::1", no_proxy="127.0.0.1,localhost,::1",
        TMPDIR=str(output))
    # Official simulator controller paths are relative to aspire/sim.
    workdir = PAPER / "aspire/sim"
    write(output / "launch_command.json", {"command": command, "cwd": str(workdir)})
    started = time.monotonic()
    with (output / "console.log").open("w") as log:
        process = subprocess.Popen(command, cwd=workdir, env=environment, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        write(output / "process.json", {"pid": process.pid, "started_unix": time.time()})
        timed_out = False
        try:
            # Original runner can retry a 1000s timeout once. This outer bound
            # only protects a wedged soft-timeout/teardown; it never expands a trial.
            code = process.wait(timeout=2300)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
    write(output / "lifecycle.json", {"exit_code": code, "outer_watchdog_timeout": timed_out,
        "wall_seconds": time.monotonic() - started, "runner_budget_s": 1000})
    print(json.dumps({"output": str(output), "exit_code": code, "outer_watchdog_timeout": timed_out}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
