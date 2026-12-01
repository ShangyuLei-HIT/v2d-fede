"""Installed, hash-bound scene ingredients; no downloads or online asset generation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CONFIG_ROOT = ROOT / "configs/fede/eal/scenes"
DEFAULT_SOURCES = {
    "tote_exchange": "runs/eal_completion_20261022/scenes/dense_inventory_delivery_01/base",
    "logistics_sorting": "assets/real2sim/logistics_sorting_benchmark/logistics_sorting_isaac",
}


def digest(value):
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    )


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def source_directory(task, source_root=None):
    source = Path(source_root) if source_root else ROOT / DEFAULT_SOURCES[task]
    source = source.absolute()
    if not (source / "scene.usda").is_file():
        raise FileNotFoundError(f"installed {task} source unavailable: {source}")
    return source


def load_source(task, source_root=None):
    source = source_directory(task, source_root)
    filename = "manifest.json" if task == "tote_exchange" else "isaac_manifest.json"
    return source, json.loads((source / filename).read_text())


def load_profile(profile="randomized", split="dev"):
    all_profiles = json.loads((CONFIG_ROOT / "profiles.json").read_text())
    if profile not in all_profiles["profiles"] or split not in all_profiles["splits"]:
        raise ValueError("unknown scene profile or split")
    parameters = copy.deepcopy(all_profiles["profiles"][profile])
    parameters["translation_m"] *= all_profiles["splits"][split]["layout_scale"]
    return parameters, all_profiles


def source_identity(source, manifest):
    try:
        logical = source.relative_to(ROOT).as_posix()
    except ValueError:
        raise ValueError("source_root must be an installed source inside the workspace") from None
    catalog = json.loads((CONFIG_ROOT / "asset_catalog.json").read_text())
    entry = next(
        (entry for entry in catalog["entries"].values() if entry["source_scene"] == logical), None
    )
    if entry is None:
        raise ValueError("source_root is not registered in the frozen installed asset catalog")
    return {
        "path": logical,
        "stage_sha256": file_hash(source / "scene.usda"),
        "manifest_sha256": digest(manifest),
        "dependency_catalog_sha256": digest(entry["dependencies"]),
    }


def sorting_runtime_contract(*, scene=None):
    """Freeze the actual installed G1 settings and controller inputs before launch.

    Procedural scenes currently use the benchmark defaults and simulation.toml.
    A scene overlay is accepted at execution only if its effective values match
    the sampled contract. No simulator or model inference is imported here.
    """
    import math
    import sys
    from dataclasses import asdict

    benchmark = ROOT / "assets/real2sim/logistics_sorting_benchmark"
    module_root = str(benchmark / "src")
    added = module_root not in sys.path
    if added:
        sys.path.insert(0, module_root)
    try:
        from logistics_benchmark.runtime.session.settings import Settings
        from logistics_benchmark.judgement.contact_timing import PROTOCOL

        settings = Settings.load(benchmark / "configs/simulation.toml", scene=scene)
    finally:
        if added:
            sys.path.remove(module_root)
    effective = json.loads(json.dumps(asdict(settings), allow_nan=False))
    physics_hz = 1.0 / settings.physics.timestep
    if (
        not math.isclose(physics_hz, 1000.0, rel_tol=0.0, abs_tol=1e-9)
        or settings.physics.control_hz != 250
        or settings.physics.policy_hz != 50
    ):
        raise ValueError("procedural G1 requires frozen 1000/250/50 Hz native clocks")
    settings_paths = [
        benchmark / "configs/simulation.toml",
        benchmark / "src/logistics_benchmark/runtime/session/config.py",
        benchmark / "src/logistics_benchmark/runtime/session/settings.py",
    ]
    controller_paths = [
        benchmark / "src/logistics_benchmark/runtime/backends/isaac_controller.py",
        benchmark / "src/logistics_benchmark/runtime/backends/isaac_hand_contacts.py",
        benchmark / "src/logistics_benchmark/runtime/backends/isaac_initial_state.py",
        benchmark / "assets/robot/calibration.json",
        benchmark / "assets/robot/g1_29dof_with_hand.urdf",
        benchmark / "assets/models/manifest.json",
        benchmark / "assets/models/amo_jit.pt",
        benchmark / "assets/models/adapter_jit.pt",
        benchmark / "assets/models/adapter_norm_stats.pt",
    ]
    controller_paths.extend(
        sorted((benchmark / "vendor/holosoma_inference/g1_control").glob("*.py"))
    )
    controller_files = {
        path.relative_to(ROOT).as_posix(): file_hash(path) for path in sorted(controller_paths)
    }
    return {
        "physics_hz": 1000,
        "contact_measurement": copy.deepcopy(PROTOCOL),
        "control_hz": 250,
        "policy_hz": 50,
        "settle_ticks": 10000,
        "settle_seconds": 10.0,
        "runtime_settings": {
            "effective": effective,
            "sha256": digest(effective),
            "inputs": {
                path.relative_to(ROOT).as_posix(): file_hash(path) for path in settings_paths
            },
        },
        "controller_identity": {"files": controller_files, "sha256": digest(controller_files)},
    }


def compilation_inputs():
    """Complete Python/config identities used to sample and materialize a scene."""
    directory = Path(__file__).parent
    source_files = {
        p.relative_to(directory).as_posix(): file_hash(p) for p in sorted(directory.rglob("*.py"))
    }
    for relative in (
        "src/fede/eal/schema.py",
        "src/fede/eal/elevation_station.py",
        "src/fede/eal/elevation_guides.py",
        "src/fede/eal/common_access_workstations.py",
        "assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/tools/isaac_scene_assets.py",
        "assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/tools/isaac_scene_geometry.py",
        "assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/runtime/backends/isaac_initial_state.py",
    ):
        source_files[relative] = file_hash(ROOT / relative)
    config_files = {
        p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(CONFIG_ROOT.rglob("*.json"))
    }
    config_files["configs/eal/tote_service_layout_v1.json"] = file_hash(
        ROOT / "configs/eal/tote_service_layout_v1.json")
    return source_files, config_files


def base_spec(task, robot, seed, profile, split, candidate_index, repetition, source, native):
    from .random import NamedStreams

    parameters, profiles = load_profile(profile, split)
    if profile == "fixture_sku_cpu_dev" and (task != "tote_exchange" or split != "dev"):
        raise ValueError("fixture_sku_cpu_dev is supported only for tote_exchange/dev")
    caps = json.loads((CONFIG_ROOT / "capabilities.json").read_text())
    capability = caps.get(robot)
    # Keep the legacy single-task field for old catalogs, while allowing the
    # benchmark's explicit cross-embodiment deployments.
    supported_tasks = capability.get("tasks") if isinstance(capability, dict) else None
    if supported_tasks is None and isinstance(capability, dict):
        supported_tasks = [capability.get("task")]
    if not isinstance(supported_tasks, list) or task not in supported_tasks:
        raise ValueError(f"unsupported task/robot combination: {task}/{robot}")
    streams = NamedStreams(
        task=task,
        embodiment=robot,
        split=split,
        episode_seed=seed,
        repetition=repetition,
        candidate_index=candidate_index,
    )
    source_id = source_identity(source, native)
    fidelity_assets = json.loads((CONFIG_ROOT / "fidelity_assets.json").read_text())
    source_files, config_files = compilation_inputs()
    versions = {
        "sampler": {"version": "parametric_installed_v1", "sha256": digest(source_files)},
        "compiler": {
            "version": "usd_overlay_v1",
            "sha256": source_files.get("compiler.py", digest("unavailable")),
        },
        "profile": {"version": profiles["version"], "sha256": digest(profiles)},
        "asset_catalog": {"version": "installed_source_v1", "sha256": digest(source_id)},
        "source": {
            "version": "complete_compilation_inputs_v2",
            "sha256": digest({"python": source_files, "configuration": config_files}),
        },
    }
    spec = {
        "schema": "fede.eal.scene_spec.v1",
        "task": {
            "id": task,
            "version": "tote_exchange_v1" if task == "tote_exchange" else "physical_sorting_v2",
        },
        "embodiment": {"id": robot, "profile_sha256": digest(caps[robot])},
        "split": split,
        "episode_seed": seed,
        "seed_policy_version": "seed_policy_v2",
        "candidate_index": candidate_index,
        "repetition": repetition,
        "versions": versions,
        "streams": streams.receipt,
        "units": {"length": "m", "angle": "rad", "up_axis": "Z", "quaternion": "xyzw"},
        "frames": {},
        "entities": [],
        "role_bindings": {},
        "inventory": {"owners": {}, "target_entity_ids": [], "barcodes": {}},
        "initialization": {
            "physics_hz": native.get("physics_hz", 120 if task == "tote_exchange" else 1000),
            "settle_ticks": 600 if task == "tote_exchange" else 10000,
            "robot": copy.deepcopy(native.get("robot", {})),
            "devices": "fresh_session",
            "terminal": "empty_ledger",
            "control_hz": 120 if task == "tote_exchange" else 250,
            "policy_hz": 20 if task == "tote_exchange" else 50,
        },
        "physics": {
            "engine": "PhysX",
            "dynamics_randomization": False,
            "source_parameters": "unchanged_installed_source",
        },
        "visual": {
            "sensor_randomization": False,
            "map_permission": "validator_private",
            "profile": profile,
            "industrial_environment": json.loads((CONFIG_ROOT / "industrial_environment.json").read_text()),
        },
        "constraints": {
            "profile": profile,
            "capability": caps[robot],
            "budgets": profiles["budgets"],
            "native_qualification": "not_certified",
            "split": profiles["splits"][split],
        },
        "task_binding": {
            "source": source_id,
            "fidelity_assets": fidelity_assets,
            "native_manifest": copy.deepcopy(native),
            "disabled_prims": [],
            "station_transforms": {},
            "source_files": source_files,
            "config_files": config_files,
        },
    }
    if task == "logistics_sorting":
        spec["initialization"].update(sorting_runtime_contract())
    return spec, streams, parameters


def entity(
    identity,
    role,
    path,
    position,
    orientation,
    source_hash,
    *,
    dynamic=False,
    mass=0.0,
    geometry=None,
):
    return {
        "entity_id": identity,
        "task_role": role,
        "asset_id": path,
        "asset_version": "installed_source_v1",
        "asset_sha256": source_hash,
        "parent_frame": "world",
        "position": list(position),
        "orientation": list(orientation),
        "prim_path": path,
        "geometry": geometry or {},
        "physics": {
            "dynamic": dynamic,
            "mass_kg": mass,
            "collision": "installed_source_collision",
            "friction_source": "installed_source_material",
            "inertia": "native_from_collision_and_mass",
        },
    }


def optional_asset_allowed(identity, split):
    """Freeze disjoint optional installed instance sets, while sharing core assets."""
    partition = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16) % 3
    return partition == {"train": 0, "dev": 1, "test": 2}[split]
