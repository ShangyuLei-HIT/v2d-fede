"""Seeded, recorded selection of a loaded tote before native simulation starts.

The ``loaded_tote`` and ``product_*`` identifiers are task roles.  Stable physical
inventory identity and barcode are recorded separately, and never change during
an episode.  Selecting a new seed authors a new initial scene, never a live pose.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path


def select_tote_episode(manifest, seed):
    """Return a fresh manifest with one of four reachable loaded slots selected."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("episode seed must be an integer")  # noqa: TRY004 -- selection API uses ValueError for invalid seed values
    out = copy.deepcopy(manifest)
    layout = out["inventory_layout"]
    slots = {s["id"]: s for s in layout["shelf_slots"]}
    candidates = sorted(s["id"] for s in slots.values() if s["task_candidate"])
    chosen = random.Random(f"tote_exchange:{out['variant']}:{seed}").choice(candidates)
    assignment = {"loaded_tote": chosen}
    assignment.update(zip(layout["other_loaded_role_ids"], [s for s in candidates if s != chosen]))
    assignment.update(
        zip(
            layout["empty_role_ids"],
            sorted(s["id"] for s in slots.values() if not s["task_candidate"]),
        )
    )
    bins = {b["id"]: b for b in out["bins"]}
    for role, slot_id in assignment.items():
        slot = slots[slot_id]
        bins[role].update(
            position_xyz=slot["center_xyz"],
            physical_tote_id=slot["physical_tote_id"],
            shelf_slot_id=slot_id,
            code=slot["tote_code"],
        )
    for product in out["products"] + out.get("inventory_products", []):
        center = bins[product["belongs_to"]]["position_xyz"]
        product["position_xyz"] = [center[i] + product["position_local_xyz"][i] for i in range(3)]
        product["physical_product_id"] = (
            bins[product["belongs_to"]]["physical_tote_id"] + "_" + product["parcel_index"]
        )
    selected = slots[chosen]
    out["regions"]["target_slot"].update(
        center_xyz=selected["center_xyz"], code=selected["slot_code"]
    )
    out["task_spec"]["regions"] = copy.deepcopy(out["regions"])
    out["scan_contract"].update(
        location_code=selected["slot_code"], loaded_tote_code=selected["tote_code"]
    )
    out["seed"] = seed
    out["inventory_selection"] = {
        "schema": "fede.eal.tote_inventory_selection.v1",
        "episode_seed": seed,
        "algorithm": "python_random_choice_sorted_loaded_candidates_v1",
        "candidate_slot_ids": candidates,
        "selected_slot_id": chosen,
        "selected_physical_tote_id": selected["physical_tote_id"],
        "selected_tote_code": selected["tote_code"],
        "selected_location_code": selected["slot_code"],
        "role_to_slot": assignment,
        "selection_phase": "authored_initial_state_before_native_stage_load",
        "role_identity_note": "loaded_tote/product_* are task roles; physical_tote_id and physical_product_id are stable inventory identities; label codes belong to physical inventory and slots.",
        "empty_totes_are_distractors_or_replacements": True,
        "native_execution_verified": False,
    }
    return out


def materialize_episode(scene_folder, output, seed):
    """Write a new immutable USD overlay and matching manifest for this seed.

    OpenUSD is imported only here.  This function does not construct SimulationApp
    and must be called before the resulting stage is loaded into native physics.
    """
    import os

    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    source, destination = Path(scene_folder).resolve(), Path(output).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    original = json.loads((source / "manifest.json").read_text())
    manifest = select_tote_episode(original, seed)
    destination.mkdir(parents=True)
    layer_path = destination / "scene.usda"
    stage = Usd.Stage.CreateNew(str(layer_path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(source / "scene.usda", destination)]
    stage.SetEditTarget(stage.GetRootLayer())

    def translate(path, position):
        prim = stage.OverridePrim(path)
        xf = UsdGeom.Xformable(prim)
        op = next(
            (p for p in xf.GetOrderedXformOps() if p.GetOpType() == UsdGeom.XformOp.TypeTranslate),
            None,
        )
        if op is None:
            op = xf.AddTranslateOp()
        op.Set(Gf.Vec3d(*position))

    for item in manifest["bins"] + manifest["products"] + manifest.get("inventory_products", []):
        translate(item["prim_path"], item["position_xyz"])
        if item["id"] in manifest["inventory_selection"]["role_to_slot"]:
            label = stage.OverridePrim(item["prim_path"] + "/ToteCode")
            label.CreateAttribute("eal:barcode", Sdf.ValueTypeNames.String).Set(item["code"])
            material = UsdShade.Material.Get(
                stage, "/World/Looks/Code_" + item["code"].replace("-", "_")
            )
            UsdShade.MaterialBindingAPI.Apply(label).Bind(material)
    region = manifest["regions"]["target_slot"]
    translate(region["prim_path"], region["center_xyz"])
    label = stage.OverridePrim(region["prim_path"] + "/LocationLabel")
    label.CreateAttribute("eal:barcode", Sdf.ValueTypeNames.String).Set(region["code"])
    UsdShade.MaterialBindingAPI.Apply(label).Bind(
        UsdShade.Material.Get(stage, "/World/Looks/Code_" + region["code"].replace("-", "_"))
    )
    # The selected role supplies the location barcode. Disable its duplicate
    # static inventory sign so first-hit scanner rays reach that exact surface.
    for slot in manifest["inventory_layout"]["shelf_slots"]:
        path = "/World/Inventory/SlotLabels/" + slot["id"]
        selected = slot["id"] == manifest["inventory_selection"]["selected_slot_id"]
        UsdGeom.Imageable(stage.OverridePrim(path)).CreateVisibilityAttr(
            UsdGeom.Tokens.invisible if selected else UsdGeom.Tokens.inherited
        )
        UsdPhysics.CollisionAPI(
            stage.OverridePrim(path + "/Backing/Shape")
        ).CreateCollisionEnabledAttr(not selected)
    camera = manifest["cameras"]["task"]
    target = region["center_xyz"]
    eye = [target[0] + 1.3, target[1] - 2.4, 2.15]
    UsdGeom.Xformable(stage.OverridePrim(camera["prim_path"])).MakeMatrixXform().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    )
    camera.update(eye_xyz=eye, target_xyz=target)
    if manifest["robot"].get("asset_reference"):
        manifest["robot"]["asset_reference"] = os.path.relpath(
            (source / manifest["robot"]["asset_reference"]).resolve(), destination
        )
    manifest["source_scene"] = str(source)
    manifest["source_scene_sha256"] = hashlib.sha256(
        (source / "scene.usda").read_bytes()
    ).hexdigest()
    stage.GetRootLayer().Save()
    manifest["stage_sha256"] = hashlib.sha256(layer_path.read_bytes()).hexdigest()
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    (destination / "selection.json").write_text(
        json.dumps(manifest["inventory_selection"], ensure_ascii=False, indent=2) + "\n"
    )
    if (source / "source_snapshot.json").is_file():
        (destination / "source_snapshot.json").write_bytes(
            (source / "source_snapshot.json").read_bytes()
        )
    if (source / "navigation.json").exists():
        navigation = json.loads((source / "navigation.json").read_text())
        navigation["waypoints"]["target_slot"] = region["center_xyz"]
        (destination / "navigation.json").write_text(json.dumps(navigation, indent=2) + "\n")
    return destination
