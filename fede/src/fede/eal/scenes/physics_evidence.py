"""Read cooked native physics properties without changing the live world."""
from __future__ import annotations

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value).copy()


def capture_native_physics(world):
    """Use raw active physics tensors; never fall back to authored USD mass.

    Solver iteration fields are authored configuration because this SDK has no
    independent native solver getter. Shape slots are retained with padding
    uncertainty; no fictitious slot-to-collider mapping is manufactured.
    """
    from pxr import UsdPhysics

    stage = world.stage
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    paths = sorted(str(prim.GetPath()) for prim in bodies)
    if not paths or world.physics_sim_view is None:
        raise ValueError("Active native physics view and a nonempty body inventory are required")
    view = world.physics_sim_view.create_rigid_body_view(paths)
    if set(view.prim_paths) != set(paths) or len(view.prim_paths) != len(paths):
        raise ValueError("Native body inventory differs from composed USD rigid bodies")
    tensors = {name: _array(getattr(view, method)()) for name, method in {
        "mass_kg": "get_masses", "com_body_xyz_xyzw": "get_coms",
        "inertia_body_at_com_column_major_kg_m2": "get_inertias",
        "shape_material_static_dynamic_friction_restitution": "get_material_properties",
        "shape_contact_offset_m": "get_contact_offsets", "shape_rest_offset_m": "get_rest_offsets",
    }.items()}
    if any(len(value) != len(paths) or not np.isfinite(value).all() for value in tensors.values()):
        raise ValueError("Native mass/inertia/material tensor is incomplete or nonfinite")
    rows, violations = [], []
    for index, path in enumerate(view.prim_paths):
        prim = stage.GetPrimAtPath(path)
        kinematic = bool(UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get())
        values = {name: array[index].tolist() for name, array in tensors.items()}
        mass = float(np.asarray(tensors["mass_kg"][index]).reshape(-1)[0])
        inertia = np.asarray(tensors["inertia_body_at_com_column_major_kg_m2"][index]).reshape(3, 3, order="F")
        eigenvalues = np.linalg.eigvalsh((inertia + inertia.T) / 2)
        if not kinematic and (mass <= 0. or np.any(eigenvalues <= 0.)):
            violations.append({"prim_path": path, "reason": "nonpositive_dynamic_mass_or_inertia"})
        rows.append({"prim_path": path, "kinematic": kinematic, **values,
                     "inertia_eigenvalues_kg_m2": eigenvalues.tolist()})
    authored = []
    for prim in stage.Traverse():
        attributes = {attribute.GetName(): attribute.Get() for attribute in prim.GetAttributes()
                      if "solver" in attribute.GetName().lower() and attribute.HasAuthoredValueOpinion()}
        if attributes:
            authored.append({"prim_path": str(prim.GetPath()), "attributes": attributes})
    return {"schema": "fede.eal.native_physics_properties.v1",
            "status": "passed" if not violations else "failed", "violations": violations,
            "source": "active_native_physics_tensor_view", "physics_dt_s": float(world.get_physics_dt()),
            "physics_tick": int(world.current_time_step_index), "bodies": rows,
            "body_count": len(rows), "solver_configuration": authored,
            "solver_configuration_source": "composed_USD_not_native_solver_readback",
            "shape_slot_mapping": "native_body_shape_slots; padding_and_collider_mapping_unknown",
            "state_mutation": False}
