"""Packing regressions from measured startup penetration, without simulation."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fede.eal.scenes import sorting, tote
from fede.eal.scenes.catalog import ROOT, load_source
from fede.eal.scenes.sorting_packing import load_geometry, pack_parcels


@pytest.fixture(scope="module")
def sorting_spec():
    return sorting.sample_scene(seed=23001, profile="randomized")


@pytest.mark.parametrize("count", [25, 32])
def test_measured_packing_preserves_full_selected_inventory(sorting_spec, count):
    _, original = load_source("logistics_sorting")
    selected = list(original["objects"])[:count]
    before = copy.deepcopy(original)
    packing = pack_parcels(selected, sorting_spec["task_binding"]["source"])
    assert set(packing["parcels"]) == set(selected)
    assert original == before
    assert packing["native_stability_verified"] is False
    assert all(
        row["pose_correction_after_initialization"] is False for row in packing["parcels"].values()
    )
    # The native failure was the mailer spanning unequal-height boxes. Its
    # source Core penetrated parcel_003 by 31.9 mm. A declared pose alone is
    # insufficient: check the measured lowest collision vertex after packing.
    _, _, shapes = load_geometry(sorting_spec["task_binding"]["source"])
    mailer = packing["parcels"]["parcel_021"]
    bottom = min(s.minimum[2] for s in shapes["parcel_021"]) + mailer["translation_source_m"][2]
    assert bottom == pytest.approx(mailer["support_top_z_source_m"] + 0.003)
    assert np.linalg.norm(mailer["translation_source_m"]) > 0.03
    assert (
        len({packing["parcels"][key]["support_entity_id"] for key in selected[20:]}) == count - 20
    )


def test_unsupported_inventory_and_stale_measured_source_rejected(sorting_spec):
    source = sorting_spec["task_binding"]["source"]
    with pytest.raises(ValueError, match="no collision-free stable upper support"):
        pack_parcels(["parcel_021"], source)
    with pytest.raises(ValueError, match="catalog is stale"):
        pack_parcels(["parcel_target"], {**source, "stage_sha256": "sha256:" + "0" * 64})


def test_sampler_keeps_native_dimensions_mass_and_quantity(sorting_spec):
    _, original = load_source("logistics_sorting")
    original_rows = {p["id"]: p for p in original["logistics_cycle"]["parcels"]}
    rows = sorting_spec["task_binding"]["native_manifest"]["logistics_cycle"]["parcels"]
    assert len(rows) == 25  # Frozen inventory draw for the failed native seed.
    for row in rows:
        for key in ("kind", "mass_kg", "dimensions_m", "barcode_value"):
            assert row[key] == original_rows[row["id"]][key]


def test_tote_rotated_support_and_label_metadata():
    _, source = load_source("tote_exchange")
    spec = tote.sample_scene(seed=23002)
    native = spec["task_binding"]["native_manifest"]
    before = source["regions"]["spare_stack"]["physical_support_center_xyz"]
    station = spec["task_binding"]["station_transforms"]["reserve"]
    x, y = (before[i] - station["pivot"][i] for i in (0, 1))
    c, s = math.cos(station["yaw"]), math.sin(station["yaw"])
    expected = [
        station["pivot"][0] + station["translation"][0] + c * x - s * y,
        station["pivot"][1] + station["translation"][1] + s * x + c * y,
        before[2] + station["height_delta"],
    ]
    assert native["regions"]["spare_stack"]["physical_support_center_xyz"] == pytest.approx(
        expected
    )
    for regions in (native["regions"], native["task_spec"]["regions"]):
        assert all("label_surface_world_y_m" not in value for value in regions.values())


def test_actual_usd_packing_rejects_pose_and_unlisted_collider_tampering(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.exists():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = r"""
import json
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from fede.eal.scenes.catalog import ROOT
from fede.eal.scenes.sorting import sample_scene
from fede.eal.scenes.sorting_packing import validate_usd_packing
from fede.eal.scenes.compiler import _deform_static, _matrix, _set_world_pose
spec=sample_scene(seed=23001)
stage=Usd.Stage.Open(str(ROOT/spec['task_binding']['source']['path']/'scene.usda'))
# Every edit lives only in an anonymous session layer; source bytes stay intact.
stage.SetEditTarget(stage.GetSessionLayer())
# Only geometry is under test; production material closure is checked by the
# independent compiler/fidelity integration suite.
UsdShade.Material.Define(stage,'/World/Looks/EngineeringSupportSteel')
for path in spec['task_binding']['disabled_prims']:
    stage.GetPrimAtPath(path).SetActive(False)
for entity in spec['entities']:
    if entity['geometry'].get('deform_static'):
        _deform_static(stage,stage.GetPrimAtPath(entity['prim_path']),spec['task_binding']['station_transforms'][entity['geometry']['station']])
    if entity['task_role']!='parcel':continue
    prim=stage.GetPrimAtPath(entity['prim_path'])
    root=stage.GetPrimAtPath(entity['geometry']['parcel_root'])
    cache=UsdGeom.XformCache()
    local=cache.GetLocalToWorldTransform(prim)*cache.GetLocalToWorldTransform(root).GetInverse()
    target=local.GetInverse()*_matrix(entity['position'],entity['orientation'])
    q=target.ExtractRotationQuat()
    _set_world_pose(stage,root,list(target.ExtractTranslation()),[*q.GetImaginary(),q.GetReal()])
report=validate_usd_packing(stage,spec)
assert report['status']=='passed',report
assert report['parcel_count']==25 and report['penetrations']==[]
measurements=report['support_measurements']
assert all(abs(r['source_vertical_clearance_m']-.003)<2e-5 for r in measurements.values())
assert all(abs(r['actual_support_plane_separation_m']-r['source_support_plane_separation_m'])<2e-5 for r in measurements.values())
assert any(abs(r['actual_world_vertical_extrema_gap_m']-.003)>2e-5 for r in measurements.values())
root=stage.GetPrimAtPath('/World/Parcels/parcel_021')
attr=UsdGeom.Xformable(root).GetOrderedXformOps()[0].GetAttr()
saved=attr.Get()
m=Gf.Matrix4d(saved)
p=m.ExtractTranslation();m.SetRow(3,Gf.Vec4d(p[0],p[1],p[2]-.05,1))
attr.Set(m)
rejected=validate_usd_packing(stage,spec)
assert rejected['status']=='failed' and any('rigid transform' in e for e in rejected['errors']),rejected
attr.Set(saved)
# A new static obstacle outside /World/Fixtures must not evade packing checks.
pose=next(e['position'] for e in spec['entities'] if e['entity_id']=='parcel_021')
cube=UsdGeom.Cube.Define(stage,'/World/UnlistedPackingObstacle')
cube.CreateSizeAttr(.1);cube.AddTranslateOp().Set(Gf.Vec3d(*pose))
UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
rejected=validate_usd_packing(stage,spec)
assert rejected['status']=='failed' and any('/World/UnlistedPackingObstacle' in pair for pair in rejected['penetrations']),rejected
print(json.dumps({'valid':report,'tamper_rejected':True}))
"""
    result = subprocess.run(
        [str(sdk), "-P", "-c", script],
        cwd=ROOT,
        env=dict(
            os.environ, PYTHONPATH=str(ROOT / "src"), PXR_WORK_THREAD_LIMIT="4", OMP_NUM_THREADS="1"
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    (tmp_path / "actual_usd_packing.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert json.loads(result.stdout.splitlines()[-1])["tamper_rejected"]
