"""Procedural scene sampling and actual USD synchronization regressions."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from fede.eal.scenes import sorting, tote
from fede.eal.scenes.catalog import ROOT, optional_asset_allowed
from fede.eal.scenes.contracts import scene_spec_hash, validate_scene_spec


@pytest.mark.parametrize("sampler", [sorting.sample_scene, tote.sample_scene])
def test_sample_is_repeatable_and_has_independent_geometry(sampler):
    first = sampler(seed=23002)
    assert first == sampler(seed=23002)
    assert validate_scene_spec(first)
    second = sampler(seed=23003)
    assert scene_spec_hash(first) != scene_spec_hash(second)
    assert (
        first["task_binding"]["station_transforms"] != second["task_binding"]["station_transforms"]
    )
    assert first["initialization"]["physics_hz"] == (
        120 if first["task"]["id"] == "tote_exchange" else 1000
    )
    assert all(s["yaw"] != 0 for s in first["task_binding"]["station_transforms"].values())
    for station in first["task_binding"]["station_transforms"].values():
        assert station["extent_delta"] == [0.0, 0.0]
        if station.get("support_design") == "full_range_height_reassembly":
            assert .5 == station["minimum_working_surface_height_m"] <= station["working_surface_height_m"] <= station["height_cap_m"] == 1.05
            assert station["source_surface_height_m"] + station["height_delta"] == pytest.approx(
                station["working_surface_height_m"]
            )
            assert station["geometry_policy"] == "rigid_levelled_upper_assembly_with_reassembled_grounded_posts"
        else:
            assert 0 <= station["height_delta"] <= 0.065
            assert station["geometry_policy"] == "rigid_source_geometry_with_parametric_metal_support"
    assert first["visual"]["fixture_material_policy"] == "preserve_source_PBR"
    assert first["streams"]["appearance"]["enabled"] is False


@pytest.mark.parametrize("sampler", [sorting.sample_scene, tote.sample_scene])
def test_fixed_200_request_geometry_inventory_coverage(sampler):
    heights, counts, families, extra_counts = set(), set(), set(), set()
    for seed in range(200):
        spec = sampler(seed=seed, profile=("clean", "randomized", "stress")[seed % 3])
        validate_scene_spec(spec)
        heights.add(
            tuple(s["height_delta"] for s in spec["task_binding"]["station_transforms"].values())
        )
        counts.add(len(spec["inventory"]["target_entity_ids"]))
        families.update(
            s["geometry_family"] for s in spec["task_binding"]["station_transforms"].values()
        )
        extra_counts.add(sum(e["task_role"] == "distractor" for e in spec["entities"]))
        clutter = [e for e in spec["entities"] if e["geometry"].get("simready_clutter")]
        assert len({e["geometry"]["category"] for e in clutter}) >= 3
    assert len(heights) == 200
    assert len(counts) > 1
    assert {"precision_shim", "leveling_pad"} <= families
    allowed = {"precision_shim", "leveling_pad", "natural_fixture"}
    if sampler is sorting.sample_scene:
        assert "telescopic_support" in families
        assert "flush_cassette" not in families
        allowed.add("telescopic_support")
    assert families <= allowed
    assert len(extra_counts) > 1 and min(extra_counts) >= 3


def test_optional_instances_are_partitioned_and_core_explicitly_shared():
    for identity in ("BackgroundRack0", "BackgroundRack1", "rack", "box", "automation"):
        assert (
            sum(optional_asset_allowed(identity, split) for split in ("train", "dev", "test")) == 1
        )


def test_sampler_cross_process_identity():
    script = "from fede.eal.scenes.tote import sample_scene; from fede.eal.scenes.contracts import scene_spec_hash; print(scene_spec_hash(sample_scene(seed=23002)))"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    first = subprocess.check_output(
        [str(ROOT / ".venv/bin/python"), "-c", script], env=env, text=True
    ).strip()
    second = subprocess.check_output(
        [str(ROOT / ".venv/bin/python"), "-c", script], env=env, text=True
    ).strip()
    assert first == second


def test_rigid_station_preserves_dimensions_and_rejects_unapproved_span_warp():
    from fede.eal.scenes.tote import transform_point

    station = {
        "pivot": [0.0, 0.0, 0.0],
        "translation": [0.0, 0.0],
        "yaw": 0.0,
        "extent_delta": [0.0, 0.0],
        "stretch_half_width": [0.2, 0.2],
        "height_delta": 0.05,
    }
    a = transform_point([0.8, 0.5, 0.7], station)
    b = transform_point([0.82, 0.5, 0.7], station)
    assert b[0] - a[0] == pytest.approx(0.02)
    assert transform_point([0.8, 0.5, 0.0], station)[2] == pytest.approx(0.05)
    assert transform_point([0.8, 0.5, 0.7], station)[2] == pytest.approx(0.75)
    station["extent_delta"] = [0.1, 0.0]
    with pytest.raises(ValueError, match="nonrigid"):
        transform_point([0.8, 0.5, 0.7], station)


def test_station_pitch_and_yaw_match_rigid_quaternion_about_nonzero_pivot():
    import math
    from fede.eal.scenes.geometry import rotate_vector
    from fede.eal.scenes.tote import quat, station_quat, transform_point

    station = {"pivot": [2., 3., .7], "translation": [.4, -.2], "yaw": math.pi / 2,
               "pitch_rad": math.pi / 2, "height_delta": -.6, "extent_delta": [0., 0.]}
    point = [2., 4., .7]
    assert transform_point(point, station) == pytest.approx([2.4, 2.8, 1.1])
    rotated = rotate_vector(station_quat(station), [0., 1., 0.])
    assert rotated == pytest.approx([0., 0., 1.], abs=1e-12)
    for vector in ([.2, -.8, 1.1], [-.7, .3, -.4]):
        origin = transform_point(station["pivot"], station)
        actual = transform_point([station["pivot"][i] + vector[i] for i in range(3)], station)
        assert [actual[i] - origin[i] for i in range(3)] == pytest.approx(
            rotate_vector(station_quat(station), vector)
        )
    station.pop("pitch_rad")
    assert station_quat(station) == quat(station["yaw"])


def test_sorting_body_pose_does_not_apply_baked_mesh_yaw_twice():
    from fede.eal.scenes.catalog import load_source
    from fede.eal.scenes.geometry import quaternion_multiply, wxyz_to_xyzw, yaw_quaternion
    from fede.eal.scenes.tote import station_quat

    _, original = load_source("logistics_sorting")
    source = {p["id"]: p for p in original["logistics_cycle"]["parcels"]}
    spec = sorting.sample_scene(seed=23001)
    delta = station_quat(spec["task_binding"]["station_transforms"]["feed_trough"])
    for entity in spec["entities"]:
        if entity["task_role"] != "parcel":
            continue
        initial = source[entity["entity_id"]]
        expected = quaternion_multiply(delta, wxyz_to_xyzw(initial["initial_quaternion"]))
        assert entity["orientation"] == pytest.approx(expected)
        if initial["yaw_rad"]:
            assert entity["orientation"] != pytest.approx(
                quaternion_multiply(delta, yaw_quaternion(initial["yaw_rad"]))
            )


@pytest.mark.parametrize("task", ["sorting", "tote"])
def test_native_usd_compiler_and_corruption_rejection(tmp_path, task):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.exists():
        pytest.skip("installed OpenUSD SDK unavailable")
    destination = tmp_path / task
    script = """
import json,sys
from pathlib import Path
from fede.eal.scenes import sorting,tote
from fede.eal.scenes.compiler import compile_scene
from fede.eal.scenes.validation import validate_scene
module=sorting if sys.argv[1]=='sorting' else tote
root=Path(sys.argv[2]);spec=module.sample_scene(seed=23002,profile='clean')
manifest=compile_scene(spec,root)
report=validate_scene(root)
assert report['valid'],report
assert report['levels']['V1']['status']=='unknown'
assert report['fidelity']['status']=='passed'
assert report['fidelity']['render_quality']=='not_run'
assert not report['fidelity']['errors']
assert not report['fidelity']['measurements']['visible_proxy_paths']
assert manifest['sidecars']['fidelity']=='fidelity/audit.json'
if sys.argv[1]=='tote':
    from fede.eal.tiago_exchange_policy import obstacle_contains
    nav_bytes=(root/'navigation.json').read_bytes()
    nav=json.loads(nav_bytes)
    pallet=next(o for o in nav['obstacles'] if o['id']=='ReservePallet')
    assert pallet['dimensions_xyz'][2] < .2
    assert obstacle_contains(pallet['center_xyz'][:2],pallet,0.)
    assert nav['loaded_swept_footprint']['status']=='unknown'
    assert nav['robot_collision_envelope']['status']=='measured_authored_initial_pose'
    from fede.eal.scenes.catalog import file_hash
    from fede.eal.scenes.contracts import scene_content_hash
    nav['obstacles']=[o for o in nav['obstacles'] if o['id']!='ReservePallet']
    (root/'navigation.json').write_text(json.dumps(nav))
    manifest['files']['navigation.json']=file_hash(root/'navigation.json')
    manifest['scene_content_hash']=scene_content_hash(manifest['files'])
    (root/'scene_manifest.json').write_text(json.dumps(manifest))
    rejected=validate_scene(root)
    assert any('navigation obstacles do not cover' in e for e in rejected['errors'])
    (root/'navigation.json').write_bytes(nav_bytes)
    manifest['files']['navigation.json']=file_hash(root/'navigation.json')
    manifest['scene_content_hash']=scene_content_hash(manifest['files'])
    (root/'scene_manifest.json').write_text(json.dumps(manifest))
# A mutually consistent NPZ/sidecar can still use the wrong map convention.
# Keep all file hashes valid so the independent metric check must reject it.
import numpy as np
from fede.eal.scenes.catalog import file_hash
from fede.eal.scenes.contracts import scene_content_hash
map_bytes=(root/'map.npz').read_bytes()
geometry_bytes=(root/'map_geometry.json').read_bytes()
with np.load(root/'map.npz') as artifact:
    occupancy=artifact['occupancy'].copy()
    wrong=np.linalg.inv(artifact['T_map_px'])
geometry=json.loads(geometry_bytes)
geometry['T_map_px']=wrong.tolist()
np.savez_compressed(root/'map.npz',occupancy=occupancy,T_map_px=wrong)
(root/'map_geometry.json').write_text(json.dumps(geometry))
for name in ('map.npz','map_geometry.json'):
    manifest['files'][name]=file_hash(root/name)
manifest['scene_content_hash']=scene_content_hash(manifest['files'])
(root/'scene_manifest.json').write_text(json.dumps(manifest))
rejected=validate_scene(root)
assert any('pixel-to-world affine scale' in e for e in rejected['errors']),rejected
(root/'map.npz').write_bytes(map_bytes)
(root/'map_geometry.json').write_bytes(geometry_bytes)
for name in ('map.npz','map_geometry.json'):
    manifest['files'][name]=file_hash(root/name)
manifest['scene_content_hash']=scene_content_hash(manifest['files'])
(root/'scene_manifest.json').write_text(json.dumps(manifest))
assert validate_scene(root)['valid']
# Retain a byte-valid scene while deliberately destroying a fixture's texture
# graph. The independent visual-structure gate must catch semantic regression.
from pxr import Gf,Sdf,Usd,UsdShade
from fede.eal.scenes.catalog import file_hash
from fede.eal.scenes.contracts import scene_content_hash
from fede.eal.scenes.fidelity import audit_scene
stage=Usd.Stage.Open(str(root/'scene.usda'))
fixture=next(e for e in spec['entities'] if e['geometry'].get('deform_static'))
material=UsdShade.Material.Define(stage,'/World/ReviewTextureLoss')
shader=UsdShade.Shader.Define(stage,'/World/ReviewTextureLoss/Surface')
shader.CreateIdAttr('UsdPreviewSurface')
shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1,0,1))
material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(fixture['prim_path'])).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
stage.GetRootLayer().Save()
manifest['files']['scene.usda']=file_hash(root/'scene.usda')
manifest['scene_content_hash']=scene_content_hash(manifest['files'])
(root/'scene_manifest.json').write_text(json.dumps(manifest))
fidelity=audit_scene(root)
assert fidelity['status']=='failed'
assert any(x.startswith('source_PBR_texture_graph_lost:') for x in fidelity['errors'])
assert manifest['initialization_spec_hash']
texture=next(p for p in manifest['files'] if p.endswith('.png'))
with (root/texture).open('ab') as out:out.write(b'corruption')
assert not validate_scene(root)['valid']
print(json.dumps({'valid_before_tamper':True,'texture_tamper_rejected':True}))
"""
    result = subprocess.run(
        [str(sdk), "-c", script, task, str(destination)],
        cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src")),
        capture_output=True,
        check=False,
        text=True,
    )
    (tmp_path / "compiler.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert json.loads(result.stdout.splitlines()[-1])["texture_tamper_rejected"]
