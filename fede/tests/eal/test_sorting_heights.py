"""Measured full-domain heights and real support/recess failure gates."""
from pathlib import Path
import os
import subprocess

import pytest

from fede.eal.scenes.sorting import sample_scene


def test_height_streams_sample_measured_lower_upper_and_interior_independently():
    observed = {name: set() for name in ("feed_trough", "belt_platform")}
    pairs = []
    for seed in (23001, 23004, 23006, 23017):
        spec = sample_scene(seed=seed, profile="randomized", split="test")
        heights = spec["task_binding"]["functional_heights"]
        H = heights["robot_height_measurement"]["height_m"]
        band = heights["working_height_band_measurement"]
        assert heights["sampling"]["range_m"] == [.5, 1.05]
        assert heights["sampling"]["measured_range_m"] == band["range_m"] == [.4, 1.05]
        assert band["lower_bound_m"] >= band["lower_landmark"]["raw_height_m"]
        assert band["upper_bound_m"] <= band["upper_landmark"]["raw_height_m"] < H
        assert heights["sampling"]["controller_reachability_clamping"] is False
        assert heights["robot_height_measurement"]["stage_sha256"] == spec["task_binding"]["source"]["stage_sha256"]
        records = heights["stations"]
        assert records["feed_trough"]["station_subseed"] != records["belt_platform"]["station_subseed"]
        pairs.append(tuple(row["working_surface_height_m"] for row in records.values()))
        for name, row in records.items():
            h = row["working_surface_height_m"]
            assert .5 <= h <= 1.05
            assert row["native_qualified"] is False
            observed[name].add("lower" if h == .5 else "upper" if h == 1.05 else "interior")
            assert spec["task_binding"]["station_transforms"][name]["support_design"] == "full_range_height_reassembly"
    assert all(values == {"lower", "upper", "interior"} for values in observed.values())
    assert all(a != b for a, b in pairs)


def test_real_usd_height_endpoints_reassemble_support_and_floor_with_negative_checks(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = tmp_path / "check.py"
    script.write_text('''
import copy, json
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from fede.eal.scenes.catalog import load_source
from fede.eal.scenes.sorting import sample_scene
from fede.eal.scenes.sorting_fixtures import compile_families
from fede.eal.scenes.sorting_heights import reassemble_height, validate_heights
from fede.eal.scenes.floor_apertures import apply_floor_apertures
root,_=load_source('logistics_sorting')
baseline=Usd.Stage.Open(str(root/'scene.usda'))
for seed in (23001,23004,23006,23017):
    stage=Usd.Stage.Open(baseline.GetRootLayer(), Sdf.Layer.CreateAnonymous())
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdShade.Material.Define(stage,'/World/Looks/EngineeringSupportSteel').GetPrim().GetReferences().AddInternalReference('/World/Looks/Aluminum')
    spec=sample_scene(seed=seed,profile='randomized',split='test')
    buffers={str(p.GetPath()):str(p.GetAttribute('points').Get()) for p in baseline.Traverse() if p.IsA(UsdGeom.Mesh)}
    compile_families(stage,spec)
    rows=[reassemble_height(stage,stage.GetPrimAtPath('/World/Fixtures/'+n),spec['task_binding']['station_transforms'][n]) for n in ('feed_trough','belt_platform')]
    floor=apply_floor_apertures(stage,[r['floor_aperture'] for r in rows if r['floor_aperture']])
    report={'assemblies':rows,'floor':floor}
    result=validate_heights(stage,baseline,spec,report)
    assert result['status']=='passed',result['errors']
    assert result['working_height_band_measurement']==spec['task_binding']['functional_heights']['working_height_band_measurement']
    tampered=copy.deepcopy(spec)
    tampered['task_binding']['functional_heights']['working_height_band_measurement']['upper_bound_m']=1.1
    assert validate_heights(stage,baseline,tampered,report)['status']=='failed'
    for path,points in buffers.items():
        assert str(stage.GetPrimAtPath(path).GetAttribute('points').Get())==points, path
    for identity,row in result['stations'].items():
        expected=spec['task_binding']['functional_heights']['stations'][identity]['working_surface_height_m']
        assert abs(row['working_surface_height_m']-expected)<2e-6
        assert row['support_geometry_and_connections_verified']
    path=rows[0]['supports'][2]['path']; prim=stage.GetPrimAtPath(path)
    prim.SetActive(False)
    assert any('height_support_missing:' in e for e in validate_heights(stage,baseline,spec,report)['errors'])
    prim.SetActive(True)
    prim.GetAttribute('physxCollision:contactOffset').Set(.1)
    assert any('height_support_contact_parameters_changed:' in e for e in validate_heights(stage,baseline,spec,report)['errors'])
    prim.GetAttribute('physxCollision:contactOffset').Set(.0020000000949949026)
    source=stage.GetPrimAtPath(rows[0]['removed_source_support_components'][0]); source.SetActive(True)
    assert any('height_source_component_activity_changed:' in e for e in validate_heights(stage,baseline,spec,report)['errors'])
    source.SetActive(False)
    if floor['status']=='authored':
        stage.GetPrimAtPath('/World/Fixtures/floor/FloorCollision').SetActive(True)
        assert validate_heights(stage,baseline,spec,report)['status']=='failed'
    print('seed',seed,'measured lower/upper/interior actual geometry and tamper gates verified')
legacy=Path('runs/eal_completion_20261024_02/scenes/sorting_23017')
if legacy.is_dir():
    old_spec=json.loads((legacy/'scene_spec.json').read_text())
    old_report=json.loads((legacy/'height_reassembly.json').read_text())
    old_stage=Usd.Stage.Open(str(legacy/'scene.usda'))
    old_baseline=Usd.Stage.Open(str(legacy/'source_baseline.usda'))
    actual=validate_heights(old_stage,old_baseline,old_spec,old_report)
    sealed=json.loads((legacy/'fidelity/audit.json').read_text())['functional_heights']
    assert actual==sealed, actual
    assert 'working_height_band_measurement' not in actual
    old_spec['versions']['profile']['version']='eal_scene_profiles_v5_shin_to_shoulder'
    assert 'legacy_full_height_range_contract_invalid' in validate_heights(old_stage,old_baseline,old_spec,old_report)['errors']
    print('sealed historical [0,H] audit still exactly readable; current profile cannot impersonate it')
''')
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([str(sdk), str(script)], cwd=root,
                            env=dict(os.environ, PYTHONPATH=str(root / "src"), CUDA_VISIBLE_DEVICES="", PXR_WORK_THREAD_LIMIT="4"),
                            capture_output=True, text=True, timeout=180, check=False)
    (tmp_path / "sdk_check.log").write_text(result.stdout+result.stderr)
    assert result.returncode == 0, result.stdout+result.stderr
