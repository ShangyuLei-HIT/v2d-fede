"""Construction must enclose the cell without changing its original support."""
from pathlib import Path
import json

import numpy as np
import pytest

from fede.eal.scenes.industrial_environment import environment_layout


SETTINGS = json.loads((Path(__file__).resolve().parents[2] /
                      "configs/fede/eal/scenes/industrial_environment.json").read_text())


def test_apron_partitions_the_added_floor_without_overlap_or_gaps():
    floor = np.array([[-6., -5., -.1], [6., 5., 0.]])
    layout = environment_layout(floor, SETTINGS)
    panels = [np.asarray(b) for n, b in layout["panels"].items() if n.startswith("Floor")]
    all_floors = [floor, *panels]
    for i, left in enumerate(all_floors):
        for right in all_floors[i+1:]:
            intersection = np.minimum(left[1, :2], right[1, :2])-np.maximum(left[0, :2], right[0, :2])
            assert (intersection <= 1e-12).any()
    area = sum(np.prod(b[1, :2]-b[0, :2]) for b in all_floors)
    outer = np.asarray(layout["outer_interior_xy"])
    assert area == pytest.approx(np.prod(outer[1]-outer[0]))
    assert all(b[1, 2] == 0. for b in panels)


def test_walls_stay_outside_original_navigation_cell_and_lights_point_inward():
    floor = np.array([[-6., -5., -.1], [6., 5., 0.]])
    layout = environment_layout(floor, SETTINGS)
    for name, values in layout["panels"].items():
        if name.startswith("Wall"):
            box = np.asarray(values)
            assert (np.minimum(box[1, :2], floor[1, :2])-np.maximum(box[0, :2], floor[0, :2]) < 0).any()
    assert len(layout["fill_lights"]) == 6
    for fixture in layout["fill_lights"]:
        eye, target = np.asarray(fixture["eye"]), np.asarray(fixture["target"])
        assert eye[2] == SETTINGS["fill_height_m"]
        assert target[2] < eye[2]
        assert abs(target[0]) < abs(eye[0])


@pytest.mark.parametrize("floor", [
    [[0., 0., 0.], [0., 1., 1.]], [[0., 0., 0.], [1., float('nan'), 1.]],
    [[0., 0., 0.], [1., -1., 1.]],
])
def test_invalid_floor_is_rejected(floor):
    with pytest.raises(ValueError):
        environment_layout(floor, SETTINGS)


def test_zero_thickness_authored_plane_is_a_valid_floor():
    layout = environment_layout([[-5., -5., 0.], [5., 5., 0.]], SETTINGS)
    assert layout["panels"]["FloorApronFront"][1][2] == 0.


def test_usd_construction_preserves_floor_and_detects_missing_panels_lights(tmp_path):
    import os
    import subprocess

    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = tmp_path / "check.py"
    script.write_text('''
import json, sys
from pathlib import Path
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from fede.eal.scenes.industrial_environment import compile_environment, validate_environment
stage=Usd.Stage.CreateInMemory()
floor=UsdGeom.Cube.Define(stage, '/World/Environment/Floor')
floor.AddScaleOp().Set(Gf.Vec3d(6,5,.05))
floor.AddTranslateOp().Set(Gf.Vec3d(0,0,-1))
source_points=str(floor.GetSizeAttr().Get())
source_transform=str(floor.GetLocalTransformation())
for name in ('EngineeringConcrete','EngineeringWallPaint','EngineeringSupportSteel'):
    UsdShade.Material.Define(stage,'/World/Looks/'+name)
settings=json.loads(Path(sys.argv[1]).read_text())
spec={'visual':{'industrial_environment':settings,'lighting_multiplier':1.0}}
report=compile_environment(stage,spec)
assert report['status']=='authored'
assert str(floor.GetSizeAttr().Get())==source_points
assert str(floor.GetLocalTransformation())==source_transform
assert validate_environment(stage,spec)['status']=='passed'
wall=stage.GetPrimAtPath('/World/IndustrialHall/WallLeft')
UsdPhysics.CollisionAPI(wall).CreateCollisionEnabledAttr(False)
assert any('panel_collision_missing' in e for e in validate_environment(stage,spec)['errors'])
UsdPhysics.CollisionAPI(wall).CreateCollisionEnabledAttr(True)
light=UsdLux.RectLight(stage.GetPrimAtPath('/World/IndustrialHall/Fill00'))
light.CreateIntensityAttr(0.)
assert any('parameters_changed' in e for e in validate_environment(stage,spec)['errors'])
light.CreateIntensityAttr(settings['fill_intensity'])
UsdGeom.Imageable(wall).CreateVisibilityAttr('invisible')
assert any('missing_or_hidden' in e for e in validate_environment(stage,spec)['errors'])
print('floor preserved; real USD panels, collisions, hidden-panel and light tampering verified')
''')
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([str(sdk), str(script), str(root / "configs/fede/eal/scenes/industrial_environment.json")],
                            cwd=root, env=dict(os.environ, PYTHONPATH=str(root / "src"),
                                              CUDA_VISIBLE_DEVICES="", PXR_WORK_THREAD_LIMIT="4"),
                            capture_output=True, text=True, timeout=60, check=False)
    (tmp_path / "sdk_check.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
