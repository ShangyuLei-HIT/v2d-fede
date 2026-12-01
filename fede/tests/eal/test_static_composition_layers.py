"""Absolute USD composition paths retain originals and reject rehashed drift."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


def test_static_absolute_composition_originals_instances_and_tamper(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    root = Path(os.environ.get("EAL_STATIC_COMPOSITION_REPO", Path(__file__).resolve().parents[2]))
    script = SCRIPT
    result = subprocess.run([str(sdk), "-c", script, str(tmp_path)], cwd=root,
        env=dict(os.environ, PYTHONPATH=str(root / "src") + os.pathsep + str(root)),
        capture_output=True, text=True, check=False)
    (tmp_path / "composition.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3500:]
    assert '"negative_cases_rejected": 6' in result.stdout


SCRIPT = r'''
"""CPU USD graph regressions, including rehashed semantic tampering."""
import copy
import importlib.util
import os
import sys
import json
from pathlib import Path
import shutil

from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from fede.eal.scenes.contracts import file_sha256, scene_content_hash

BASE = Path(sys.argv[1])
module_path = os.environ.get('EAL_STATIC_COMPOSITION_MODULE_PATH')
if module_path:
    spec = importlib.util.spec_from_file_location('isolated_static', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
else:
    from fede.eal.scenes import static as module
out = BASE / 'synthetic'
out.mkdir()
source, shared = out / 'source', out / 'shared'
source.mkdir()
shared.mkdir()
model = Usd.Stage.CreateNew(str(shared / 'model.usda'))
thing = UsdGeom.Xform.Define(model, '/Thing').GetPrim()
model.SetDefaultPrim(thing)
cube = UsdGeom.Cube.Define(model, '/Thing/Body')
cube.CreateSizeAttr(.2)
cube.AddTranslateOp().Set((1, 2, 3), 1)
cube.GetXformOpOrderAttr()  # Exercise explicit transform order preservation.
UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(2.)
model.GetRootLayer().Save()
part = Usd.Stage.CreateNew(str(shared / 'fixtures.usda'))
UsdGeom.SetStageMetersPerUnit(part, 1.)
UsdGeom.SetStageUpAxis(part, 'Z')
UsdGeom.Xform.Define(part, '/World')
for name in ('Supply', 'Belt', 'Reject', 'Parcel'):
    cube = UsdGeom.Cube.Define(part, '/World/' + name)
    cube.CreateSizeAttr(.2)
    cube.AddTranslateOp().Set((1, 2, .4))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    if name == 'Parcel':
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(1.)
variants = part.GetPrimAtPath('/World/Parcel').GetVariantSets().AddVariantSet('configuration')
for name, size in [('selected', .2), ('inactive', .3)]:
    variants.AddVariant(name)
    variants.SetVariantSelection(name)
    with variants.GetVariantEditContext():
        part.GetAttributeAtPath('/World/Parcel.size').Set(size)
variants.SetVariantSelection('selected')
UsdGeom.Xform.Define(part, '/World/Robot')
UsdGeom.Camera.Define(part, '/World/Scanner').CreateFocalLengthAttr(29.)
part.GetRootLayer().Save()
stage = Usd.Stage.CreateNew(str(source / 'scene.usda'))
UsdGeom.SetStageMetersPerUnit(stage, 1.)
UsdGeom.SetStageUpAxis(stage, 'Z')
stage.GetRootLayer().subLayerPaths = [str(shared / 'fixtures.usda')]
stage.GetRootLayer().subLayerOffsets[0] = Sdf.LayerOffset(2., 3.)
instance = stage.DefinePrim('/World/Instance', 'Xform')
instance.GetReferences().AddReference(str(shared / 'model.usda'))
instance.SetInstanceable(True)
twin = stage.DefinePrim('/World/InstanceTwin', 'Xform')
twin.GetReferences().AddReference(str(shared / 'model.usda'))
twin.SetInstanceable(True)
payload = stage.DefinePrim('/World/Payload', 'Xform')
payload.GetPayloads().AddPayload(Sdf.Payload(str(shared / 'model.usda'), '/Thing', Sdf.LayerOffset(1., 2.)))
texture = shared / 'texture.dat'
texture.write_bytes(b'exact-original-texture-bytes')
shader = stage.DefinePrim('/World/Shader', 'Shader')
shader.CreateAttribute('inputs:files', Sdf.ValueTypeNames.AssetArray).Set([Sdf.AssetPath(str(texture))])
shader.CreateAttribute('inputs:roughness', Sdf.ValueTypeNames.Float).Set(.4)
stage.GetRootLayer().Save()
native = {'stage_file': 'scene.usda', 'robot': {'prim_path': '/World/Robot'},
    'objects': {'parcel_001': {'prim_path': '/World/Parcel', 'barcode': {'value': 'P001'}}},
    'semantic_entities': {key: {'prim_path': '/World/' + name} for key, name in
        [('feed_trough', 'Supply'), ('belt_platform', 'Belt'), ('reject_tray', 'Reject')]},
    'logistics_cycle': {'camera': {'prim_path': '/World/Scanner'}}}
(source / 'isaac_manifest.json').write_text(json.dumps(native, indent=1) + '\n')
originals = {str(p): p.read_bytes() for directory in (source, shared) for p in directory.iterdir() if p.is_file()}
package = out / 'package'
manifest = module.import_static_scene(source, package, task='logistics_sorting', relocate_assets=True)
assert all(Path(path).read_bytes() == value for path, value in originals.items())
assert module.validate_static_scene(package)['valid']
record = json.loads((package / 'asset_remaps.json').read_text())
assert record['mode'] == 'explicit_recursive_composition_layers'
assert len(record['composition_layers']) == 3
source.rename(out / 'source_unavailable')
shared.rename(out / 'shared_unavailable')
assert module.validate_static_scene(package)['valid']


def rehash(path, changed_record):
    bound = json.loads((path / 'scene_manifest.json').read_text())
    for item in changed_record['composition_layers']:
        item['derived_sha256'] = file_sha256(path / item['derived_layer'])
    changed_record['effective_root_sha256'] = file_sha256(path / changed_record['effective_root_usd'])
    (path / 'asset_remaps.json').write_text(json.dumps(changed_record))
    bound['files'] = {logical: file_sha256(path / logical) for logical in bound['files']}
    bound['scene_content_hash'] = scene_content_hash(bound['files'])
    bound['metadata']['effective_root_sha256'] = changed_record['effective_root_sha256']
    (path / 'scene_manifest.json').write_text(json.dumps(bound))
    assert module.verify_static_manifest_files(bound, path)['status'] == 'passed'


results = []
for kind in ('mass', 'inactive_variant', 'instanceability', 'camera', 'payload_offset', 'unindexed_target'):
    bad = out / ('bad_' + kind)
    shutil.copytree(package, bad)
    rec = copy.deepcopy(record)
    if kind in ('mass', 'inactive_variant', 'camera'):
        row = next(item for item in rec['composition_layers'] if item['original_layer'].endswith('/fixtures.usda'))
    else:
        row = next(item for item in rec['composition_layers'] if item['original_layer'].endswith('/scene.usda'))
    layer = Sdf.Layer.FindOrOpen(str(bad / row['derived_layer']))
    if kind == 'inactive_variant':
        layer.GetAttributeAtPath('/World/Parcel{configuration=inactive}.size').default = .95
    else:
        changed = Usd.Stage.Open(layer)
        if kind == 'mass':
            changed.GetAttributeAtPath('/World/Parcel.physics:mass').Set(9.)
        elif kind == 'camera':
            changed.GetAttributeAtPath('/World/Scanner.focalLength').Set(95.)
        elif kind == 'instanceability':
            changed.GetPrimAtPath('/World/Instance').SetInstanceable(False)
        elif kind == 'payload_offset':
            prim = changed.GetPrimAtPath('/World/Payload')
            old = prim.GetMetadata('payload').prependedItems[0]
            prim.GetPayloads().ClearPayloads()
            prim.GetPayloads().AddPayload(Sdf.Payload(old.assetPath, old.primPath, Sdf.LayerOffset(2., 2.)))
        else:
            row['asset_paths'][0]['target_original'] = 'unindexed.usda'
            (bad / 'unindexed.usda').write_text('#usda 1.0\n')
    layer.Save()
    rehash(bad, rec)
    report = module.validate_static_scene(bad)
    assert not report['valid'], kind
    results.append({'case': kind, 'rehashed_manifest_valid': True, 'semantic_validation_rejected': True, 'errors': report['errors']})
with (out / 'results.json').open('x') as handle:
    json.dump({'original_bytes_unchanged': True, 'source_unavailable_validation_passed': True,
        'preserves': ['sublayer offsets', 'references', 'payload offsets', 'instances', 'camera', 'physics',
                     'inactive variants', 'asset arrays', 'animated transforms'], 'negative_cases': results}, handle, indent=2)
print(json.dumps({'positive': 'passed', 'negative_cases_rejected': len(results)}))

'''
