"""Original-byte scene import must remain relocatable without a sampler."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_static_original_bytes_closure_relocation_and_failure_evidence(tmp_path):
    sdk = Path(os.environ.get("HOMEBODY_ISAAC_PYTHON", "/isaac-sim/python.sh"))
    if not sdk.is_file():
        pytest.skip("installed OpenUSD SDK unavailable")
    script = r'''
import copy,json,shutil,sys
from pathlib import Path
from pxr import Sdf,Usd,UsdGeom,UsdPhysics
from tools.import_eal_static_scene import import_static_scene,validate_static_scene,verify_static_manifest_files,validate_static_spec
base=Path(sys.argv[1]);source=base/'source';source.mkdir()
shared=base/'common';shared.mkdir()
part=Usd.Stage.CreateNew(str(shared/'fixtures.usda'))
UsdGeom.SetStageMetersPerUnit(part,1.0);UsdGeom.SetStageUpAxis(part,'Z')
UsdGeom.Xform.Define(part,'/World')
for name in ['Supply','Belt','Reject','Parcel']:
    body=UsdGeom.Cube.Define(part,'/World/'+name)
    body.CreateSizeAttr(.2)
    body.AddTranslateOp().Set((1,2,.4))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    if name=='Parcel':
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(1.)
UsdGeom.Xform.Define(part,'/World/Robot')
UsdGeom.Camera.Define(part,'/World/Scanner')
part.GetRootLayer().Save()
root=Usd.Stage.CreateNew(str(source/'scene.usda'))
UsdGeom.SetStageMetersPerUnit(root,1.0);UsdGeom.SetStageUpAxis(root,'Z')
root.GetRootLayer().subLayerPaths=['../common/fixtures.usda'];root.GetRootLayer().Save()
native={'stage_file':'scene.usda','robot':{'prim_path':'/World/Robot'},
 'objects':{'parcel_001':{'prim_path':'/World/Parcel','barcode':{'value':'P001'}}},
 'semantic_entities':{key:{'prim_path':'/World/'+value} for key,value in
 [('feed_trough','Supply'),('belt_platform','Belt'),('reject_tray','Reject')]},
 'logistics_cycle':{'camera':{'prim_path':'/World/Scanner'}}}
(source/'isaac_manifest.json').write_text(json.dumps(native,indent=1)+'\n')
(source/'task_scene.json').write_text('{"keep": "original spacing"}\n')
original={str(p):p.read_bytes() for p in [source/'scene.usda',source/'isaac_manifest.json',source/'task_scene.json',shared/'fixtures.usda']}
# A static importer must never touch either sampler, even indirectly.
import fede.eal.scenes.sorting,fede.eal.scenes.tote
fede.eal.scenes.sorting.sample_scene=lambda **kw: (_ for _ in ()).throw(AssertionError('sampled static'))
fede.eal.scenes.tote.sample_scene=fede.eal.scenes.sorting.sample_scene
out=base/'export'
manifest=import_static_scene(source,out,task='logistics_sorting')
spec=json.loads((out/manifest['scene_spec_path']).read_text())
assert spec['episode_seed'] is None and spec['streams']=={} and spec['metadata']['randomization_applied'] is False
assert spec['inventory']['target_entity_ids']==['parcel_001']
assert manifest['root_usd'].startswith('dependencies/fs/')
for item in manifest['dependencies']:
    assert (out/item['logical_path']).read_bytes()==Path(item['source_path']).read_bytes()
assert (out/manifest['sidecars']['native_manifest']).read_bytes()==original[str(source/'isaac_manifest.json')]
assert all(Path(path).read_bytes()==data for path,data in original.items())
assert validate_static_scene(out)['levels']['V1']['status']=='unknown'
assert validate_static_scene(out)['levels']['V2']['status']=='not_run'
relocated=base/'relocated';shutil.copytree(out,relocated)
source.rename(base/'source_hidden');shared.rename(base/'common_hidden')
report=validate_static_scene(relocated)
assert report['valid'],report
assert verify_static_manifest_files(manifest,relocated)['status']=='passed'
bad_runtime=copy.deepcopy(manifest)
bad_runtime['metadata']['mdl_runtime_search_roots']=['unindexed_materials']
try: verify_static_manifest_files(bad_runtime,relocated)
except ValueError: pass
else: raise AssertionError('unbound runtime MDL search path accepted')
bad=copy.deepcopy(spec);bad['episode_seed']=0
try: validate_static_spec(bad)
except ValueError: pass
else: raise AssertionError('accepted fake static seed')
try: import_static_scene(base/'source_hidden',out,task='logistics_sorting')
except FileExistsError: pass
else: raise AssertionError('overwrote prior result')
with (relocated/manifest['root_usd']).open('ab') as h:h.write(b'\n# corruption')
assert not validate_static_scene(relocated)['valid']
# An absolute composition reference cannot be made relocatable by copying bytes.
absolute=base/'absolute';absolute.mkdir()
a=Usd.Stage.CreateNew(str(absolute/'scene.usda'));UsdGeom.SetStageMetersPerUnit(a,1.0);UsdGeom.SetStageUpAxis(a,'Z')
a.GetRootLayer().subLayerPaths=[str(base/'common_hidden/fixtures.usda')];a.GetRootLayer().Save()
(absolute/'isaac_manifest.json').write_text(json.dumps(native))
try: import_static_scene(absolute,base/'reject_absolute',task='logistics_sorting')
except ValueError as exc: assert 'without rewriting bytes' in str(exc),str(exc)
else: raise AssertionError('absolute reference accepted')
assert (base/'.reject_absolute.partial/import_error.json').is_file()
attribute=base/'absolute_attribute';attribute.mkdir()
a=Usd.Stage.CreateNew(str(attribute/'scene.usda'));UsdGeom.SetStageMetersPerUnit(a,1.0);UsdGeom.SetStageUpAxis(a,'Z')
prim=a.DefinePrim('/Shader','Shader')
texture=attribute/'texture.png';texture.write_bytes(b'original-resource')
prim.CreateAttribute('inputs:file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
a.GetRootLayer().Save();(attribute/'isaac_manifest.json').write_text(json.dumps(native))
try: import_static_scene(attribute,base/'reject_absolute_attribute',task='logistics_sorting')
except ValueError as exc: assert 'without rewriting bytes' in str(exc),str(exc)
else: raise AssertionError('absolute shader asset attribute accepted')
assert (base/'.reject_absolute_attribute.partial/import_error.json').is_file()
wrapped_source=base/'wrapped_source';wrapped_source.mkdir()
a=Usd.Stage.CreateNew(str(wrapped_source/'scene.usda'));UsdGeom.SetStageMetersPerUnit(a,1.0);UsdGeom.SetStageUpAxis(a,'Z')
a.GetRootLayer().subLayerPaths=['../common_hidden/fixtures.usda']
texture=wrapped_source/'texture.png';texture.write_bytes(b'original-resource')
shader=a.DefinePrim('/World/Shader','Shader')
asset=shader.CreateAttribute('inputs:file',Sdf.ValueTypeNames.Asset)
asset.Set(Sdf.AssetPath(str(texture)))
asset.SetCustomDataByKey('default',Sdf.AssetPath(str(texture)))
shader.CreateAttribute('inputs:roughness',Sdf.ValueTypeNames.Float).Set(.3)
a.GetRootLayer().Save();(wrapped_source/'isaac_manifest.json').write_text(json.dumps(native,indent=1))
original_wrapper_input=(wrapped_source/'scene.usda').read_bytes()
wrapped=base/'wrapped_export';wm=import_static_scene(wrapped_source,wrapped,task='logistics_sorting',relocate_assets=True)
assert wm['root_usd']=='static_assets.usda'
assert (wrapped_source/'scene.usda').read_bytes()==original_wrapper_input
remap=json.loads((wrapped/'asset_remaps.json').read_text())
assert len(remap['remaps'])==2 and remap['composed_fields_checked']>20
assert (wrapped/remap['original_root_usd']).read_bytes()==original_wrapper_input
wrapped_source.rename(base/'wrapped_source_unavailable')
assert validate_static_scene(wrapped)['valid'],validate_static_scene(wrapped)
# Rehash a deliberately changed wrapper: the independent composed-field
# comparison must still reject changed material physics/visual parameters.
from fede.eal.scenes.contracts import file_sha256,scene_content_hash
layer=Sdf.Layer.FindOrOpen(str(wrapped/wm['root_usd']))
bad=Usd.Stage.Open(layer)
bad.GetAttributeAtPath('/World/Shader.inputs:roughness').Set(.9);layer.Save()
remap['effective_root_sha256']=file_sha256(wrapped/wm['root_usd'])
(wrapped/'asset_remaps.json').write_text(json.dumps(remap))
wm['files'][wm['root_usd']]=file_sha256(wrapped/wm['root_usd'])
wm['files']['asset_remaps.json']=file_sha256(wrapped/'asset_remaps.json')
wm['scene_content_hash']=scene_content_hash(wm['files'])
(wrapped/'scene_manifest.json').write_text(json.dumps(wm))
assert verify_static_manifest_files(wm,wrapped)['status']=='passed'
assert not validate_static_scene(wrapped)['valid']
missing=base/'missing';missing.mkdir()
a=Usd.Stage.CreateNew(str(missing/'scene.usda'));a.GetRootLayer().subLayerPaths=['missing.usda'];a.GetRootLayer().Save()
(missing/'isaac_manifest.json').write_text(json.dumps(native))
try: import_static_scene(missing,base/'reject_missing',task='logistics_sorting')
except FileNotFoundError as exc: assert 'unresolved' in str(exc)
else: raise AssertionError('missing dependency accepted')
assert (base/'.reject_missing.partial/import_error.json').is_file()
print('original bytes, relocation without source, tamper, seed, overwrite, absolute and unresolved checks passed')
'''
    result = subprocess.run([str(sdk), "-c", script, str(tmp_path)], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT)),
        capture_output=True, text=True, check=False)
    (tmp_path / "static_import.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-3500:]
    assert "checks passed" in result.stdout
