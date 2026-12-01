"""Shared fixture construction must preserve the frozen rack and all goods."""
import copy
import pytest
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.tote_lift import prepare_elevation_spec
from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec,full_shelf_binding_report
from fede.eal.scenes.tote_access import prepare_common_access_spec,original_inventory_fingerprint
from fede.eal.scenes.contracts import validate_scene_spec
from fede.eal.common_access_workstations import component_geometry,normalize_config

@pytest.mark.parametrize('long',[False,True])
def test_shared_access_fixture_has_grounded_components_preserves_all_original_inventory(long):
 s=prepare_elevation_spec(sample_scene(seed=20261025,profile='randomized',split='test'))
 if long:s=prepare_full_shelf_spec(s)
 original=copy.deepcopy(s);before=original_inventory_fingerprint(s['task_binding']['native_manifest']);out=prepare_common_access_spec(s);assert s==original;validate_scene_spec(out)
 n=out['task_binding']['native_manifest'];assembly=out['task_binding']['common_access_workstations'];assert original_inventory_fingerprint(n)==before;assert not assembly['native_access_verified']
 assert len(assembly['workstations'])==(6 if long else 3)
 for config in assembly['workstations']:
  parts=component_geometry(config);assert len(parts)==9
  assert min(p['center_xyz'][2]-p['dimensions_xyz'][2]/2+config['top_z_m']/2 for p in parts)==pytest.approx(0.)
  assert config['top_thickness_m']==.05
  if config['kind']=='reserve_pedestal':assert config['yaw_rad']==0. and config['dimensions_xy_m']==[.64,.44]
 assert prepare_common_access_spec(out)==out
 actors=[row for name in ('bins','products','inventory_products') for row in n.get(name,[])]
 assert n['physical_mapping']=={row['id']:row['prim_path'] for row in actors}
 assert len(set(n['physical_mapping'].values()))==len(actors)
 bins={b['id']:b for b in n['bins']}
 destinations={t['destination_id']:t['old_bin_id'] for t in n['task_spec']['goal'].get('targets',[])}
 destinations['old_tote_destination']=n['task_spec']['goal']['old_bin_id']
 for region_id,tote_id in destinations.items():
  region=n['regions'][region_id]
  assert region['center_xyz'][2]==pytest.approx(.60+bins[tote_id]['half_extents_xyz'][2])
  assert region['placement_settle_offset_m']==0.
  bound=next(e for e in out['entities'] if e['entity_id']==region_id)
  assert bound['position']==region['center_xyz']
  assert bound['position'] is not region['center_xyz']
 if long:assert full_shelf_binding_report(n)['valid']
 else:
  # Both actual supports share one declared legacy support ancestor, so all
  # three allowed replacements can retain the native spare_stack identity.
  reserve=n['regions']['spare_stack'];assert reserve['support_prim_path']=='/World/Fixtures/AccessReserve'
  assert len(reserve['physical_support_prim_paths'])==2
  bins={b['id']:b for b in n['bins']};a,b,c=[bins[f'spare_tote_{i:02d}']['position_xyz'] for i in range(1,4)]
  assert a[:2]==b[:2] and a[:2]!=c[:2] and a[2]==c[2]<b[2]
  assert n['task_spec']['goal']['reserve_id']=='spare_stack' and len(n['task_spec']['goal']['spare_bin_ids'])==3

@pytest.mark.parametrize('field,value',[('top_z_m',.03),('top_z_m',float('nan')),('leg_inset_xy_m',[.01,.1]),('dimensions_xy_m',[.1,.1]),('root_prim_path','/World/Fixtures/../Robot'),('physics_material_prim_path','missing'),('contact_offset_m',0.),('rest_offset_m',.003)])
def test_common_fixture_rejects_unsupported_geometry_or_contact_binding(field,value):
 config={'station_id':'Reserve','root_prim_path':'/World/Fixtures/AccessReserve/Reserve','kind':'reserve_pedestal','center_xy_m':[0.,0.],'dimensions_xy_m':[.64,.44],'top_z_m':.25};config[field]=value
 with pytest.raises(ValueError):normalize_config(config)
