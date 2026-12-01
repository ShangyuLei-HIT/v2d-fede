"""Author access geometry while keeping the frozen source inventory intact."""
import copy
import json
from pathlib import Path

import pytest
from scipy.spatial.transform import Rotation

from fede.eal.scenes.catalog import compilation_inputs
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.tote_access import prepare_common_access_spec, original_inventory_fingerprint
from fede.eal.scenes.tote_full_shelf import prepare_full_shelf_spec
from fede.eal.scenes.tote_lift import prepare_elevation_spec
from fede.eal.scenes.tote_service_layout import prepare_service_layout_spec, _clutter_identity


def before_service_layout(monkeypatch, *, long=True):
    seed=18050593391039235746 if long else 11093987241386104574
    spec=prepare_elevation_spec(sample_scene(seed=seed,profile='randomized',split='test'))
    if long:spec=prepare_full_shelf_spec(spec)
    with monkeypatch.context() as temporary:
        temporary.setattr('fede.eal.scenes.tote_service_layout.prepare_service_layout_spec',copy.deepcopy)
        return prepare_common_access_spec(spec)


@pytest.mark.parametrize('long',[False,True])
def test_service_layout_moves_real_tables_and_preserves_complete_inventory_and_clutter(monkeypatch,long):
    original=before_service_layout(monkeypatch,long=long);unchanged=copy.deepcopy(original)
    out=prepare_service_layout_spec(original);old=original['task_binding']['native_manifest'];new=out['task_binding']['native_manifest']
    assert original==unchanged and prepare_service_layout_spec(out)==out
    assert original_inventory_fingerprint(old)==original_inventory_fingerprint(new)
    assert _clutter_identity(original)==_clutter_identity(out)
    old_tables={f['id']:f for f in old['fixtures'] if f['id'] in {'DispatchTable','FullShelfDispatchTable'}}
    for fixture in new['fixtures']:
        if fixture['id'] in old_tables:
            expected=.10 if fixture['id']=='DispatchTable' else -.03
            assert fixture['position_xyz'][0]==old_tables[fixture['id']]['position_xyz'][0]
            assert fixture['position_xyz'][1]-old_tables[fixture['id']]['position_xyz'][1]==pytest.approx(expected)
    recipe=out['task_binding']['common_access_workstations']['service_layout_recipe']
    assert recipe['preset_matches_frozen_world'] and recipe['native_qualified'] is False
    assert len(recipe['service_reservations'])==(8 if long else 1)
    assert all(r['loaded_radius_with_stop_and_map_guard_m']==.845 for r in recipe['service_reservations'])
    if not long:
        table=next(c for c in out['task_binding']['common_access_workstations']['workstations'] if c['station_id']=='DispatchTable')
        region=new['regions'][new['task_spec']['goal']['destination_id']]
        delta=[region['center_xyz'][i]-table['center_xy_m'][i] for i in range(2)]+[0.]
        local=Rotation.from_euler('z',table['yaw_rad']).inv().apply(delta)
        assert local.tolist()==pytest.approx([0.,-.40,0.])
        assert region['placement_settle_offset_m']==0.


@pytest.mark.parametrize('tamper',['inventory','table_frame','clutter_asset','fixed_fixture'])
def test_preset_rejects_changed_geometry_or_inventory_instead_of_borrowing_old_evidence(monkeypatch,tamper):
    spec=before_service_layout(monkeypatch)
    n=spec['task_binding']['native_manifest'];assembly=spec['task_binding']['common_access_workstations']
    if tamper=='inventory':n['products'][0]['mass_kg']+=.01
    elif tamper=='table_frame':assembly['workstations'][0]['center_xy_m'][0]+=.01
    elif tamper=='clutter_asset':
        next(e for e in spec['entities'] if e['geometry'].get('simready_clutter'))['asset_sha256']='sha256:'+'a'*64
    else:next(f for f in n['fixtures'] if f['id'] not in {'DispatchTable','FullShelfDispatchTable'})['position_xyz'][0]+=.01
    with pytest.raises(ValueError,match='preset'):
        prepare_service_layout_spec(spec)


def test_recipe_is_a_frozen_compiler_input_and_contains_no_runtime_test_dependency():
    source,config=compilation_inputs()
    assert 'configs/eal/tote_service_layout_v1.json' in config
    path=Path(__file__).resolve().parents[2]/'configs/eal/tote_service_layout_v1.json'
    text=path.read_text();recipe=json.loads(text)
    assert len(recipe['presets_by_episode_seed'])==6
    assert 'runs/test' not in text and recipe['native_qualified'] is False
