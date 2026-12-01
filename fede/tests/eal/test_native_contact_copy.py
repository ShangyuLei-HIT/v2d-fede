"""Full-contact copy preserves facts, precision, and per-episode path identity."""
import json
import sys
from types import SimpleNamespace

import pytest

from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.tote_native_journal import _copy_vec3, copy_contact_report


def test_cached_paths_and_vector_slices_preserve_exact_full_contact_json(monkeypatch):
    calls=[]
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(PhysicsSchemaTools=SimpleNamespace(
        intToSdfPath=lambda value:calls.append(value) or '/World/'+str(value))))
    backend=IsaacToteBackend.__new__(IsaacToteBackend)
    header=SimpleNamespace(type='ContactEventType.CONTACT_PERSIST',stage_id=7,actor0=1,actor1=2,collider0=1,collider1=3,
        contact_data_offset=0,num_contact_data=1,friction_anchors_data_offset=0,num_friction_anchors_data=1)
    point=SimpleNamespace(position=[.123456789,-0.,1.],normal=[0.,0.,1.],impulse=[.000002,3.,0.],separation=-.00001)
    anchor=SimpleNamespace(position=[.1,.2,.3],impulse=[-0.,0.,.2])
    expected=[{'type':str(header.type),'collider0':'/World/1','collider1':'/World/3','actor0':'/World/1','actor1':'/World/2',
        'points':[{'position_m':list(point.position),'normal':list(point.normal),'impulse_Ns':list(point.impulse),'separation_m':point.separation}],
        'friction_anchors':[{'position_m':list(anchor.position),'impulse_Ns':list(anchor.impulse)}]}]
    actual=copy_contact_report([header],[point],[anchor],backend._decode_contact_path)
    assert json.dumps(actual,sort_keys=True)==json.dumps(expected,sort_keys=True)
    assert calls==[1,3,2]
    copy_contact_report([header],[point],[anchor],backend._decode_contact_path)
    assert calls==[1,3,2]
    backend._decode_contact_path(1,8)
    assert calls==[1,3,2,1]  # Encoded IDs are not reused across stages.
    backend._contact_path_cache={}
    backend._decode_contact_path(1,7)
    assert calls==[1,3,2,1,1]  # Episode/reset invalidation forces fresh decoding.
    point.position[0]=999.
    assert actual[0]['points'][0]['position_m'][0]==.123456789


@pytest.mark.parametrize('value',[[],[1.,2.],[1.,2.,3.,4.]])
def test_malformed_contact_vector_is_not_silently_truncated(value):
    with pytest.raises(ValueError,match='three'):_copy_vec3(value)
