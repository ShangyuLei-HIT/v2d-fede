"""Optional diagnostic timing must leave native journal bytes and calls intact."""
from types import SimpleNamespace

from fede.eal.native_diagnostics import install_native_diagnostics, current_wall_profile
from fede.eal.tote_native_journal import ToteNativeJournal


def backend():
    state={'ticks':0,'reads':0}
    station=SimpleNamespace()
    def read(): state['reads']+=1;return {'valid':True,'position_m':.2}
    station.state=read
    station.step=lambda dt:station.state()
    station.check_motion=lambda *args:station.state()
    robot=SimpleNamespace(get_applied_joint_efforts=lambda:[1.25,-.5])
    def step(**kwargs):state['ticks']+=1
    value=SimpleNamespace(world=SimpleNamespace(step=step),robot=robot,elevation_stations={'lift':station},
        _native_drive_targets=lambda:robot.get_applied_joint_efforts(),_balance_step=lambda:None,
        _observation=lambda:{'ticks':state['ticks']},_record_step_contacts=lambda *args:None)
    return value,state


def write(path, native):
    journal=ToteNativeJournal(path)
    journal.write('begin',0,0,requested={'hold_ticks':2},clipped={'hold_ticks':2})
    journal.write('applied',0,0,actual=native._native_drive_targets())
    for tick in (1,2):
        native.elevation_stations['lift'].check_motion([0,0,1],[0,0,0])
        native.elevation_stations['lift'].step(.001)
        native._balance_step();native._native_drive_targets();native.world.step(render=False)
        journal.write('step',0,tick,sim_time=tick*.001,dt=.001,contact_reports=[],contact_callback_count=1)
    journal.write('commit',0,2,post_sample_id='post',action_sha256='sha256:'+'a'*64)
    journal.close()


def test_diagnostic_timers_preserve_every_call_and_journal_byte(tmp_path):
    plain,plain_state=backend()
    write(tmp_path/'plain.jsonl',plain)
    measured,measured_state=backend()
    original_step=measured.world.step
    with install_native_diagnostics(measured) as profile:
        write(tmp_path/'measured.jsonl',measured)
        report=profile.report()
        assert report['fine_contacts'] is False
        assert report['regions']['world_step_including_contact_callbacks']['calls']==2
        assert report['regions']['lift:station_native_readback']['calls']==4
        assert report['regions']['SDK_applied_effort_readback']['calls']==3
        for name in ('journal_json_encode','journal_write','journal_flush'):
            assert report['regions'][name]['calls']==5
        assert report['regions']['journal_fsync_begin_apply_commit']['calls']==3
    assert current_wall_profile() is None and measured.world.step is original_step
    assert plain_state==measured_state=={'ticks':2,'reads':4}
    assert (tmp_path/'plain.jsonl').read_bytes()==(tmp_path/'measured.jsonl').read_bytes()


def test_fine_contact_timing_is_explicit_and_does_not_change_copied_facts(monkeypatch):
    import sys
    from fede.eal.tote_native_journal import copy_contact_report
    header=SimpleNamespace(stage_id=0,collider0=1,collider1=2,actor0=1,actor1=2,
        type='CONTACT_PERSISTS',contact_data_offset=0,num_contact_data=1,
        friction_anchors_data_offset=0,num_friction_anchors_data=0)
    data=[SimpleNamespace(position=[.0,-.0,1.],normal=[0.,0.,1.],impulse=[1.,2.,3.],separation=-.01)]
    # This helper only imports the path decoder; CPU fixtures supply equivalent paths.
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(PhysicsSchemaTools=SimpleNamespace(intToSdfPath=str)))
    native,_=backend()
    with install_native_diagnostics(native) as coarse:
        original=copy_contact_report([header],data)
        assert 'contact_vec3_copy' not in coarse.report()['regions']
    with install_native_diagnostics(native,fine_contacts=True) as fine:
        detailed=copy_contact_report([header],data)
        assert fine.report()['regions']['contact_vec3_copy']['calls']==3
        assert fine.report()['fine_contacts'] is True
    assert original==detailed
