"""CPU lifecycle contracts. Fixture receipts are not physical acceptance evidence."""
import copy
import json
from pathlib import Path
import pytest
from fede.eal.full_workflow import SharedSkillLibrary,Coordinator,RobotExecutionEngine
from fede.rsi.round_archive import digest


def ref(path): return {'path':str(path.resolve()),'sha256':digest(path.read_bytes())}


def setup_library(tmp_path):
    library=SharedSkillLibrary(tmp_path/'library',archive=tmp_path/'archive')
    registry=library.native_registry
    evidence=tmp_path/'cpu_fixture.json'
    evidence.write_text(json.dumps({'kind':'CPU fixture, not physical evidence'}))
    definition={'kind':'debug','scope':{},'implementation':'try alternate measured stance',
                'preconditions':['blocked route'],'postconditions':['route verified'],
                'failure_exits':['no safe route'],'source_examples':['CPU example'],
                'counterexamples':['CPU counterexample']}
    row=registry.register('stance',definition,evidence_refs=[ref(evidence)])
    registry._event('stance',{'event':'CPU fixture setup','version':1,'status':'verified_in_scope'})
    registry.transition('stance',1,'released',reason='CPU fixture setup',evidence_refs=[ref(evidence)])
    owner=Coordinator(tmp_path/'workflow',library=library,engine=RobotExecutionEngine(tmp_path/'engine'),agent_profile='offline_data_engine')
    return owner,row,evidence


def make_seal(tmp_path,rows,split='dev'):
    path=tmp_path/(split+'_seal.json')
    path.write_text(json.dumps({'split':split,'all_primary_evaluations_closed':True,'results':rows}))
    return ref(path)


def test_maintenance_preserves_frozen_snapshot_and_retires_wrong_version(tmp_path):
    owner,skill,evidence=setup_library(tmp_path)
    frozen=owner.library.retrieve(task_id='task')
    report={'skill_id':'stance','version':1,'skill_hash':skill['skill_hash'],'rating':'wrong',
            'evidence':['CPU blocked endpoint'],'counterexample':'CPU narrow aisle','suggested_change':'check full path'}
    rows=[{'task_id':'task','native_result_ref':ref(evidence),'comparison_result_ref':ref(evidence),'skill_usage_reports':[report]}]
    seal=make_seal(tmp_path,rows)
    result=owner.maintain_skills(rows,seal_ref=seal)
    assert result[0]['status']=='retired'
    assert owner.library.retrieve(task_id='task')==[]
    assert frozen[0]['skill_id']=='stance' and frozen[0]['version']==1
    assert owner.library.native_registry._events('stance')[-2]['event']=='usage'
    assert not hasattr(owner.library.read_only(),'retire')
    with pytest.raises(ValueError,match='exact sealed'):
        owner.maintain_skills([{**rows[0],'task_id':'tampered'}],seal_ref=seal)


def test_useful_evidence_does_not_clone_skill_and_formal_evidence_is_refused(tmp_path):
    owner,skill,evidence=setup_library(tmp_path)
    report={'skill_id':'stance','version':1,'skill_hash':skill['skill_hash'],'rating':'useful','evidence':['CPU path improvement']}
    rows=[{'task_id':'task','native_result_ref':ref(evidence),'comparison_result_ref':ref(evidence),'skill_usage_reports':[report]}]
    owner.maintain_skills(rows,seal_ref=make_seal(tmp_path,rows))
    assert len(list((owner.library.native_registry.root/'stance/versions').glob('*.json')))==1
    with pytest.raises(ValueError,match='formal evidence'):
        owner.maintain_skills(rows,seal_ref=make_seal(tmp_path,rows,'test'))


def test_existing_skill_revision_has_parent_and_only_verified_revisions_release(tmp_path):
    owner,first,evidence=setup_library(tmp_path)
    definition={'kind':'debug','scope':{},'failure_signature':'narrow aisle',
                'when_to_apply':'blocked route and measured clearance',
                'repair_strategy':'check every waypoint and choose a different aisle',
                'counterexamples':['CPU narrow aisle']}
    second=owner.library.propose('stance',definition,parent_version=1,evidence_refs=[ref(evidence)],source_task='task',source_candidate='repair')
    assert second['parent_version']==1 and second['parent_skill_hash']==first['skill_hash']
    with pytest.raises(ValueError,match='unverified'):
        owner.library.release('stance',2,reason='must not publish unverified',evidence_refs=[ref(evidence)])
    # Establish the second fixture release without treating this CPU setup as
    # independent physical verification. Production still uses registry.verify.
    registry=owner.library.native_registry
    registry._event('stance',{'event':'CPU fixture setup','version':2,'status':'verified_in_scope'})
    owner.library.release('stance',2,reason='CPU fixture setup',evidence_refs=[ref(evidence)])
    assert owner.library.retrieve(task_id='task')[0]['version']==2
    owner.library.rollback('stance',1,reason='CPU regression fixture',evidence_refs=[ref(evidence)])
    assert owner.library.retrieve(task_id='task')[0]['version']==1


def test_multiple_tasks_revise_one_frozen_parent_once_and_keep_all_feedback(tmp_path,monkeypatch):
    owner,skill,evidence=setup_library(tmp_path)
    reports=[{'skill_id':'stance','version':1,'skill_hash':skill['skill_hash'],'rating':rating,
              'evidence':[f'CPU evidence {index}'],'counterexample':f'aisle {index}'}
             for index,rating in enumerate(['misleading','wrong','useful'])]
    rows=[{'task_id':f'task{index}','native_result_ref':ref(evidence),'comparison_result_ref':ref(evidence),
           'skill_usage_reports':[report]} for index,report in enumerate(reports)]
    calls=[]
    def revise(**kwargs):
        calls.append(kwargs)
        return {**skill['definition'],'implementation':'check all measured route clearances'}
    admissions=[]
    monkeypatch.setattr(owner,'_admit_skill_proposals',lambda rows,**kw: admissions.append(rows) or [])
    result=owner.maintain_skills(rows,seal_ref=make_seal(tmp_path,rows),revise=revise)
    assert len(calls)==len(admissions)==1
    assert len(calls[0]['report']['usage_reports'])==3
    assert calls[0]['report']['rating']=='wrong'
    assert result[0]['usage_count']==3
    assert owner.library.native_registry.get('stance',1)['status']=='retired'
