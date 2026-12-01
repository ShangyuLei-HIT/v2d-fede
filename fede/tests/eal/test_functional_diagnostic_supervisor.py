"""CPU subprocesses exercise persistent evidence and no-replay semantics."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from tools.fede import start_functional_diagnostic as supervisor


@pytest.mark.parametrize("exit_code,summary,status", [(0, True, "driver_closed"),
    (0, False, "requires_review"), (7, True, "requires_review")])
def test_driver_exit_is_persisted_without_claiming_functional_success(tmp_path, exit_code, summary, status):
    output = tmp_path / "native_case"
    program = tmp_path / "fixture.py"
    program.write_text("from pathlib import Path\nimport sys\np=Path(sys.argv[1])\np.mkdir()\n" +
        ("(p/'summary.json').write_text('{}')\n" if summary else "") + f"raise SystemExit({exit_code})\n")
    control = tmp_path / "supervision"
    control.mkdir()
    intent = {"command": [sys.executable, str(program), str(output)], "cwd": str(tmp_path),
        "output": str(output), "bindings": {"fixture": supervisor.reference(program)}}
    supervisor.write_once(control / "intent.json", intent)
    result = supervisor.supervise(control)
    record = json.loads((control / "exit.json").read_text())
    assert record["status"] == status
    assert record["exit_code"] == exit_code
    assert record["automatic_replay"] is False
    assert record["functional_acceptance_passed"] is False
    assert result == (0 if status == "driver_closed" else 1)
    with pytest.raises(FileExistsError):
        supervisor.supervise(control)


def test_changed_program_is_never_launched(tmp_path):
    program = tmp_path / "fixture.py"
    program.write_text("raise AssertionError('must never run')")
    control = tmp_path / "supervision"
    control.mkdir()
    supervisor.write_once(control / "intent.json", {"bindings": {"program": supervisor.reference(program)}})
    program.write_text("raise AssertionError('changed')")
    with pytest.raises(ValueError, match="input changed"):
        supervisor.supervise(control)
    assert not (control / "child.json").exists()


def test_outputs_are_disposable_and_existing_root_is_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "ROOT", tmp_path)
    (tmp_path / "runs/test").mkdir(parents=True)
    with pytest.raises(ValueError, match="runs/test"):
        supervisor.temporary(tmp_path / "formal_case")
    output = tmp_path / "runs/test/existing"
    output.mkdir()
    marker = output / "irreplaceable"
    marker.write_text("retained")
    with pytest.raises(FileExistsError):
        supervisor.temporary(output)
    assert marker.read_text() == "retained"


def test_planning_readiness_waits_through_startup_race_with_frozen_client(tmp_path):
    calls, slept = [], []
    clock = SimpleNamespace(value=0.)
    def sleep(delay):
        clock.value += delay
        slept.append(delay)
    def run(command, **kwargs):
        calls.append((command, kwargs))
        ready = len(calls) == 2
        return SimpleNamespace(returncode=0 if ready else 2, stderr='', stdout=json.dumps(
            {'status':'ready','contract':{'provider_revision':'frozen'}} if ready else
            {'status':'not_ready','error_type':'ConnectionError'}))
    result = supervisor.wait_for_planning_service(tmp_path, run=run, clock=lambda:clock.value, sleep=sleep)
    assert result['contract']['provider_revision'] == 'frozen'
    assert result['attempts'] == 2 and slept == [1.]
    assert result['functional_acceptance_claimed'] is False
    assert calls[0][0][0] == str(tmp_path / '.venv/bin/python')
    assert calls[0][1]['env']['PYTHONPATH'].split(':')[0] == str(tmp_path / 'src')


def test_planning_identity_mismatch_is_not_retried_or_dispatched(tmp_path):
    calls = []
    def run(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=3, stderr='', stdout=json.dumps({'status':'contract_mismatch'}))
    with pytest.raises(ValueError, match='contract mismatch'):
        supervisor.wait_for_planning_service(tmp_path, run=run, sleep=lambda _:pytest.fail('must not retry'))
    assert len(calls) == 1


def test_planning_startup_timeout_does_not_launch_native_process(tmp_path):
    clock = SimpleNamespace(value=0.)
    def sleep(delay):
        clock.value += delay
    def run(*args, **kwargs):
        return SimpleNamespace(returncode=2, stderr='', stdout=json.dumps({'status':'not_ready'}))
    with pytest.raises(TimeoutError, match='no native launch attempted'):
        supervisor.wait_for_planning_service(tmp_path, timeout_s=2., run=run,
            clock=lambda:clock.value, sleep=sleep)
    assert not (tmp_path / 'child.json').exists()


@pytest.mark.parametrize('selection',[
    {},
    {'task':'logistics_sorting','robot':'pal_tiago_dual','scene_id':'logistics_sorting_s01'},
])
def test_workflow_selection_is_forwarded_and_source_plan_is_hash_bound_without_launch(tmp_path,monkeypatch,selection):
    monkeypatch.setattr(supervisor,'ROOT',tmp_path)
    campaign=tmp_path/'campaign';tree=campaign/'tree';driver=tree/'tools/fede/preflight_functional_workflow.py'
    driver.parent.mkdir(parents=True);driver.write_text('# CPU fixture; never executed\n')
    campaign.joinpath('execution_tree.json').write_text(json.dumps({'tree':str(tree),'copied_files':{}}))
    campaign.joinpath('execution_source_config.json').write_text('{}')
    campaign.joinpath('source_plan.json').write_text('{"original_matrix":72}\n')
    output=tmp_path/'runs/test/workflow';control=tmp_path/'runs/test/supervision'
    prepared=supervisor.prepare(campaign=campaign,output=output,supervision=control,workflow=True,**selection)
    intent=json.loads((prepared/'intent.json').read_text())
    expected=selection or {'task':'logistics_sorting','robot':'pal_tiago_dual','scene_id':'logistics_sorting_s01'}
    assert intent['workflow_selection']==expected
    for flag,key in [('--task','task'),('--robot','robot'),('--scene-id','scene_id')]:
        assert intent['command'][intent['command'].index(flag)+1]==expected[key]
    assert intent['bindings']['source_plan']==supervisor.reference(campaign/'source_plan.json')
    assert not output.exists() and not (control/'child.json').exists()
    assert intent['contributes_to_campaign_success'] is False


@pytest.mark.parametrize('selection', [
    {'task':'logistics_sorting','robot':'g1_dex3','scene_id':'logistics_sorting_s04'},
    {'task':'tote_exchange','robot':'pal_tiago_dual','scene_id':'tote_exchange_s01'},
    {'task':'logistics_sorting','robot':'pal_tiago_dual','scene_id':'logistics_sorting_s04'},
])
def test_wrong_workflow_scope_is_rejected_before_reading_campaign_or_creating_outputs(tmp_path, selection):
    with pytest.raises(ValueError, match='requires TIAGO Sorting s01'):
        supervisor.prepare(campaign=tmp_path/'absent_campaign', output=tmp_path/'absent_output',
            supervision=tmp_path/'absent_supervision', workflow=True, **selection)
    assert not (tmp_path/'absent_output').exists()
    assert not (tmp_path/'absent_supervision').exists()


def test_supervisor_rejects_wrong_scope_even_when_prepare_is_bypassed(tmp_path):
    control = tmp_path / 'control'
    control.mkdir()
    supervisor.write_once(control / 'intent.json', {'workflow': True,
        'workflow_selection': {'task': 'logistics_sorting', 'robot': 'g1_dex3',
            'scene_id': 'logistics_sorting_s04'}})
    with pytest.raises(ValueError, match='requires TIAGO Sorting s01'):
        supervisor.supervise(control)
    assert not (control / 'supervisor.json').exists()
    assert not (control / 'child.json').exists()


def test_workflow_does_not_accept_a_manually_supplied_program(tmp_path,monkeypatch):
    monkeypatch.setattr(supervisor,'ROOT',tmp_path)
    campaign=tmp_path/'campaign';tree=campaign/'tree';driver=tree/'tools/fede/preflight_functional_workflow.py'
    driver.parent.mkdir(parents=True);driver.write_text('# CPU fixture\n')
    campaign.joinpath('execution_tree.json').write_text(json.dumps({'tree':str(tree),'copied_files':{}}))
    with pytest.raises(ValueError,match='program override'):
        supervisor.prepare(campaign=campaign,output=tmp_path/'runs/test/workflow',
            supervision=tmp_path/'runs/test/control',workflow=True,program=tmp_path/'old_success.py')
    assert not (tmp_path/'runs/test/control').exists()
