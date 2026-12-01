"""CPU phase-graph fixtures check coverage, never hardware performance."""
from pathlib import Path
import pytest

from fede.eal.functional_alignment_acceptance import _Evidence,_native_root,file_hash
from fede.eal.native_timing_acceptance import verify_timing_coverage
from fede.eal.timing import TimingRecorder
from test_functional_alignment_acceptance import _root


def _events(directory,identity,stages):
    recorder=TimingRecorder(directory,context={'physical_episode_id':identity})
    for stage,count in stages.items():
        for _ in range(count):
            with recorder.measure(stage):pass
    recorder.close()
    return {'path':str(recorder.path),'sha256':file_hash(recorder.path)}


def _case(tmp_path):
    ref,root=_root(tmp_path,'physical')
    reader=_Evidence(tmp_path)
    return reader,_native_root(reader,ref),root['physical_episode_id'],Path(root['native_result_ref']['path']).parent/'timing'


def test_outer_recorder_complete_marker_does_not_prove_sdk_timing(tmp_path):
    reader,bundle,identity,_=_case(tmp_path)
    outer=tmp_path/'outer/timing'
    events=_events(outer,identity,{'native.worker_process':1})
    with pytest.raises(ValueError,match='actual SDK'):
        verify_timing_coverage(reader,[events],[bundle],outer_directories=[outer])


@pytest.mark.parametrize('missing',['native.physics.step','native.state.boundary',
    'native.recording.journal_write','native.finalization.archive'])
def test_sdk_must_cover_all_real_execution_phases(tmp_path,missing):
    reader,bundle,identity,directory=_case(tmp_path)
    stages={'native.physics.step':10,'native.state.boundary':1,
            'native.recording.journal_write':1,'native.finalization.archive':1}
    stages.pop(missing)
    with pytest.raises(ValueError,match='actual SDK'):
        verify_timing_coverage(reader,[_events(directory,identity,stages)],[bundle])


def test_root_context_and_owned_source_directory_cannot_be_rebound(tmp_path):
    reader,bundle,identity,directory=_case(tmp_path)
    stages={'native.physics.step':10,'native.state.boundary':1,
            'native.recording.journal_write':1,'native.finalization.archive':1}
    wrong=_events(directory,'another_physical_root',stages)
    with pytest.raises(ValueError,match='root differs'):
        verify_timing_coverage(reader,[wrong],[bundle])
    unrelated=_events(tmp_path/'old_qualification/timing',identity,stages)
    with pytest.raises(ValueError,match='unrelated or qualification'):
        verify_timing_coverage(reader,[unrelated],[bundle])


def test_sdk_counts_and_same_recorder_proof_are_required(tmp_path):
    reader,bundle,identity,directory=_case(tmp_path)
    small=_events(directory,identity,{'native.physics.step':1,'native.state.boundary':1,
        'native.recording.journal_write':1,'native.finalization.archive':1})
    with pytest.raises(ValueError,match='actual SDK'):
        verify_timing_coverage(reader,[small],[bundle])
    physics=_events(directory,identity,{'native.physics.step':10})
    other=_events(directory,identity,{'native.state.boundary':1,
        'native.recording.journal_write':1,'native.finalization.archive':1})
    with pytest.raises(ValueError,match='actual SDK'):
        verify_timing_coverage(reader,[physics,other],[bundle])


def test_complete_phase_graph_is_only_coverage_evidence(tmp_path):
    reader,bundle,identity,directory=_case(tmp_path)
    ref=_events(directory,identity,{'native.physics.step':10,'native.state.boundary':1,
        'native.recording.journal_write':1,'native.finalization.archive':1})
    assert verify_timing_coverage(reader,[ref],[bundle])['covered_physical_roots']==[identity]
