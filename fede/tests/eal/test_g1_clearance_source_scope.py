"""CPU source provenance contracts; no simulator or native success is claimed."""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import fede.eal.native_source_acceptance as sources
from fede.eal import functional_alignment_acceptance as acceptance


CLEARANCE_SOURCE = 'src/fede/eal/g1_clearance_rest_v2.py'
CLEARANCE_PROTOCOL = 'loaded_tote_tools_clearance_v2'
G1_TOTE_CASE = 'tote_exchange/g1_dex3'
UNRELATED_CASES = (
    'logistics_sorting/g1_dex3',
    'logistics_sorting/pal_tiago_dual',
    'tote_exchange/pal_tiago_dual',
)
EXISTING_PROTOCOLS = ('legacy', 'native_rest_preparation_v1', 'loaded_tote_tools_v1')
API = SimpleNamespace(RequiresReview=ValueError)


@pytest.mark.parametrize('protocol', (*EXISTING_PROTOCOLS, CLEARANCE_PROTOCOL))
def test_g1_clearance_source_is_required_by_g1_tote_and_campaign_union(protocol):
    assert CLEARANCE_SOURCE in sources.G1_TOTE_SOURCES
    assert CLEARANCE_SOURCE in sources.additional_action_sources(G1_TOTE_CASE, protocol=protocol)
    assert CLEARANCE_SOURCE in acceptance.native_action_sources_for_case(G1_TOTE_CASE, protocol=protocol)
    required = acceptance.required_sources_for_case(G1_TOTE_CASE, protocol=protocol)
    assert CLEARANCE_SOURCE in required
    assert acceptance.COMMON_REQUIRED_SOURCES <= required
    assert {sources.HELPER_SOURCE, sources.TOTE_GUIDE} <= required
    assert CLEARANCE_SOURCE in sources.all_additional_action_sources()
    assert CLEARANCE_SOURCE in acceptance.NATIVE_ACTION_SOURCES
    assert CLEARANCE_SOURCE in acceptance.REQUIRED_SOURCES


@pytest.mark.parametrize('case', UNRELATED_CASES)
@pytest.mark.parametrize('protocol', EXISTING_PROTOCOLS)
def test_g1_clearance_source_does_not_expand_unrelated_cases(case, protocol):
    assert CLEARANCE_SOURCE not in sources.additional_action_sources(case, protocol=protocol)
    assert CLEARANCE_SOURCE not in acceptance.native_action_sources_for_case(case, protocol=protocol)
    assert CLEARANCE_SOURCE not in acceptance.required_sources_for_case(case, protocol=protocol)


@pytest.mark.parametrize('case', UNRELATED_CASES)
def test_clearance_protocol_rejects_non_g1_tote_cases(case):
    with pytest.raises(ValueError, match='G1 Tote'):
        sources.additional_action_sources(case, protocol=CLEARANCE_PROTOCOL)
    with pytest.raises(ValueError, match='G1 Tote'):
        acceptance.native_action_sources_for_case(case, protocol=CLEARANCE_PROTOCOL)
    with pytest.raises(ValueError, match='G1 Tote'):
        acceptance.required_sources_for_case(case, protocol=CLEARANCE_PROTOCOL)


@pytest.fixture
def g1_worker_source_packet():
    """Hash small source bytes using the actual Agent/worker digest formats."""
    names = sources.native_action_sources_for_case(G1_TOTE_CASE, (), protocol=CLEARANCE_PROTOCOL)
    assert CLEARANCE_SOURCE in names
    snapshot, worker_sources = {'files': {}}, {}
    for name in names:
        content = ('# CPU provenance bytes for ' + name + '\n').encode('utf-8')
        digest = hashlib.sha256(content).hexdigest()
        snapshot['files'][name] = {'sha256': 'sha256:' + digest}
        worker_sources[name] = digest
    return names, snapshot, worker_sources


@pytest.mark.parametrize('layout', ('named', 'attached_agent'))
def test_g1_worker_source_contract_accepts_matching_real_bytes(g1_worker_source_packet, layout):
    names, snapshot, worker_sources = g1_worker_source_packet
    if layout == 'attached_agent':
        worker_sources = {
            'attached_agent/' + digest + Path(name).suffix: digest
            for name, digest in worker_sources.items()
        }
    sources.worker_source_contract(worker_sources, snapshot, names, API)


@pytest.mark.parametrize('fault', ('missing_worker', 'changed_worker', 'missing_agent', 'changed_agent'))
def test_g1_worker_source_contract_rejects_missing_or_changed_clearance_source(g1_worker_source_packet, fault):
    names, snapshot, worker_sources = g1_worker_source_packet
    changed = hashlib.sha256(b'# changed CPU clearance controller bytes\n').hexdigest()
    assert changed != worker_sources[CLEARANCE_SOURCE]
    if fault == 'missing_worker':
        worker_sources.pop(CLEARANCE_SOURCE)
    elif fault == 'changed_worker':
        worker_sources[CLEARANCE_SOURCE] = changed
    elif fault == 'missing_agent':
        snapshot['files'].pop(CLEARANCE_SOURCE)
    else:
        snapshot['files'][CLEARANCE_SOURCE]['sha256'] = 'sha256:' + changed
    with pytest.raises(ValueError, match='g1_clearance_rest_v2[.]py'):
        sources.worker_source_contract(worker_sources, snapshot, names, API)


def test_changed_named_clearance_source_cannot_fall_back_to_matching_attached_source(g1_worker_source_packet):
    names, snapshot, worker_sources = g1_worker_source_packet
    original = worker_sources[CLEARANCE_SOURCE]
    worker_sources['attached_agent/' + original + '.py'] = original
    worker_sources[CLEARANCE_SOURCE] = hashlib.sha256(b'# changed named worker source\n').hexdigest()
    with pytest.raises(ValueError, match='g1_clearance_rest_v2[.]py'):
        sources.worker_source_contract(worker_sources, snapshot, names, API)
