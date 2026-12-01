from __future__ import annotations

from pathlib import Path

from fede.eal.skill_seed import load_skill_context, verify_seed_integrity


def test_official_aspire_seed_is_pinned_and_working_library_is_merged():
    manifest = verify_seed_integrity()
    context = load_skill_context(task="logistics_sorting", robot="g1_dex3")
    assert manifest["upstream_commit"] == "fa00f0ef2bc1d91d594b9aa502c22133c9f538f7"
    assert context["working_library_root"].endswith("configs/fede/skills/official_aspire/working")
    assert {row["skill_id"] for row in context["skills"]} == {
        "aspire.working.README", "aspire.working.grasp", "aspire.working.localize",
        "aspire.working.transport", "aspire.working.manipulation",
        "aspire.working.task-exploration", "aspire.working.navigation", "aspire.working.search",
        "aspire.working.mobile-grasp", "aspire.working.time-budget", "aspire.working.isaac-operations",
        "aspire.working.evosearch-iteration",
    }
    assert all(row["status"] == "working_imported_unverified" for row in context["skills"])
    assert all("FEDE Logistics Sorting Adaptation" in Path(row["source_path"]).read_text()
               for row in context["skills"])


def test_frozen_long_middle_section_is_readable_after_working_file_changes(tmp_path):
    import hashlib
    import pytest
    from fede.eal.skill_seed import read_frozen_skill, prompt_context
    body = '# Title\n' + 'intro\n' * 250 + '## Critical middle\nUse measured joint limits.\n' + 'tail\n' * 250
    sha = 'sha256:' + hashlib.sha256(body.encode()).hexdigest()
    context = {'skills': [{'skill_id': 'long', 'version': 7, 'skill_hash': sha,
                           'frozen_content': body, 'source_path': str(tmp_path/'absent.md')}]}
    result = read_frozen_skill(context, 'long', version=7, skill_hash=sha, section='Critical middle')
    assert 'Use measured joint limits.' in result['content']
    assert 'frozen_content' not in prompt_context(context)['skills'][0]
    assert not (tmp_path/'absent.md').exists()
    for kwargs in ({'version': 6}, {'skill_hash': 'sha256:wrong'}, {'start': 0}, {'section': '../file'}):
        with pytest.raises(ValueError): read_frozen_skill(context, 'long', **kwargs)
    context['skills'][0]['frozen_content'] += 'mutated'
    with pytest.raises(ValueError, match='hash'): read_frozen_skill(context, 'long')


def test_released_skill_full_definition_is_readable_but_not_expanded_in_default_prompt():
    import json
    from fede.eal.skill_seed import bind_released_skills,prompt_context,read_frozen_skill
    definition={'implementation':'prefix\n'+'context\n'*200+'critical middle rule\n'+'tail\n'*200}
    row={'skill_id':'released','version':3,'skill_hash':'sha256:registry_revision',
         'definition':definition,'retrieval_score':1.,'repair_strategy':definition['implementation']}
    frozen=bind_released_skills({'skills':[]},[row])
    bounded=prompt_context(frozen)['skills'][0]
    assert 'definition' not in bounded and 'frozen_content' not in bounded
    assert 'critical middle rule' not in json.dumps(bounded)
    full=read_frozen_skill(frozen,'released',version=3,skill_hash=row['skill_hash'])
    assert 'critical middle rule' in full['content']
    assert bounded['line_count']>0 and len(bounded['repair_strategy'])<=600
