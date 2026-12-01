"""Native diagnostics must not silently select a different physical scene."""
from pathlib import Path
import sys
import pytest
from tools.fede import preflight_functional_alignment as driver


def test_execute_rejects_omitted_scene_before_creating_an_intent(tmp_path):
    output = tmp_path/'diagnostic'
    with pytest.raises(ValueError, match='explicit scene_id'):
        driver.execute(tmp_path/'campaign', output, 'logistics_sorting',
                       'pal_tiago_dual', tmp_path/'program.py')
    assert not output.exists()


def test_execute_cli_rejects_omitted_scene_before_dispatch(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('an unspecified scene must never dispatch a native root')
    monkeypatch.setattr(driver, 'execute', forbidden)
    monkeypatch.setattr(sys, 'argv', ['preflight', '--campaign', str(tmp_path/'campaign'),
        '--output', str(tmp_path/'output'), '--task', 'logistics_sorting',
        '--robot', 'pal_tiago_dual', '--program', str(tmp_path/'program.py'), '--execute'])
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 2
    assert '--scene-id' in capsys.readouterr().err


def test_execute_cli_forwards_explicit_scene_without_defaulting(tmp_path, monkeypatch):
    calls = []
    def execute(*args):
        calls.append(args)
        return {'task':'logistics_sorting','robot':'pal_tiago_dual','model_calls':0,
                'status':'closed','driver_report':{},'root_seal':{}}
    monkeypatch.setattr(driver, 'execute', execute)
    monkeypatch.setattr(sys, 'argv', ['preflight', '--campaign', str(tmp_path/'campaign'),
        '--output', str(tmp_path/'output'), '--task', 'logistics_sorting',
        '--robot', 'pal_tiago_dual', '--program', str(tmp_path/'program.py'),
        '--scene-id', 'logistics_sorting_s04', '--execute'])
    driver.main()
    assert len(calls) == 1 and calls[0][-1] == 'logistics_sorting_s04'


def test_staging_cli_does_not_require_a_physical_scene(tmp_path, monkeypatch):
    calls = []
    def stage(*args):
        calls.append(args)
        return {'tree':'fixture','source_config':'fixture','copied_sources_hash':'fixture'}
    monkeypatch.setattr(driver, 'stage', stage)
    monkeypatch.setattr(sys, 'argv', ['preflight', '--stage-from', str(tmp_path/'parent'),
        '--output', str(tmp_path/'stage')])
    driver.main()
    assert len(calls) == 1
