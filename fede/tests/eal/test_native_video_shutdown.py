"""Kit fast-shutdown must not skip movie verification or hide failures."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import export_eal_native_videos as wrapper
from tools import render_recorded_native_capture_v3 as renderer


class FastClosingApp:
    """Mirror the installed SDK's immediate process-exit boundary."""
    def __init__(self, output, events):
        self.output, self.events = output, events

    def close(self, *, exit_code):
        self.events.append(('close', exit_code))
        self.saved = json.loads((self.output / 'provenance.json').read_text())
        raise SystemExit(exit_code)


def test_actual_movie_validation_and_report_precede_fast_close(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(renderer, 'render', lambda *args: events.append(('render',)))
    def verify(*args):
        events.append(('verify_movies',))
        return [{'verified': True}]
    monkeypatch.setattr(renderer, 'verify_movies', verify)
    app = FastClosingApp(tmp_path, events)
    with pytest.raises(SystemExit) as stopped:
        renderer.run_render_session(SimpleNamespace(output=tmp_path, preview_only=False),
            {}, [1, 2], None, {}, Path('/scene.usda'), app)
    assert stopped.value.code == 0
    assert events == [('render',), ('verify_movies',), ('close', 0)]
    assert app.saved['completed'] is True
    assert app.saved['render_and_encoder_finalization_completed'] is True
    assert app.saved['videos'] == [{'verified': True}]


@pytest.mark.parametrize('failed_phase', ['render', 'verify_movies'])
def test_render_or_decoder_error_survives_fast_shutdown(tmp_path, monkeypatch, failed_phase):
    events = []
    def fail(*args):
        events.append((failed_phase,))
        raise ValueError('real failure in ' + failed_phase)
    monkeypatch.setattr(renderer, 'render', fail if failed_phase == 'render' else lambda *args: events.append(('render',)))
    monkeypatch.setattr(renderer, 'verify_movies', fail if failed_phase == 'verify_movies' else lambda *args: pytest.fail('decoder reached after render failure'))
    app = FastClosingApp(tmp_path, events)
    with pytest.raises(SystemExit) as stopped:
        renderer.run_render_session(SimpleNamespace(output=tmp_path, preview_only=False),
            {}, [1, 2], None, {}, Path('/scene.usda'), app)
    assert stopped.value.code == 1 and events[-1] == ('close', 1)
    assert app.saved['completed'] is False
    assert app.saved['render_and_encoder_finalization_completed'] is (failed_phase == 'verify_movies')
    key = 'error' if failed_phase == 'render' else 'verification_error'
    assert app.saved[key] == 'ValueError: real failure in ' + failed_phase


def test_still_preview_does_not_claim_movie_verification(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(renderer, 'render', lambda *args: None)
    monkeypatch.setattr(renderer, 'verify_movies', lambda *args: pytest.fail('still preview encoded movies'))
    app = FastClosingApp(tmp_path, events)
    with pytest.raises(SystemExit) as stopped:
        renderer.run_render_session(SimpleNamespace(output=tmp_path, preview_only=True),
            {}, [1, 2], None, {}, Path('/scene.usda'), app)
    assert stopped.value.code == 0 and app.saved['completed'] is True
    assert 'videos' not in app.saved


@pytest.mark.parametrize('field,value', [
    ('completed', False),
    ('render_and_encoder_finalization_completed', False),
    ('new_physical_execution', True),
])
def test_wrapper_rejects_zero_exit_with_unfinished_or_wrong_kind_report(tmp_path, field, value):
    report = {'completed': True, 'render_and_encoder_finalization_completed': True,
              'new_physical_execution': False}
    report[field] = value
    path = tmp_path / 'provenance.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='did not complete'):
        wrapper.verified_movie_outputs(path, tmp_path)


def test_wrapper_requires_both_actual_movies_even_if_report_says_complete(tmp_path):
    report = {'completed': True, 'render_and_encoder_finalization_completed': True,
              'new_physical_execution': False, 'videos': []}
    path = tmp_path / 'provenance.json'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='omitted the two actual movies'):
        wrapper.verified_movie_outputs(path, tmp_path)
