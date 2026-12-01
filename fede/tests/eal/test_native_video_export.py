"""Presentation adapters retain measured facts; CPU fixtures certify no physics."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.native_visual_capture import SparseNativeVisualCapture, recording_profile, sorting_visual_pose_sample
from fede.eal.native_video_export import NativeVideoUnavailable, file_hash, prepare_native_video_source
from fede.eal.native_history_stream import STREAMING, COMPRESSED, COMPACT, ALL_COMPRESSED
from fede.eal.recorder import BundleRecorder
from test_sorting_streaming_history import seal


class CountedPhysics:
    def __init__(self):
        self.reads = 0

    def get_link_transforms(self):
        self.reads += 1
        return np.asarray([[[0., 0., 1., 0., 0., 0., 1.]]])


def test_sparse_capture_reads_once_and_preserves_same_clock_causal_boundaries():
    physics = CountedPhysics()
    articulation = SimpleNamespace(_articulation_view=SimpleNamespace(body_names=['base'], _physics_view=physics))
    capture = SparseNativeVisualCapture(.04)
    count = []
    def objects():
        count.append(1)
        return {'parcel': {'prim_paths': ['/World/Parcels/p/core'],
            'world_transforms_xyzw': [[1., 0., 0., 0., 0., 0., 1.]]}}
    first = capture.capture(10., articulation, objects)
    assert capture.capture(10., articulation, objects) == first
    for i in range(1, 40):
        assert capture.capture(10. + i / 1000., articulation, objects) == {'native_visual_pose_capture': False}
    assert physics.reads == len(count) == 1
    assert capture.capture(10.04, articulation, objects)['native_visual_pose_capture']
    assert physics.reads == len(count) == 2
    with pytest.raises(ValueError, match='backwards'):
        capture.capture(9., articulation, objects)


def test_default_capture_disabled_without_sdk_reads(monkeypatch):
    monkeypatch.delenv('FEDE_NATIVE_VISUAL_POSE_PERIOD_S', raising=False)
    native = SimpleNamespace()
    assert sorting_visual_pose_sample(native, 0.) == {}
    assert native._eal_visual_capture is None
    profile = recording_profile()
    assert profile['period_s'] is None and profile['source_sha256'].startswith('sha256:')


@pytest.mark.parametrize('period', [True, -1., 0., .019, float('inf'), float('nan'), '0.04'])
def test_bad_recording_profile_rejected(period):
    with pytest.raises(ValueError):
        recording_profile(period)


def visual(index):
    return {'native_visual_pose_capture': True, 'native_visual_pose_schema': 'fede.eal.native_visual_pose.v1',
        'native_visual_pose_period_s': .04, 'physics_valid': True, 'robot_upright': True,
        'robot_link_names': ['base'], 'robot_link_transforms_xyzw': [[index / 100., 0., 1., 0., 0., 0., 1.]],
        'objects': {'parcel': {'position': [1., 0., 0.], 'quaternion_wxyz': [1., 0., 0., 0.]}},
        'parcel_native_body_poses': {'parcel': {'prim_paths': ['/World/Parcels/p/core', '/World/Parcels/p/flap'],
            'world_transforms_xyzw': [[1., 0., 0., 0., 0., 0., 1.], [1., index / 10., 0., 0., 0., 0., 1.]]}}}


def setup_source(tmp_path, *, profile=ALL_COMPRESSED, modifier=None, success=True):
    scene = tmp_path / 'scene'
    scene.mkdir()
    stage = scene / 'scene.usda'
    stage.write_text('#usda 1.0\n')
    manifest = {'stage_file': 'scene.usda', 'robot': {'prim_path': '/World/Robot',
        'pelvis_prim': '/World/Robot/base', 'torso_prim': '/World/Robot/base',
        'camera_prim': '/World/Robot/base/Camera', 'rigid_body_prims': ['/World/Robot/base']},
        'objects': {'parcel': {'prim_path': '/World/Parcels/p/core', 'visual_root': '/World/Parcels/p',
                              'rigid_body_prims': ['/World/Parcels/p/core', '/World/Parcels/p/flap']}}}
    path = scene / 'isaac_manifest.json'
    path.write_text(json.dumps(manifest))
    rows = [{'sample_id': f's{index}', 'physics_tick': 100 + index, 'sim_time': 10. + index * .04,
             'world_fact': {'physics': visual(index)}, 'robot_observable': {}} for index in range(3)]
    if modifier:
        modifier(rows)
    result = {'status': 'valid', 'task_success': success, 'attempt_id': 'fixture', 'observations': rows,
              'capability': {'stage_sha256': file_hash(stage)}, 'actions': [], 'events': [], 'native_edges': [],
              'media_delivery': [], 'evaluator_ego_visibility': []}
    attempt = seal(result, tmp_path / 'bundle', profile=profile)
    return attempt, path, rows


@pytest.mark.parametrize('profile', [STREAMING, COMPRESSED, COMPACT, ALL_COMPRESSED])
def test_compressed_adapter_preserves_each_articulated_body_and_feeds_existing_renderer(tmp_path, profile):
    attempt, manifest, original = setup_source(tmp_path, profile=profile)
    before = (attempt / 'FINALIZED').read_bytes()
    output = tmp_path / 'export'
    report = prepare_native_video_source(attempt, manifest, output)
    assert report['all_active_object_bodies_verified'] and report['visual_rows'] == 3
    assert report['new_native_physical_actions'] == 0 and not report['task_recertified']
    rows = [json.loads(line) for line in (output / 'physics.jsonl').read_text().splitlines()]
    assert rows[2]['parcel_native_body_poses']['parcel']['world_transforms_xyzw'][1][1] == .2
    assert before == (attempt / 'FINALIZED').read_bytes()
    assert rows[2]['robot_link_transforms_xyzw'] == original[2]['world_fact']['physics']['robot_link_transforms_xyzw']
    from tools.render_recorded_native_capture_v3 import read_capture
    args = SimpleNamespace(capture=output, fps=25, end=None, start=None)
    rendered, stamps, receipt = read_capture(args, json.loads((output / 'provenance.json').read_text()), True)
    assert len(rendered) == 3 and receipt['actual_parcel_body_stream']
    assert np.allclose(stamps, [10., 10.04, 10.08])
    with pytest.raises(FileExistsError):
        prepare_native_video_source(attempt, manifest, output)


def test_legacy_missing_native_bodies_fails_without_fake_fk_or_output(tmp_path):
    def remove(rows):
        for row in rows:
            row['world_fact']['physics'].pop('native_visual_pose_capture')
    attempt, manifest, _ = setup_source(tmp_path, modifier=remove)
    with pytest.raises(NativeVideoUnavailable, match='no measured'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')
    assert not (tmp_path / 'export').exists()


def test_missing_articulated_flap_rejected_instead_of_substituting_core_pose(tmp_path):
    def remove(rows):
        rows[1]['world_fact']['physics']['parcel_native_body_poses']['parcel']['prim_paths'].pop()
        rows[1]['world_fact']['physics']['parcel_native_body_poses']['parcel']['world_transforms_xyzw'].pop()
    attempt, manifest, _ = setup_source(tmp_path, modifier=remove)
    with pytest.raises(ValueError, match='lacks a rigid body'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')
    assert not (tmp_path / 'export/provenance.json').exists()


def test_source_tamper_and_mismatched_stage_cannot_be_exported(tmp_path):
    attempt, manifest, _ = setup_source(tmp_path)
    (manifest.parent / 'scene.usda').write_text('#changed stage\n')
    with pytest.raises(ValueError, match='stage differs'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')
    (attempt / 'execution_result.json').write_text('{}')
    with pytest.raises(Exception, match='digest mismatch'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')


def test_failed_source_cannot_be_promoted_by_video_adapter(tmp_path):
    attempt, manifest, _ = setup_source(tmp_path, success=False)
    with pytest.raises(NativeVideoUnavailable, match='successful valid source'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')


def test_tote_sealed_adapter_restores_only_measured_fixed_runtime_camera(tmp_path):
    scene = tmp_path / 'scene'
    scene.mkdir()
    stage = scene / 'scene.usda'
    stage.write_text('#usda 1.0\n')
    manifest = scene / 'manifest.json'
    manifest.write_text(json.dumps({'bins': [{'id': 'tote', 'prim_path': '/World/Totes/old'}], 'products': []}))
    rows = []
    for i in range(3):
        world = visual(i)
        world.pop('objects')
        world.pop('robot_upright')
        world.update(robot_fallen=False, robot_link_paths=['/World/Robot/base'],
            native_visual_base_prim='/World/Robot/base', inventory_products={},
            tote_exchange={'bins': {'tote': {'position': [1., 0., 0.], 'quaternion_xyzw': [0., 0., 0., 1.]}}, 'products': {}},
            native_visual_camera={'prim_path': '/World/Robot/base/EalEgo', 'mount_prim_path': '/World/Robot/base',
                'mount_local_matrix': np.eye(4).tolist(), 'focal_length_mm': 18.,
                'horizontal_aperture_mm': 20.955, 'vertical_aperture_mm': 15.71625},
            parcel_native_body_poses={'tote': {'prim_paths': ['/World/Totes/old'],
                'world_transforms_xyzw': [[1., 0., 0., 0., 0., 0., 1.]]}})
        rows.append({'sample_id': f's{i}', 'physics_tick': 100 + i * 5, 'sim_time': 5. + i * .05,
                     'world_fact': world, 'robot_observable': {}})
    recorder = BundleRecorder(tmp_path / 'bundles', 'attempt')
    recorder.append_jsonl_batch('observations.jsonl', rows)
    recorder.write_json('execution_result.json', {'status': 'valid', 'task_success': True,
        'capability': {'stage_sha256': file_hash(stage)}}, validate=False)
    recorder.seal()
    report = prepare_native_video_source(recorder.final_path, manifest, tmp_path / 'export')
    assert report['source_task'] == 'tote_exchange'
    layer = (tmp_path / 'export/initialization.usda').read_text()
    assert 'def Camera "EalEgo"' in layer and 'xformOp:transform' in layer
    source = json.loads((tmp_path / 'export/provenance.json').read_text())
    assert source['native_manifest']['robot']['camera_prim'] == '/World/Robot/base/EalEgo'


def test_export_verifies_referenced_assets_against_the_sealed_episode(tmp_path):
    import shutil
    attempt, manifest, _ = setup_source(tmp_path)
    source_asset = manifest.parent / 'referenced.usda'
    source_asset.write_text('#usda 1.0\n')
    episode = BundleRecorder(tmp_path / 'episodes', 'episode')
    shutil.copytree(attempt, episode.path / 'attempt')
    episode.write_json('scene_manifest.json', {'files': {manifest.name: file_hash(manifest)}}, validate=False)
    episode.write_json('scene_dependencies.json', {'root': str(manifest.parent),
        'files': {source_asset.name: file_hash(source_asset), manifest.name: file_hash(manifest),
                  'scene.usda': file_hash(manifest.parent / 'scene.usda')}}, validate=False)
    episode.seal()
    receipt = prepare_native_video_source(episode.final_path / 'attempt', manifest, tmp_path / 'export')
    assert receipt['scene_dependency_validation']['status'] == 'verified'
    source_asset.write_text('#changed referenced shape\n')
    with pytest.raises(ValueError, match='dependency changed'):
        prepare_native_video_source(episode.final_path / 'attempt', manifest, tmp_path / 'export_changed')
    assert not (tmp_path / 'export_changed').exists()


def test_original_physical_boundaries_use_nearest_real_visual_states_without_trimming(tmp_path):
    def add_boundaries(rows):
        first, last = deepcopy(rows[0]), deepcopy(rows[-1])
        first.update(sample_id='head', physics_tick=99, sim_time=9.98)
        last.update(sample_id='tail', physics_tick=103, sim_time=10.10)
        first['world_fact']['physics']['native_visual_pose_capture'] = False
        last['world_fact']['physics']['native_visual_pose_capture'] = False
        rows.insert(0, first)
        rows.append(last)
    attempt, manifest, _ = setup_source(tmp_path, modifier=add_boundaries)
    output = tmp_path / 'export'
    receipt = prepare_native_video_source(attempt, manifest, output)
    from tools.render_recorded_native_capture_v3 import read_capture
    frames, stamps, report = read_capture(SimpleNamespace(capture=output, fps=25, end=None, start=None),
        json.loads((output / 'provenance.json').read_text()), True)
    assert np.allclose(stamps, [9.98, 10.02, 10.06, 10.10])
    assert report['source_start'] == 9.98 and report['source_end'] == 10.10
    assert report['full_native_source_start'] == 9.98 and report['full_native_source_end'] == 10.10
    assert receipt['visual_head_gap_s'] > 0 and receipt['visual_tail_gap_s'] > 0
    assert all(frame['time'] in {10., 10.04, 10.08} for frame in frames)
    assert report['maximum_selected_time_error_s'] <= .021


def test_absent_due_visual_sample_cannot_be_hidden_by_permissive_gap_tolerance(tmp_path):
    def remove_due_sample(rows):
        rows[1]['world_fact']['physics']['native_visual_pose_capture'] = False
    attempt, manifest, _ = setup_source(tmp_path, modifier=remove_due_sample)
    with pytest.raises(ValueError, match='due native visual sample is absent'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export')


def test_sealed_valid_failed_recording_allowed_with_bound_failure_verdict(tmp_path):
    attempt, manifest, _ = setup_source(tmp_path, success=False)
    output = tmp_path / 'formal_failed_recording'
    receipt = prepare_native_video_source(attempt, manifest, output, allow_failed_recording=True)
    assert receipt['source_task_success'] is False and receipt['failed_recording_eligible'] is True
    source = json.loads((output / 'provenance.json').read_text())
    result = json.loads((output / 'result.json').read_text())
    from tools.render_recorded_native_capture_v3 import failed_recording_eligible, label_failed_frame, read_capture
    assert failed_recording_eligible(source, result)
    result['task_success'] = None
    assert not failed_recording_eligible(source, result)
    frames, _, report = read_capture(SimpleNamespace(capture=output, fps=25, end=None, start=None,
                                                     allow_failed_recording=True), source, False)
    assert frames and report['source_start'] == 10.
    pixels = np.full((480, 640, 3), 100, np.uint8)
    labelled = label_failed_frame(pixels)
    assert not np.array_equal(labelled[:24], pixels[:24])
    assert np.array_equal(labelled[100:], pixels[100:])


@pytest.mark.parametrize('verdict,status', [(None, 'valid'), (False, 'infra_error'), (True, 'infra_error')])
def test_unknown_or_invalid_execution_cannot_get_a_complete_failed_movie(tmp_path, verdict, status):
    attempt, manifest, _ = setup_source(tmp_path, success=verdict)
    # Build a separate sealed fixture to keep the original attempt immutable.
    result = json.loads((attempt / 'execution_result.json').read_text())
    if status != 'valid':
        from fede.eal.native_history_stream import load_sorting_history
        source = load_sorting_history(attempt)
        metadata = {key: list(value) if key in {'actions', 'observations', 'events', 'native_edges',
            'media_delivery', 'evaluator_ego_visibility'} else value for key, value in source.items()
            if key != 'sorting_history'}
        metadata['status'] = status
        attempt = seal(metadata, tmp_path / 'invalid_bundle')
    with pytest.raises(NativeVideoUnavailable, match='sealed valid execution'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export', allow_failed_recording=True)


def test_full_failure_movie_rejects_invalid_physics_even_when_sealed(tmp_path):
    def invalidate(rows):
        rows[1]['world_fact']['physics']['physics_valid'] = False
    attempt, manifest, _ = setup_source(tmp_path, success=False, modifier=invalidate)
    with pytest.raises(NativeVideoUnavailable, match='invalid or missing native physics'):
        prepare_native_video_source(attempt, manifest, tmp_path / 'export', allow_failed_recording=True)


def test_wrapper_forwards_explicit_detail_object_to_actual_cpu_renderer(tmp_path):
    import subprocess
    import sys
    from tools import export_eal_native_videos as wrapper
    attempt, manifest, _ = setup_source(tmp_path)
    output = tmp_path / 'wrapped'
    process = subprocess.run([sys.executable, wrapper.__file__, '--attempt', str(attempt),
        '--native-manifest', str(manifest), '--output', str(output), '--cpu-check-only',
        '--detail-bound-object', 'parcel'], cwd=wrapper.ROOT, capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    command = json.loads((output / 'render_command.json').read_text())['command']
    index = command.index('--detail-bound-object')
    assert command[index + 1] == 'parcel'
    assert (output / 'rendered/provenance.json').is_file()
    receipt = json.loads((output / 'export_manifest.json').read_text())
    assert receipt['detail_bound_object_ids'] == ['parcel']
    assert receipt['detail_view_semantics'].startswith('third-person') and receipt['videos'] == []


@pytest.mark.parametrize('object_id', ['unknown_object', 'other_root_object'])
def test_wrapper_rejects_unknown_or_foreign_detail_object_before_renderer(tmp_path, object_id):
    import subprocess
    import sys
    from tools import export_eal_native_videos as wrapper
    attempt, manifest, _ = setup_source(tmp_path)
    # A name known in another scene never authorizes it in this source.
    if object_id == 'other_root_object':
        foreign = tmp_path / 'other_root_manifest.json'
        foreign.write_text(json.dumps({'objects': {object_id: {'prim_path': '/World/OtherRoot'}}}))
    output = tmp_path / 'wrapped'
    process = subprocess.run([sys.executable, wrapper.__file__, '--attempt', str(attempt),
        '--native-manifest', str(manifest), '--output', str(output), '--cpu-check-only',
        '--detail-bound-object', object_id], cwd=wrapper.ROOT, capture_output=True, text=True)
    assert process.returncode != 0
    assert 'absent from this native source: ' + object_id in process.stderr
    assert not (output / 'render_command.json').exists()
    assert not (output / 'render.log').exists()
    assert not (output / 'export_manifest.json').exists()


def test_wrapper_default_does_not_add_detail_object(tmp_path):
    from tools.export_eal_native_videos import render_command
    args = SimpleNamespace(cpu_check_only=True, preview_only=False, allow_failed_diagnostic=False,
        allow_failed_recording=False, fps=15, width=1920, height=1080, eye=None, target_point=None)
    command = render_command(args, {'scene_usd': '/source/scene.usda'}, tmp_path / 'source', tmp_path / 'render')
    assert '--detail-robot-bounds' in command and '--detail-bound-object' not in command
