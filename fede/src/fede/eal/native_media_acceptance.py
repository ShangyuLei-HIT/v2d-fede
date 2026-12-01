"""Verify completed presentation movies against their sealed native source.

This reads media and immutable physics. It does not render, run a model, drive a
robot, or turn a failed physical task into a successful one.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = frozenset({'first_person', 'third_person'})
REVIEW_METHOD = 'decoded MP4 frames inspected with view_image'


def _require(condition, message):
    if not condition:
        raise ValueError('native media acceptance: ' + message)


def _run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    _require(result.returncode == 0, 'media decoder failed: ' + result.stderr.decode(errors='replace')[-1000:])
    return result.stdout


def _file(reader, path, digest):
    return reader.path({'path': str(path), 'sha256': digest if digest.startswith('sha256:') else 'sha256:' + digest})


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _decoded_frame(path, index):
    return _run(['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path),
        '-vf', 'select=eq(n\\,' + str(index) + ')', '-vsync', '0', '-frames:v', '1',
        '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])


def _failure_banner(path, frames):
    # The renderer paints this corner before encoding every failed frame.
    # Text visibility is additionally reviewed on the decoded QA images.
    raw = _run(['ffmpeg', '-v', 'error', '-threads', '2', '-i', str(path),
        '-vf', 'crop=10:6:0:0', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    _require(len(raw) == frames * 10 * 6 * 3, 'failed movie has a missing banner frame')
    pixels = np.frombuffer(raw, np.uint8).reshape(frames, -1, 3).astype(int)
    red = ((pixels[:, :, 0] > 80) & (pixels[:, :, 0] > pixels[:, :, 1] + 40)
           & (pixels[:, :, 0] > pixels[:, :, 2] + 40) & (pixels[:, :, 1] < 65)
           & (pixels[:, :, 2] < 65))
    _require(bool(np.all(red.mean(axis=1) >= .8)), 'failure label is not persistent in every video frame')


def _movies(reader, export, renderer):
    declared = export.get('videos', [])
    _require(len(declared) == 2 and {row.get('view') for row in declared} == VIEWS,
             'two distinct completed movies are required')
    frames, fps = renderer.get('frames'), renderer.get('fps')
    _require(type(frames) is int and frames >= 2 and type(fps) is int and fps > 0,
             'renderer frame count/fps is invalid')
    result = {}
    for row in declared:
        view = row['view']
        path = _file(reader, row['path'], row['sha256'])
        _require(path.suffix == '.mp4', 'movie is not MP4')
        probe = json.loads(_run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,avg_frame_rate,nb_frames,duration,codec_name',
            '-of', 'json', str(path)]))
        streams = probe.get('streams', [])
        _require(len(streams) == 1, 'movie has no unique video stream')
        stream = streams[0]
        dimensions = renderer.get('cameras', {}).get(view, {}).get('resolution')
        _require([stream['width'], stream['height']] == dimensions
                 and all(type(value) is int and value >= 10 for value in dimensions)
                 and int(stream['nb_frames']) == frames
                 and Fraction(stream['avg_frame_rate']) == fps
                 and abs(float(stream['duration']) - frames / fps) <= .02,
                 'encoded dimensions/frame count/fps/duration differ from the complete presentation')
        _run(['ffmpeg', '-v', 'error', '-xerror', '-err_detect', 'explode', '-threads', '2',
              '-i', str(path), '-f', 'null', '-'])
        if renderer['failed_recording']:
            _failure_banner(path, frames)
        result[view] = (path, dimensions)
    _require(len({str(row[0]) for row in result.values()}) == 2, 'views reuse one movie')
    return result


def _source(reader, export, renderer, source):
    from .native_history_stream import load_sorting_history
    from .native_video_export import _verify_scene_dependencies, _visual_row, _tote_manifest
    from .recorder import read_finalized
    from fede.rsi.round_archive import native_fields

    adapter = export.get('adapter', {})
    comparison = source['comparison']
    metadata_ref = {'path': comparison['native_execution_result_ref'],
                    'sha256': comparison['native_execution_result_sha256']}
    metadata_path = reader.path(metadata_ref)
    attempt = metadata_path.parent
    _require(Path(adapter['source_attempt']).resolve() == attempt,
             'adapter belongs to another native attempt')
    _require(attempt.parent.name == source['root']['physical_episode_id'],
             'canonical bundle belongs to another physical episode')
    seal = read_finalized(attempt)
    _require(adapter['source_bundle_sha256'] == seal['manifest_sha256']
             == renderer['source_bundle_sha256'], 'native source bundle identity differs')
    _require(adapter['source_execution_result_sha256'] == metadata_ref['sha256'],
             'adapter execution result differs from its closed physical root')
    original = load_sorting_history(attempt, verified=False)
    if original.get('observations') is None:
        original['observations'] = [json.loads(line) for line in (attempt/'observations.jsonl').read_text().splitlines()]
    observations = original['observations']
    actions = original.get('actions', [])
    verdict = native_fields(source['native'])['task_success']
    _require(original.get('status') == 'valid' and original.get('task_success') is verdict
             and adapter.get('source_execution_status') == 'valid'
             and adapter.get('source_task_success') is verdict
             and renderer.get('source_task_success') is verdict,
             'native source verdict was changed or is invalid')
    _require(len(actions) == native_fields(source['native'])['native_action_count'] > 0
             and len(observations) == len(actions)+1,
             'movie source action count differs from the closed native outcome')
    _require(renderer.get('failed_recording') is (verdict is False)
             and renderer.get('source_verdict_label') == ('TASK FAILED / NOT COMPLETED' if not verdict else None),
             'failed source must retain its failure verdict and label')
    native_path = _file(reader, adapter['native_manifest_path'], adapter['native_manifest_sha256'])
    native = json.loads(native_path.read_text())
    task = adapter['source_task']
    _require(task == source['intent'].get('episode', {}).get('task'), 'media task differs from its physical root')
    if task == 'tote_exchange':
        first_visual = next(row for row in observations if row['world_fact'].get('native_visual_pose_capture') is True)
        native, _ = _tote_manifest(native, first_visual)
    stage = _file(reader, adapter['scene_usd'], adapter['scene_sha256'])
    capability = original.get('capability', {})
    source_stage_hash = capability.get('stage_sha256', capability.get('stage_hash'))
    _require(isinstance(source_stage_hash, str)
             and source_stage_hash.removeprefix('sha256:') == adapter['scene_sha256'].removeprefix('sha256:'),
             'presentation scene differs from the authoritative native capability')
    _require(Path(renderer['source_usd']).resolve() == stage
             and renderer['source_usd_sha256'].removeprefix('sha256:') == adapter['scene_sha256'].removeprefix('sha256:'),
             'rendered source scene identity differs')
    _require(_verify_scene_dependencies(attempt, native_path, stage) == adapter['scene_dependency_validation']
             and adapter['scene_dependency_validation']['status'] == 'verified',
             'full source scene dependencies are not verified')
    physical_range = [observations[0]['sim_time'], observations[-1]['sim_time']]
    _require(adapter.get('physical_source_range_s') == physical_range
             and [renderer.get('source_start'), renderer.get('source_end')] == physical_range
             and [renderer.get('full_native_source_start'), renderer.get('full_native_source_end')] == physical_range,
             'movie trims or changes the original physical time range')
    capture = Path(renderer['source_capture']).resolve()
    capture_provenance = json.loads(_file(reader, capture/'provenance.json',
        renderer['source_provenance_sha256']).read_text())
    _require(capture_provenance.get('scope') == 'EAL_measured_native_history_presentation'
             and capture_provenance.get('native_manifest') == native
             and capture_provenance.get('adapter_report') == adapter
             and adapter.get('sensor_RGB_semantics') ==
                 'sparse original frames, separately indexed; continuous renders are new presentation pixels',
             'new presentation pixels were confused with original sensor RGB')
    capture_result = json.loads(_file(reader, renderer['source_result'], renderer['source_result_sha256']).read_text())
    _require(capture_result.get('source_result_unchanged') is True
             and capture_result.get('presentation_adapter_only') is True
             and capture_result.get('task_success') is verdict
             and capture_result.get('status') == 'valid'
             and capture_result.get('source_bundle_sha256') == adapter['source_bundle_sha256']
             and capture_result.get('original_physical_source_range_s') == physical_range,
             'presentation adapter changed its original source verdict/time identity')
    physics = _file(reader, capture/'physics.jsonl', renderer['source_physics_prefix_sha256'])
    _require(physics.stat().st_size == renderer['source_snapshot_bytes'], 'measured physics source is truncated')
    first_tick = observations[0]['physics_tick']
    period = adapter['native_visual_pose_period_s']
    _require(_number(period) and period >= .02, 'measured capture period is invalid')
    quantum = (physical_range[1]-physical_range[0])/len(actions)
    _require(quantum > 0 and observations[-1]['physics_tick']-first_tick == len(actions),
             'canonical native physics clock has missing steps')
    cadence = math.ceil(period/quantum-1e-6)*quantum
    measured = {}
    for line in physics.read_text().splitlines():
        row = json.loads(line)
        index = row['physics_tick'] - first_tick
        _require(type(index) is int and 0 <= index < len(observations), 'measured pose has no native tick')
        original_row = observations[index]
        raw_physics = original_row['world_fact'].get('physics', original_row['world_fact'])
        _require(original_row['physics_tick'] == row['physics_tick']
                 and raw_physics.get('native_visual_pose_period_s') == period
                 and _visual_row(original_row, native, task=task) == row,
                 'presentation body pose differs from its actual native readback')
        _require(row['physics_tick'] not in measured, 'duplicate measured pose tick')
        measured[row['physics_tick']] = row
    stamps = sorted(row['time'] for row in measured.values())
    _require(stamps and stamps[0]-physical_range[0] <= cadence+1e-7
             and physical_range[1]-stamps[-1] <= cadence+1e-7
             and all(b-a <= cadence+1e-7 for a,b in zip(stamps,stamps[1:])),
             'a due measured body sample or source boundary was omitted')
    _require(len(measured) == adapter['visual_rows'] == renderer['source_native_rows_read']
             and adapter.get('all_active_object_bodies_verified') is True
             and adapter.get('all_source_physics_valid') is True
             and renderer.get('actual_parcel_body_stream') is True
             and renderer.get('body_count') == adapter.get('robot_body_count')
             == len(native['robot']['rigid_body_prims']), 'incomplete actual robot/object body coverage')
    return measured, physical_range, capture


def _timeline(reader, qa, renderer, measured, physical_range):
    frames, fps = renderer['frames'], renderer['fps']
    _require(frames == math.floor((physical_range[1] - physical_range[0]) * fps + 1e-7) + 1,
             'presentation frame count omits the physical source')
    path = reader.path(qa['sampled_native_states_ref'])
    expected = Path(renderer['source_capture']).parent/'rendered/sampled_native_states.jsonl'
    # The file may be preserved elsewhere through an explicit relocation.
    _require(path.name == expected.name, 'missing presentation-to-native time map')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    _require(len(rows) == frames, 'time map frame count differs from the movies')
    stamps = sorted(row['time'] for row in measured.values())
    from bisect import bisect_left
    maximum = 0.
    for index, row in enumerate(rows):
        stamp = physical_range[0] + index / fps
        _require(row.get('presentation_frame') == index and _number(row.get('nominal_source_time'))
                 and abs(row['nominal_source_time'] - stamp) < 1e-8, 'time map warps presentation time')
        actual = row['actual_native_state']
        chosen = measured.get(actual.get('physics_tick'))
        _require(chosen is not None, 'time map invents a native physics tick')
        compact = {key: chosen[key] for key in ('time', 'physics_tick', 'robot_link_names',
            'robot_link_transforms_xyzw', 'objects', 'parcel_native_body_poses')}
        _require(actual == compact, 'time map changes measured native body transforms')
        pos = bisect_left(stamps, stamp)
        candidates = stamps[max(0, pos-1):min(len(stamps), pos+1)]
        error = abs(actual['time'] - stamp)
        _require(error <= min(abs(t-stamp) for t in candidates) + 1e-8,
                 'time map does not use the nearest measured body state')
        maximum = max(maximum, error)
    _require(abs(renderer['maximum_selected_time_error_s'] - maximum) < 1e-8,
             'presentation sampling error was changed')
    return rows


def _qa(reader, qa, renderer, movies, source):
    memory = source['trial']['final_memory']
    contact = memory.get('contact_close', memory.get('combination_contact_close', {}))
    lift = memory.get('actual_object_lift_m', memory.get('combination_actual_lift_m'))
    _require(contact.get('ok') is True and _number(lift) and lift >= .06
             and memory.get('actual_held_execution', {}).get('ok') is True,
             'media source lacks witnessed contact, lift and held execution')
    required = {'contact', 'lift', 'held_path'}
    if source['comparison']['task_success'] is False:
        _require(bool(memory.get('return_abort')) or bool(source['trial'].get('stopped_reason')),
                 'failure movie has no causal failure evidence')
        required.add('failure')
    if memory.get('contact_release', {}).get('ok') is True:
        required.add('release')
    plan = reader.read(qa['event_plan_ref'])
    events = plan.get('events', {})
    _require(required <= set(events), 'QA omits actual native key events')
    case = reader.path(source['root']['intent']).parent
    for tag in required:
        event = events[tag]
        _require(type(event.get('frame_index')) is int and 0 <= event['frame_index'] < renderer['frames']
                 and bool(event.get('evidence_refs')), 'event has no source time/evidence')
        for ref in event['evidence_refs']:
            _require(reader.path(ref).is_relative_to(case), 'event cites a different physical root')
    frames = renderer['frames']
    expected = {'start': 0, 'middle': (frames-1)//2, 'end': frames-1,
                **{tag: events[tag]['frame_index'] for tag in required}}
    seen = {view: set() for view in VIEWS}
    visible_events = set()
    _require(qa.get('review_method') == REVIEW_METHOD, 'visual QA method was not recorded')
    for sample in qa.get('samples', []):
        view, index = sample.get('view'), sample.get('frame_index')
        _require(view in VIEWS and type(index) is int and 0 <= index < frames
                 and sample.get('visibility_passed') is True and bool(sample.get('notes')),
                 'decoded visual QA sample is absent or failed visibility')
        tags = sample.get('tags', [])
        _require(bool(tags) and all(tag in expected and expected[tag] == index for tag in tags),
                 'visual QA image is from the wrong boundary/event frame')
        if renderer['failed_recording']:
            _require(sample.get('failure_label_visible') is True, 'QA did not confirm the failed-task label')
        if set(tags) & required:
            _require(type(sample.get('event_visible')) is bool,
                     'each view must disclose actual event visibility or occlusion')
            if sample['event_visible']:
                visible_events.update(set(tags) & required)
        image = reader.path(sample.get('image_ref'))
        with Image.open(image) as opened:
            pixels = np.asarray(opened.convert('RGB'))
        movie, dimensions = movies[view]
        _require(list(pixels.shape) == [dimensions[1], dimensions[0], 3]
                 and pixels.std() >= 2 and 10 <= pixels.mean() <= 220,
                 'decoded QA image is empty, mis-sized or badly exposed')
        _require(pixels.tobytes() == _decoded_frame(movie, index),
                 'QA image pixels are not the corresponding decoded movie frame')
        seen[view].update(tags)
    _require(all(set(expected) <= seen[view] for view in VIEWS),
             'both views need start/middle/end and actual key-event visual QA')
    _require(required <= visible_events, 'neither view visibly shows an actual native key event')


def verify_native_media(reader, qa, source, accepted_sources):
    """Check actual media; caller supplies its already checked closed root."""
    _require(qa.get('schema') == 'fede.eal.native_dual_view_qa.v1' and qa.get('status') == 'passed',
             'completed decoded visual QA is missing')
    export = reader.read(qa.get('export_manifest_ref'))
    _require(export.get('schema') == 'fede.eal.native_dual_view_export.v1'
             and export.get('cpu_check_only') is False and export.get('preview_only') is False
             and export.get('new_native_physical_actions') == 0 and export.get('task_recertified') is False,
             'CPU/preview/new physical execution cannot qualify as GPU movies')
    renderer = reader.read({'path': export['renderer_provenance'],
                            'sha256': export['renderer_provenance_sha256']})
    _require(renderer.get('schema') == 'fede.recorded_native_body_presentation.v1'
             and renderer.get('completed') is True
             and renderer.get('render_and_encoder_finalization_completed') is True
             and renderer.get('preview_only') is False and renderer.get('source_incomplete_or_failed_preview') is False
             and renderer.get('presentation_only') is True and renderer.get('new_physical_execution') is False
             and renderer.get('task_recertified') is False and renderer.get('T1_certified') is False
             and renderer.get('cpu_metadata_valid') is not True and not renderer.get('limitations')
             and renderer.get('renderer') == 'RayTracedLighting', 'GPU renderer did not fully complete both views')
    snapshot = _file(reader, renderer['renderer_source_snapshot'], renderer['script_sha256'])
    _require('sha256:' + hashlib.sha256(snapshot.read_bytes()).hexdigest()
             == accepted_sources['tools/render_recorded_native_capture_v3.py'], 'renderer differs from accepted implementation')
    measured, physical_range, _ = _source(reader, export, renderer, source)
    _timeline(reader, qa, renderer, measured, physical_range)
    movies = _movies(reader, export, renderer)
    _qa(reader, qa, renderer, movies, source)
    return qa

