"""Verified EAL native histories -> measured-body presentation sources.

The output is input for tools/render_recorded_native_capture_v3.py. It is a
separate post-processing artifact, never a replay, observation or new verdict.
Old histories without native body readbacks fail explicitly instead of using FK
or assigning an articulated parcel's core pose to its other rigid bodies.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .native_history_stream import load_sorting_history
from .recorder import read_finalized
from .native_visual_capture import SCHEMA as VISUAL_SCHEMA


class NativeVideoUnavailable(ValueError):
    pass


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return 'sha256:' + result.hexdigest()


def _safe_file(root, relative):
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError('invalid native media reference')
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError('native media reference is absent or escapes attempt')
    return path


def _write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _verify_scene_dependencies(attempt, native_manifest_path, stage):
    """Qualify rendered shapes against the source episode's frozen file set."""
    episode = attempt.parent
    dependencies_path = episode / 'scene_dependencies.json'
    scene_path = episode / 'scene_manifest.json'
    if not dependencies_path.is_file() and not scene_path.is_file():
        return {'status': 'not_recorded', 'files': 0,
                'limitation': 'source stage bytes verified; referenced asset identity was not recorded'}
    if not dependencies_path.is_file() or not scene_path.is_file():
        raise ValueError('source episode scene provenance is incomplete')
    # These two documents sit outside the attempt and need their episode seal.
    read_finalized(episode)
    dependencies = json.loads(dependencies_path.read_text())
    scene = json.loads(scene_path.read_text())
    root = Path(dependencies['root']).resolve()
    files = dependencies['files']
    for filename, expected in files.items():
        actual = _safe_file(root, filename)
        if file_hash(actual) != expected:
            raise ValueError('presentation scene dependency changed: ' + filename)
    if not native_manifest_path.is_relative_to(root) or not stage.is_relative_to(root):
        raise ValueError('native video stage/manifest escapes the frozen source scene')
    manifest_name = native_manifest_path.relative_to(root).as_posix()
    expected_manifest = scene['files'].get(manifest_name)
    if expected_manifest is None or file_hash(native_manifest_path) != expected_manifest:
        raise ValueError('native video manifest differs from the frozen source scene')
    return {'status': 'verified', 'files': len(files), 'scene_root': str(root),
            'dependency_manifest_sha256': file_hash(dependencies_path),
            'scene_manifest_sha256': file_hash(scene_path)}


def _checked_poses(value, count, label):
    poses = np.asarray(value, dtype=float)
    if poses.shape != (count, 7) or not np.isfinite(poses).all():
        raise ValueError('incomplete native visual pose array: ' + label)
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-4, rtol=0.):
        raise ValueError('invalid native visual quaternion: ' + label)
    return poses.tolist()


def _visual_row(observation, native_manifest, *, task):
    world = observation['world_fact']
    physics = world['physics'] if task == 'logistics_sorting' else world
    if physics.get('native_visual_pose_capture') is not True:
        return None
    if physics.get('native_visual_pose_schema') != VISUAL_SCHEMA:
        raise ValueError('unknown measured visual pose schema')
    names = physics['robot_link_names']
    robot_paths = native_manifest['robot']['rigid_body_prims']
    lookup = {Path(path).name: path for path in robot_paths}
    if len(lookup) != len(robot_paths) or len(set(names)) != len(names) or set(names) != set(lookup):
        raise ValueError('native robot bodies differ from the source manifest')
    poses = _checked_poses(physics['robot_link_transforms_xyzw'], len(names), 'robot')
    states = physics['objects'] if task == 'logistics_sorting' else {
        **world['tote_exchange']['bins'], **world['tote_exchange']['products'],
        **world['inventory_products'], **world.get('dynamic_distractors', {})}
    bodies = physics.get('parcel_native_body_poses')
    if not isinstance(bodies, dict) or set(bodies) != set(states):
        raise ValueError('native visual capture does not cover all active objects')
    objects, checked = {}, {}
    for identity, state in states.items():
        expected = native_manifest['objects'].get(identity)
        if expected is None:
            raise ValueError('native visual capture includes an unknown object: ' + identity)
        body = bodies[identity]
        paths = body['prim_paths']
        if len(set(paths)) != len(paths) or set(paths) != set(expected['rigid_body_prims']):
            raise ValueError('native visual capture lacks a rigid body: ' + identity)
        checked[identity] = {'prim_paths': paths,
            'world_transforms_xyzw': _checked_poses(body['world_transforms_xyzw'], len(paths), identity)}
        q = state['quaternion_wxyz'] if task == 'logistics_sorting' else [state['quaternion_xyzw'][3], *state['quaternion_xyzw'][:3]]
        objects[identity] = {'position': state['position'], 'quaternion_wxyz': q}
    return {'time': observation['sim_time'], 'physics_tick': observation['physics_tick'],
        'physics_valid': physics['physics_valid'],
        'robot_upright': physics['robot_upright'] if task == 'logistics_sorting' else not physics['robot_fallen'],
        'native_visual_pose_capture': True, 'robot_link_names': names,
        'robot_link_transforms_xyzw': poses, 'objects': objects,
        'parcel_native_body_poses': checked}


def _tote_manifest(native, first_visual):
    world = first_visual['world_fact']
    names, paths = world['robot_link_names'], world['robot_link_paths']
    if len(names) != len(paths) or any(Path(path).name != name for name, path in zip(names, paths, strict=True)):
        raise ValueError('tote measured link paths differ from their native names')
    camera = world.get('native_visual_camera')
    if not isinstance(camera, dict):
        raise NativeVideoUnavailable('tote source lacks its actual fixed camera mount')
    objects = {}
    for key in ('bins', 'products', 'inventory_products', 'dynamic_distractors'):
        for item in native.get(key, []):
            objects[item['id']] = {'prim_path': item['prim_path'], 'visual_root': item['prim_path'],
                                  'rigid_body_prims': [item['prim_path']]}
    return {'stage_file': 'scene.usda', 'robot': {'prim_path': '/World/Robot',
        'pelvis_prim': world['native_visual_base_prim'], 'torso_prim': camera['mount_prim_path'],
        'camera_prim': camera['prim_path'], 'rigid_body_prims': paths}, 'objects': objects}, camera


def _camera_layer(camera):
    """Restore only the captured, fixed runtime camera in a presentation layer."""
    path = camera['prim_path']
    parts = path.split('/')[1:]
    if not parts or any(not part.replace('_', '').isalnum() or part[0].isdigit() for part in parts):
        raise ValueError('unsupported native camera prim identifier')
    matrix = np.asarray(camera['mount_local_matrix'], float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.array_equal(matrix[3], [0., 0., 0., 1.]):
        raise ValueError('invalid native camera mounting transform')
    lines = ['#usda 1.0', '']
    for depth, part in enumerate(parts):
        lines += ['    ' * depth + ('def Camera' if depth == len(parts) - 1 else 'over') + ' "' + part + '"',
                  '    ' * depth + '{']
    indent = '    ' * len(parts)
    encoded = '(' + ', '.join('(' + ', '.join(repr(float(x)) for x in row) + ')' for row in matrix.T) + ')'
    lines += [indent + 'matrix4d xformOp:transform = ' + encoded,
              indent + 'uniform token[] xformOpOrder = ["xformOp:transform"]']
    for attr, key in [('focalLength', 'focal_length_mm'), ('horizontalAperture', 'horizontal_aperture_mm'),
                      ('verticalAperture', 'vertical_aperture_mm')]:
        value = float(camera[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError('invalid native camera lens')
        lines.append(indent + 'float ' + attr + ' = ' + repr(value))
    lines += ['    ' * depth + '}' for depth in reversed(range(len(parts)))]
    return '\n'.join(lines) + '\n'


def prepare_native_video_source(attempt, native_manifest_path, output, *, scene_usd=None,
                                allow_failed=False, allow_failed_recording=False):
    """Verify the full immutable source and materialize sparse actual body rows."""
    attempt, output = Path(attempt).resolve(), Path(output).resolve()
    seal = read_finalized(attempt)
    result = load_sorting_history(attempt, verified=False)
    observations = result.get('observations')
    if observations is None:
        observations = [json.loads(line) for line in (attempt / 'observations.jsonl').read_text().splitlines()]
    if not observations:
        raise NativeVideoUnavailable('sealed source has no canonical native observations')
    task = 'logistics_sorting' if 'physics' in observations[0]['world_fact'] else 'tote_exchange'
    source_verdict = result.get('task_success')
    passed = result.get('status') == 'valid' and source_verdict is True
    failed_recording = (allow_failed_recording and result.get('status') == 'valid'
                        and source_verdict is False)
    if not passed:
        if allow_failed_recording and not failed_recording:
            raise NativeVideoUnavailable('failed recording requires sealed valid execution and explicit task_success=false')
        if not (allow_failed or failed_recording):
            raise NativeVideoUnavailable('formal presentation requires a successful valid source')
        test_root = (Path(__file__).resolve().parents[3] / 'runs/test').resolve()
        if not failed_recording and not output.is_relative_to(test_root):
            raise ValueError('failed-source diagnostic adapters must be under runs/test')
    native_manifest_path = Path(native_manifest_path).resolve()
    native = json.loads(native_manifest_path.read_text())
    stage = Path(scene_usd).resolve() if scene_usd else (native_manifest_path.parent / native.get('stage_file', 'scene.usda')).resolve()
    expected_hash = result.get('capability', {}).get('stage_sha256')
    if expected_hash is None:
        expected_hash = result.get('capability', {}).get('stage_hash')
    actual_hash = file_hash(stage)
    if expected_hash is None or actual_hash.removeprefix('sha256:') != expected_hash.removeprefix('sha256:'):
        raise ValueError('presentation stage differs from the recorded native stage identity')
    scene_dependency_validation = _verify_scene_dependencies(attempt, native_manifest_path, stage)
    first_visual = next((row for row in observations if row['world_fact'].get('physics', row['world_fact']).get('native_visual_pose_capture') is True), None)
    if first_visual is None:
        raise NativeVideoUnavailable('source has no measured native robot/body poses; enable the frozen native_visual_capture profile on a new run')
    camera = None
    if task == 'tote_exchange':
        native, camera = _tote_manifest(native, first_visual)
    if output.exists():
        raise FileExistsError('choose a fresh video source directory: ' + str(output))
    output.mkdir(parents=True)
    visual_count, rgb_count, previous_tick, previous_time = 0, 0, None, None
    first_time = last_time = first_visual_time = last_visual_time = None
    maximum_observation_gap = 0.
    all_physics_valid = True
    names = None
    capture_period = first_visual['world_fact'].get('physics', first_visual['world_fact'])['native_visual_pose_period_s']
    if (isinstance(capture_period, bool) or not isinstance(capture_period, (int, float))
            or not math.isfinite(capture_period) or capture_period < .02):
        raise ValueError('native visual capture period is invalid')
    with (output / 'physics.jsonl').open('x') as states, (output / 'recorded_ego_frames.jsonl').open('x') as media:
        for row in observations:
            tick, stamp = row['physics_tick'], row['sim_time']
            if (type(tick) is not int or not isinstance(stamp, (int, float)) or isinstance(stamp, bool) or not math.isfinite(stamp)
                    or previous_tick is not None and (tick <= previous_tick or stamp <= previous_time)):
                raise ValueError('native observation clocks are invalid or out of order')
            if previous_time is not None:
                maximum_observation_gap = max(maximum_observation_gap, stamp - previous_time)
            previous_tick, previous_time = tick, stamp
            first_time = stamp if first_time is None else first_time
            last_time = stamp
            physics = row['world_fact'].get('physics', row['world_fact'])
            all_physics_valid &= physics.get('physics_valid') is True
            if (passed or failed_recording) and not all_physics_valid:
                raise NativeVideoUnavailable('complete recording contains invalid or missing native physics evidence')
            visual = _visual_row(row, native, task=task)
            if visual is not None:
                if names is not None and names != visual['robot_link_names']:
                    raise ValueError('native robot body topology changed during source')
                names = visual['robot_link_names']
                physical = row['world_fact'].get('physics', row['world_fact'])
                if physical.get('native_visual_pose_period_s') != capture_period:
                    raise ValueError('native visual capture period changed during source')
                first_visual_time = stamp if first_visual_time is None else first_visual_time
                last_visual_time = stamp
                states.write(json.dumps(visual, separators=(',', ':'), allow_nan=False) + '\n')
                visual_count += 1
            elif last_visual_time is not None and stamp - last_visual_time >= capture_period - 1e-7:
                raise ValueError('a due native visual sample is absent from a recorded observation')
            actor = row.get('robot_observable', {})
            if 'ego_image' in actor:
                image = _safe_file(attempt, actor['ego_image']['ref'])
                media.write(json.dumps({'sample_id': row['sample_id'], 'physics_tick': tick,
                    'sim_time': stamp, 'rgb': str(image), 'rgb_sha256': file_hash(image),
                    'calibration': actor.get('camera_calibration'), 'capture_source': 'original_native_sensor_RGB'},
                    separators=(',', ':'), allow_nan=False) + '\n')
                rgb_count += 1
    if not visual_count or last_visual_time - first_visual_time <= 0:
        raise NativeVideoUnavailable('source has fewer than two time-separated native visual captures')
    if first_visual_time - first_time > capture_period + maximum_observation_gap + 1e-7:
        raise ValueError('native visual capture omits the initial trajectory boundary')
    if camera:
        with (output / 'initialization.usda').open('x') as stream:
            stream.write(_camera_layer(camera))
    receipt = {'schema': 'fede.eal.native_video_adapter.v1', 'source_attempt': str(attempt),
        'source_bundle_sha256': seal['manifest_sha256'], 'source_task': task,
        'source_execution_result_sha256': file_hash(attempt / 'execution_result.json'),
        'native_manifest_path': str(native_manifest_path), 'native_manifest_sha256': file_hash(native_manifest_path),
        'scene_usd': str(stage), 'scene_sha256': actual_hash,
        'scene_dependency_validation': scene_dependency_validation,
        'source_task_success': source_verdict, 'source_execution_status': result.get('status'),
        'source_outcome': result.get('outcome'), 'all_source_physics_valid': all_physics_valid,
        'failed_recording_eligible': result.get('status') == 'valid' and source_verdict is False and all_physics_valid,
        'new_native_physical_actions': 0, 'task_recertified': False,
        'physical_source_range_s': [first_time, last_time], 'visual_source_range_s': [first_visual_time, last_visual_time],
        'visual_tail_gap_s': last_time - last_visual_time, 'visual_head_gap_s': first_visual_time - first_time,
        'native_visual_pose_period_s': capture_period, 'visual_rows': visual_count,
        'maximum_observation_gap_s': maximum_observation_gap,
        'robot_body_count': len(names), 'all_active_object_bodies_verified': True, 'original_rgb_frames': rgb_count,
        'sensor_RGB_semantics': 'sparse original frames, separately indexed; continuous renders are new presentation pixels',
        'body_pose_source': 'actual native PhysX readbacks; no FK, interpolation, replay or core-to-part pose substitution'}
    _write(output / 'adapter_report.json', receipt)
    _write(output / 'provenance.json', {'scope': 'EAL_measured_native_history_presentation',
        'native_manifest': native, 'scene_manifest': str(native_manifest_path),
        'scene_sha256': actual_hash.removeprefix('sha256:'), 'start_time': first_time,
        'adapter_report': receipt, 'source_dof_names': observations[0].get('robot_observable', {}).get('joint_names'),
        'native_visual_pose_period_s': capture_period, 'control_camera_resolution': [640, 480]})
    _write(output / 'result.json', {'task_success': source_verdict, 'status': result.get('status'),
        'outcome': result.get('outcome'), 'physics_seconds': last_time - first_time,
        'original_physical_source_range_s': [first_time, last_time], 'source_result_unchanged': True,
        'presentation_adapter_only': True, 'source_bundle_sha256': seal['manifest_sha256']})
    return receipt
