"""One verified Pass B per selected quality episode, with offline media export.

The input attempt and its scientific outcome are immutable. A failed task can
produce a useful negative trajectory; a failed replay cannot produce a dataset.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

from .robotwin_hdf5 import export_attempt, xpolicylab_dataloader_smoke


def _write(path, value):
    from fede.providers.base import scrub_secrets

    Path(path).write_text(json.dumps(scrub_secrets(value), ensure_ascii=False,
                                    indent=2, default=str) + "\n")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _verified(attempt):
    replay = attempt.get("replay") or {}
    return (replay.get("status") == "valid"
            and (replay.get("digest_match") is True or replay.get("state_match") is True)
            and replay.get("verdict_match") is True)


def _select(row):
    valid = [attempt for attempt in row.get("attempts", [])
             if attempt.get("status") == "valid"
             and attempt.get("execution_status", "valid") == "valid"
             and attempt.get("executed") is not False and attempt.get("stream_ref")]
    return next((attempt for attempt in valid if attempt.get("success") is True
                 and _verified(attempt)), valid[-1] if valid else None)


def _timestep(executor, spec):
    """Mirror the native setup's YAML timestep/default, never infer from wall time."""
    import yaml

    config = Path(executor.backend["root"]) / "env_cfg" / "task_config" / (
        str(spec.get("task_config", "demo_clean")) + ".yml")
    values = yaml.safe_load(config.read_text()) or {}
    timestep = float(values.get("timestep", 1 / 250))
    if not math.isfinite(timestep) or timestep <= 0:
        raise ValueError("native task config has an invalid physics timestep")
    return timestep, {"config": str(config), "config_sha256": _hash(config),
                      "source": "task_config" if "timestep" in values else "RoboTwin base default 1/250"}


def _encode_video(rgb, ticks, timestep, output, nominal_stride):
    """Encode exact tick PTS, including a nonuniform final sample, using VFR."""
    from PIL import Image

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    clock = Fraction(timestep).limit_denominator(1_000_000)
    pts = (np.asarray(ticks, dtype=np.int64) - 1) * timestep
    durations = np.diff(np.append(np.asarray(ticks, dtype=np.int64), int(ticks[-1]) + 1)) * timestep
    # ffconcat's per-image clock must be the physics clock. The image demuxer's
    # default 25 Hz would silently round short final intervals to 40 ms.
    with tempfile.TemporaryDirectory(prefix="video-frames-", dir=output.parent) as temporary:
        directory = Path(temporary)
        lines = ["ffconcat version 1.0"]
        for index, (pixels, duration) in enumerate(zip(rgb, durations)):
            filename = f"{index:06d}.png"
            Image.fromarray(pixels).save(directory / filename)
            lines += [f"file '{filename}'", f"option framerate {clock.denominator}/{clock.numerator}",
                      f"duration {float(duration):.12f}"]
        listing = directory / "frames.ffconcat"
        listing.write_text("\n".join(lines) + "\n")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
                   "-safe", "0", "-f", "concat", "-i", str(listing), "-an",
                   "-fps_mode", "vfr", "-enc_time_base", f"{clock.numerator}:{clock.denominator}",
                   "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-crf", "18",
                   "-video_track_timescale", str(clock.denominator), "-movflags", "+faststart", str(output)]
        process = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        if process.returncode:
            raise RuntimeError("video encoder failed: " + process.stderr[-2000:])
    return {"frame_ticks": [int(tick) for tick in ticks], "presentation_seconds": pts.tolist(),
            "frame_duration_seconds": durations.tolist(), "duration_seconds": float(ticks[-1] * timestep),
            "physics_timestep_seconds": timestep, "nominal_stride_ticks": nominal_stride,
            "nominal_fps": 1 / (timestep * nominal_stride), "encoding": "variable_frame_rate",
            "time_base": f"{clock.numerator}/{clock.denominator}",
            "observation_phase": "before_control_row_physics_step",
            "last_frame": "pre-final-step observation held for one physics tick"}


def _export_offline(attempt, observations, output, timestep, stride, replay):
    """No simulator or provider access beyond this boundary."""
    with np.load(observations, allow_pickle=False) as archive:
        data = {key: np.asarray(archive[key]) for key in archive.files}
    ticks = np.asarray(data.get("frame_tick", []))
    if ticks.ndim != 1 or not len(ticks) or not np.all(np.diff(ticks) > 0):
        raise ValueError("observations require strictly increasing frame ticks")
    cameras = sorted(key[:-5] for key in data if key.endswith("__rgb"))
    required = {"head_camera", "front_camera", "left_camera", "right_camera"}
    if not required.issubset(cameras):
        raise ValueError("quality capture is missing native cameras: " + ", ".join(sorted(required - set(cameras))))
    for camera in cameras:
        rgb = data[camera + "__rgb"]
        if rgb.ndim != 4 or rgb.shape[0] != len(ticks) or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError("camera RGB frames must be aligned uint8 images")
        for suffix in ("depth", "segmentation", "intrinsic", "world_from_camera_gl", "camera_from_world_cv"):
            values = data.get(camera + "__" + suffix)
            if values is None or len(values) != len(ticks):
                raise ValueError(f"camera channel is missing or misaligned: {camera}__{suffix}")
    video = output / "head.mp4"
    timeline = _encode_video(data["head_camera__rgb"], ticks, timestep, video, stride)
    timeline.update(camera="head_camera", cameras=cameras)
    _write(output / "video_timeline.json", timeline)
    result = {"video": str(video), "video_timeline": str(output / "video_timeline.json"),
              "cameras": cameras, "observation_frames": len(ticks), "timeline": timeline}
    if len(ticks) < 2:
        return {**result, "status": "partial", "reason": "video_only: fewer than two physical state observations"}

    # Preserve the extra final frame in the original NPZ/video. The existing
    # XPolicyLab fixed-rate format needs a separate, explicitly recorded view.
    keep = np.arange(len(ticks))
    if len(ticks) > 2 and not np.all(np.diff(ticks) == np.diff(ticks)[0]):
        keep = keep[:-1]
        if not np.all(np.diff(ticks[keep]) == np.diff(ticks[keep])[0]):
            raise ValueError("observation cadence is irregular before the terminal sample")
    hdf_observations = observations
    if len(keep) != len(ticks):
        hdf_observations = output / "hdf5_observations.npz"
        np.savez_compressed(hdf_observations, **{
            key: values[keep] for key, values in data.items()})
    result["hdf5_frame_ticks"] = ticks[keep].astype(int).tolist()
    result["hdf5_excluded_frame_ticks"] = ticks[len(keep):].astype(int).tolist()
    source = output / "export_source"
    source.mkdir()
    # A new derived bundle carries this render's verification; the recorded
    # attempt.json and parent-recovery bundle remain byte-for-byte unchanged.
    _write(source / "attempt.json", {**attempt, "stream_ref": str(Path(attempt["stream_ref"]).resolve()),
                                     "replay": replay, "observation_ref": str(hdf_observations),
                                     "media_source_attempt_dir": attempt.get("attempt_dir")})
    target = export_attempt(source, output / "episode.h5", observation_ref=hdf_observations)
    # The existing exporter uses the normal native 250 Hz constant. Preserve
    # correct timing for any explicitly configured native task timestep too.
    import h5py

    with h5py.File(target, "r+") as handle:
        handle["additional_info/frequency"][()] = 1 / (timestep * float(ticks[keep][1] - ticks[keep][0]))
    result.update(hdf5=str(target), hdf5_loader=xpolicylab_dataloader_smoke(target), status="complete", reason=None)
    return result


async def export_cell_media(executor, cell, row, output_dir) -> dict:
    """Select one logical episode and preserve failures without relabelling them.

    Expected capture/encoding/export failures return ``status='error'`` plus a
    persisted receipt. Nonempty destinations raise FileExistsError before work;
    cancellation/SystemExit propagate. This function never mutates ``row``.
    """
    output = Path(output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"quality media destination is nonempty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    result = {"schema": "fede.quality.media.v1", "status": "skipped", "attempt_id": None,
              "video": None, "hdf5": None, "observation_ref": None,
              "selection": "first_verified_success_else_last_valid_executed",
              "reason": "no valid executed physical attempt"}
    try:
        attempt = _select(row)
        if attempt is None:
            _write(output / "receipt.json", result)
            return result
        result.update(attempt_id=attempt.get("attempt_id"), task_success=bool(attempt.get("success")),
                      attempt_dir=attempt.get("attempt_dir"))
        stream = Path(attempt["stream_ref"]).resolve()
        with np.load(stream, allow_pickle=False) as archive:
            stream_ticks = np.asarray(archive["tick"])
        if not len(stream_ticks):
            result["reason"] = "no physical stream rows"
        else:
            if not np.array_equal(stream_ticks, np.arange(1, len(stream_ticks) + 1)):
                raise ValueError("quality media requires the full contiguous episode stream starting at tick 1")
            stride = int(executor.config.get("execution", {}).get("frame_every_ticks", 15))
            if stride < 1:
                raise ValueError("frame_every_ticks must be positive")
            sampled_ticks = sorted(set(range(1, len(stream_ticks) + 1, stride)) | {len(stream_ticks)})
            spec = executor.episode_spec(cell)
            timestep, timing_source = _timestep(executor, spec)
            observations = output / "observations.npz"
            request = {"stream_ref": str(stream), "expected_state_digest": attempt.get("state_digest"),
                       "expected_state_values": attempt.get("state_values"),
                       "sustain_checks": spec.get("sustain_checks", 50),
                       "observation_output": str(observations), "observation_ticks": sampled_ticks,
                       "frame_every_ticks": stride}
            _write(output / "render_request.json", request)
            async with executor.session(output / "worker_logs") as client:
                setup = await client.start_episode({**spec, "replay_only": True})
                _write(output / "setup.json", setup)
                try:
                    replay = await client.render(request)
                finally:
                    await client.close_episode()
            replay = {**replay, "fresh_worker": True, "verdict_match": all(
                key in replay.get("verdict", {}) and key in attempt.get("verdict", {})
                and replay["verdict"][key] == attempt["verdict"][key]
                for key in ("hb_strict", "rt_native"))}
            _write(output / "replay.json", replay)
            result.update(replay=replay, stream_ref=str(stream), stream_sha256=_hash(stream),
                          physics_timestep_seconds=timestep, timing_source=timing_source)
            if not _verified({"replay": replay}):
                result.update(status="error", reason="fresh media replay failed physical/state/verdict verification")
            else:
                if not observations.is_file():
                    raise ValueError("verified media replay did not produce observations")
                with np.load(observations, allow_pickle=False) as archive:
                    if not np.array_equal(archive["frame_tick"], sampled_ticks):
                        raise ValueError("media replay did not capture the requested frame ticks")
                result.update(observation_ref=str(observations), observation_sha256=_hash(observations))
                result.update(await asyncio.to_thread(_export_offline, attempt, observations, output,
                                                       timestep, stride, replay))
    except Exception as exc:  # noqa: BLE001 - persist media errors without changing task verdicts.
        result.update(status="error", reason=f"{type(exc).__name__}: {exc}")
        # A later HDF5 contract failure need not hide an already encoded video.
        timeline_path = output / "video_timeline.json"
        if (output / "head.mp4").is_file() and timeline_path.is_file():
            result.update(video=str(output / "head.mp4"), video_timeline=str(timeline_path),
                          timeline=json.loads(timeline_path.read_text()))
    _write(output / "receipt.json", result)
    return result


__all__ = ["export_cell_media"]
