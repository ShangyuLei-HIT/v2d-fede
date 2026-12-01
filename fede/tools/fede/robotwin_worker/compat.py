"""Runtime shims for optional RoboTwin extensions.

The reference camera module assumes that the PyTorch3D C++ extension was
compiled with CUDA.  The RoboTwin environment can still be valid when the
extension is CPU-only (for example on a host without ``nvcc``), so the worker
downgrades FPS sampling to the CPU implementation instead of calling
``exit()`` from a simulator process.
"""

from __future__ import annotations


def patch_camera_fps() -> None:
    """Make ``envs.camera.camera.fps`` robust to CPU-only PyTorch3D builds."""

    from envs.camera import camera

    if getattr(camera, "_fede_fps_patched", False):
        return
    original = camera.fps

    def cpu_fps(points, num_points=1024):
        import numpy as np
        import torch

        values = np.asarray(points, dtype=np.float32)
        if len(values) == 0 or num_points <= 0:
            return values[:0], torch.empty((1, 0), dtype=torch.int64)
        count = min(int(num_points), len(values))
        selected = np.empty(count, dtype=np.int64)
        selected[0] = 0
        distances = np.full(len(values), np.inf, dtype=np.float32)
        for index in range(1, count):
            delta = values - values[selected[index - 1]]
            distances = np.minimum(distances, np.einsum("ij,ij->i", delta, delta))
            selected[index] = int(np.argmax(distances))
        return values[selected], torch.from_numpy(selected[None])

    def safe_fps(points, num_points=1024, use_cuda=True):
        try:
            return original(points, num_points=num_points, use_cuda=use_cuda)
        except RuntimeError as exc:
            if "Not compiled with GPU support" in str(exc):
                try:
                    return original(points, num_points=num_points, use_cuda=False)
                except (RuntimeError, SystemExit):
                    return cpu_fps(points, num_points)
            raise
        except SystemExit:
            return cpu_fps(points, num_points)

    camera.fps = safe_fps
    camera._fede_fps_patched = True
