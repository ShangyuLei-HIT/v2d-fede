"""Native image-plane depth on the existing head RGB render product.

Only camera calibration and actual annotator pixels cross this boundary. The
module has no access to cargo identities, poses, contacts or task world facts.
"""
from __future__ import annotations

import numpy as np


def head_camera_calibration(camera_local, *, width, height, focal_length, horizontal_aperture, vertical_aperture,
        clipping_range=None):
    """Convert the fixed USD -Z/+Y camera mount to +Z/+Y-down optical axes."""
    local = np.asarray(camera_local, dtype=float)
    if local.shape != (4, 4) or not np.isfinite(local).all():
        raise ValueError("Head camera mount must be a finite homogeneous transform")
    if not np.isfinite([width, height, focal_length, horizontal_aperture, vertical_aperture]).all() or min(
            width, height, focal_length, horizontal_aperture, vertical_aperture) <= 0:
        raise ValueError("Camera dimensions and pinhole optics must be positive and finite")
    optical = local @ np.diag([1., -1., -1., 1.])
    result = {
        "schema": "fede.eal.head_rgbd_calibration.v1", "width": width, "height": height,
        "intrinsics": {"fx": width * focal_length / horizontal_aperture,
            "fy": height * focal_length / vertical_aperture, "cx": width / 2, "cy": height / 2},
        "head_link_name": "head_2_link", "head_to_optical_matrix": optical.tolist(),
        "optical_axes": "+X_right,+Y_down,+Z_forward", "depth_model": "distance_to_image_plane",
        "depth_unit": "metre", "pixel_coordinates": "pixel_centers_u_plus_half_v_plus_half",
        "runtime_pose_source": "source_head_forward_kinematics_and_actor_base_odometry",
        "extrinsic_source": "fixed_head_local_mount_calibrated_before_episode_actions",
        "sensor_model": "ideal_native_rtx_rgbd", "noise_enabled": False,
    }
    if clipping_range is not None:
        limits = np.asarray(clipping_range, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or not 0 < limits[0] < limits[1]:
            raise ValueError("Camera clipping range must be finite ordered positive metres")
        result["clipping_range_m"] = limits.tolist()
    return result


class NativeHeadDepth:
    """Use the modern Replicator annotator on the already established RGB RP.

    Reusing that product keeps RGB/depth projection, pixels and render timing
    aligned without a second camera or a migration of the existing RGB driver.
    """
    def __init__(self, camera, camera_local, *, width=640, height=480, annotator=None):
        if annotator is None:
            import omni.replicator.core as rep
            annotator = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
        self.annotator = annotator
        self.render_product = camera.get_render_product_path()
        self.annotator.attach([self.render_product])
        self.width, self.height = width, height
        prim = camera.prim
        self.calibration = head_camera_calibration(camera_local, width=width, height=height,
            focal_length=prim.GetAttribute("focalLength").Get(),
            horizontal_aperture=prim.GetAttribute("horizontalAperture").Get(),
            vertical_aperture=prim.GetAttribute("verticalAperture").Get(),
            clipping_range=prim.GetAttribute("clippingRange").Get())

    def capture(self):
        data = self.annotator.get_data(device="cpu")
        if isinstance(data, dict):
            data = data.get("data")
        if data is None:
            return None
        depth = np.asarray(data, dtype=np.float32)
        if depth.shape != (self.height, self.width):
            return None
        return depth.copy()

    def close(self):
        self.annotator.detach([self.render_product])
