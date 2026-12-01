"""Stream native overview/ego frames into an auditable constant-time video."""
from __future__ import annotations

import json
import subprocess
from numbers import Real
from pathlib import Path

import numpy as np


def _view_segment_hits_box(eye, target, lower, upper):
    near, far = 0., 1.
    for origin, delta, low, high in zip(eye, target - eye, lower - .03, upper + .03):
        if abs(delta) < 1e-12:
            if origin < low or origin > high:
                return False
            continue
        a, b = sorted(((low - origin) / delta, (high - origin) / delta))
        near, far = max(near, a), min(far, b)
        if near > far:
            return False
    return True


def follow_camera_pose(base_position, *, max_eye_x=None, occluder_bounds=()):
    """World-azimuth follow view; native overview and actor camera stay fixed."""
    from scipy.spatial.transform import Rotation
    base = np.asarray(base_position, dtype=float)
    if base.shape != (3,) or not np.isfinite(base).all():
        raise ValueError("Follow camera requires a finite actual base position")
    eye = base + [2.2, -2.4, 1.9]
    if max_eye_x is not None:
        if isinstance(max_eye_x, bool) or not isinstance(max_eye_x, Real) or not np.isfinite(max_eye_x):
            raise ValueError("Follow camera side-wall limit must be finite")
        if eye[0] > max_eye_x:
            # Stay inside the room while preserving the original framing distance.
            # The warehouse has an open front, so the camera can move towards -Y.
            eye[0] = max_eye_x
            delta_x = eye[0] - base[0]
            eye[1] = base[1] - np.sqrt(max(0., 2.2**2 + 2.4**2 - delta_x**2))
    target = base + [0., 0., .95]
    boxes = np.asarray(occluder_bounds, dtype=float)
    if boxes.size:
        if (boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or not np.isfinite(boxes).all()
                or np.any(boxes[:, 0] > boxes[:, 1])):
            raise ValueError("Follow camera occluders require finite ordered world bounds")
        # Try nearby azimuths only when the original view crosses static geometry.
        # These spectator queries do not use the actor camera or step physics.
        angle = np.arctan2(eye[1] - base[1], eye[0] - base[0])
        radius = np.hypot(2.2, 2.4)
        offsets = [0., *[sign * step * np.pi / 6 for step in range(1, 6) for sign in (1, -1)], np.pi]
        for offset in offsets:
            candidate = eye.copy()
            candidate[:2] = base[:2] + radius * np.array([np.cos(angle + offset), np.sin(angle + offset)])
            if max_eye_x is not None and candidate[0] > max_eye_x + 1e-10:
                continue
            if not any(_view_segment_hits_box(candidate, target, lower, upper) for lower, upper in boxes):
                eye = candidate
                break
    backward = eye - target
    backward /= np.linalg.norm(backward)
    right = np.cross([0., 0., 1.], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    xyzw = Rotation.from_matrix(np.column_stack([right, up, backward])).as_quat()
    return eye, np.r_[xyzw[3], xyzw[:3]]


class ToteVideo:
    def __init__(self, backend, output, *, follow=False):
        from isaacsim.sensors.camera import Camera
        self.backend = backend
        self.output = Path(output).resolve()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        if self.output.exists():
            raise FileExistsError(self.output)
        self.camera = Camera(prim_path=backend.manifest["cameras"]["overview"]["prim_path"],
            resolution=(1280, 720), annotator_device="cpu")
        self.camera.initialize()
        self.follow_camera = None
        self.follow_pose = None
        self.follow_wall = None
        self.follow_occluders = []
        self.follow_geometry = []
        self.canvas_size = (1920, 1080) if follow else (1920, 720)
        self.panels = {"overview": [0, 0, 1280, 720],
            "ego": [1280, 480 if follow else 120, 640, 480]}
        if follow:
            import omni.usd
            from pxr import Gf, Usd, UsdGeom
            if backend.manifest["variant"] == "narrow_aisle":
                wall_path = "/World/Environment/SideWall5"
                wall = backend.stage.GetPrimAtPath(wall_path)
                if wall.IsValid():
                    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
                    extent = bounds.ComputeWorldBound(wall).ComputeAlignedRange()
                    if not extent.IsEmpty() and np.isfinite(extent.GetMin()[0]):
                        self.follow_wall = {"prim_path": wall_path,
                            "inner_x_m": float(extent.GetMin()[0]),
                            "max_eye_x_m": float(extent.GetMin()[0]) - .5}
                bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
                for parent in ("/World/Environment", "/World/Fixtures"):
                    root = backend.stage.GetPrimAtPath(parent)
                    if not root.IsValid():
                        continue
                    for item in root.GetChildren():
                        extent = bounds.ComputeWorldBound(item).ComputeAlignedRange()
                        if extent.IsEmpty():
                            continue
                        box = np.asarray([extent.GetMin(), extent.GetMax()], dtype=float)
                        if np.isfinite(box).all():
                            self.follow_occluders.append(box)
                            self.follow_geometry.append({"prim_path": str(item.GetPath()),
                                "world_bounds_xyz": box.tolist()})
            path = "/World/Cameras/NativeVideoFollow"
            prim = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), path)
            prim.CreateFocalLengthAttr(35.)
            prim.CreateHorizontalApertureAttr(30.)
            prim.CreateVerticalApertureAttr(22.5)
            prim.CreateClippingRangeAttr(Gf.Vec2f(.02, 50.))
            self.follow_camera = Camera(prim_path=path, resolution=(640, 480), annotator_device="cpu")
            self.follow_camera.initialize()
            self.panels["follow"] = [1280, 0, 640, 480]
        self._prepare_canvas()
        for _ in range(12):
            self.prepare_render()
            backend.world.render()
        self.log = self.output.with_suffix(".ffmpeg.log").open("wb")
        self.proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "x".join(map(str, self.canvas_size)),
            "-framerate", "20", "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(self.output)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL, stderr=self.log)
        self.start_time = None
        self.count = 0
        self.timestamps = []

    def prepare_render(self):
        """Update only a spectator camera, before rendering, without stepping physics."""
        if self.follow_camera is not None:
            position, _ = self.backend.base.get_world_pose()
            eye, orientation = follow_camera_pose(position, max_eye_x=(
                self.follow_wall["max_eye_x_m"] if self.follow_wall else None),
                occluder_bounds=self.follow_occluders)
            self.follow_camera.set_world_pose(position=eye, orientation=orientation, camera_axes="usd")
            self.follow_pose = {"position_xyz": eye.tolist(), "quaternion_wxyz": orientation.tolist(),
                "source": ("actual_native_base_translation_static_geometry_follow" if self.follow_wall
                    else "actual_native_base_translation_world_fixed_azimuth"),
                **({"room_side_wall": self.follow_wall} if self.follow_wall else {})}

    def _prepare_canvas(self):
        """Rasterize immutable annotations once; leave native pixels untouched."""
        from PIL import Image, ImageDraw
        self._canvas_template = Image.new("RGB", self.canvas_size, (20, 24, 30))
        draw = ImageDraw.Draw(self._canvas_template)
        selection = self.backend.manifest.get("inventory_selection", {})
        self._hud_xy = (30, 755) if self.follow_camera is not None else (1296, 30)
        x, y = self._hud_xy
        draw.text((x, y), f"TIAGo++ | {self.backend.manifest['variant']}", fill="white")
        draw.text((x, y + 28), f"seed={self.backend.manifest['seed']} | slot={selection.get('selected_slot_id', 'target_slot')}", fill="white")
        footer_y = 875 if self.follow_camera is not None else 630
        draw.text((x, footer_y), "Physics: native PhysX | commands: joint drives", fill="white")
        draw.text((x, footer_y + 26), "Reference controller; ideal base odometry", fill="white")
        draw.text((x, footer_y + 52), "Barcode: geometric visibility + first-hit rays", fill="white")
        self._panel_headers = []
        if self.follow_camera is not None:
            draw.text((x, footer_y + 78), "Complete fixed overview retained above; follow adds no physics ticks", fill="white")
            for xy, text in [((1290, 10), "Native follow view | actual base pose"),
                    ((1290, 490), "Native ego RGB")]:
                bounds = draw.textbbox((0, 0), text)
                sprite = Image.new("RGBA", (bounds[2], bounds[3]), (0, 0, 0, 0))
                ImageDraw.Draw(sprite).text((0, 0), text, fill="white")
                self._panel_headers.append((xy, sprite))

    def _compose_canvas(self, sample, overview, ego_rgb, follow_rgb=None):
        from PIL import Image, ImageDraw
        canvas = self._canvas_template.copy()
        canvas.paste(Image.fromarray(overview[:, :, :3].astype(np.uint8)), (0, 0))
        canvas.paste(Image.fromarray(ego_rgb), tuple(self.panels["ego"][:2]))
        if self.follow_camera is not None:
            canvas.paste(Image.fromarray(follow_rgb[:, :, :3].astype(np.uint8)), (1280, 0))
        for xy, sprite in self._panel_headers:
            canvas.paste(sprite, xy, sprite)
        x, y = self._hud_xy
        ImageDraw.Draw(canvas).text((x, y + 56),
            f"Native ego RGB | t={float(sample['sim_time'])-self.start_time:.2f}s | tick={sample['physics_tick']}", fill="white")
        return canvas

    def capture(self, sample, ego_rgb):
        sim_time = float(sample["sim_time"])
        if self.start_time is None:
            self.start_time = sim_time
        overview = np.asarray(self.camera.get_rgba(device="cpu"))
        if overview.shape != (720, 1280, 4) or ego_rgb is None:
            raise RuntimeError("Native video camera did not deliver the expected pixels")
        pixels = None
        if self.follow_camera is not None:
            pixels = np.asarray(self.follow_camera.get_rgba(device="cpu"))
            if pixels.shape != (480, 640, 4):
                raise RuntimeError("Native follow camera did not deliver expected pixels")
        canvas = self._compose_canvas(sample, overview, ego_rgb, pixels)
        frame = np.asarray(canvas).tobytes()
        expected = round((sim_time - self.start_time) * 20) + 1
        copies = max(0, expected - self.count)
        for _ in range(copies):
            self.proc.stdin.write(frame)
            self.count += 1
        self.timestamps.append({"sample_id": sample["sample_id"], "physics_tick": sample["physics_tick"],
            "sim_time": sim_time, "video_frames_appended": copies,
            **({"follow_camera_pose": self.follow_pose} if self.follow_camera is not None else {})})

    def close(self):
        if self.proc is None:
            return
        self.proc.stdin.close()
        code = self.proc.wait(timeout=60)
        self.log.close()
        self.proc = None
        self.output.with_suffix(".timestamps.json").write_text(json.dumps({
            "fps": 20, "frames": self.count, "samples": self.timestamps,
            "capture": "native_overview_and_ego", "timing": "actual_physics_time",
            "canvas_size": list(self.canvas_size), "panels": self.panels,
            "additional_native_follow": self.follow_camera is not None,
            **({"spectator_static_geometry": self.follow_geometry} if self.follow_geometry else {}),
            "spectator_camera_updates_add_physics_ticks": False,
            "encoder_exit_code": code}, indent=2) + "\n")
        if code:
            raise RuntimeError(f"Native video encoding failed: {self.output}")
