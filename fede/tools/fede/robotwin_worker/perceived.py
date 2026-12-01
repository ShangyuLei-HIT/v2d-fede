"""Native camera-backed actors; neither this adapter nor its callbacks read oracle poses."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from fede.perception import PerceptionUnavailable, estimate_point_cloud_pose


class CameraPoseSource:
    def __init__(self, runtime, *, camera_name="head_camera", min_points=12):
        self.runtime = runtime
        self.camera_name = camera_name
        self.min_points = min_points
        self._tick = None
        self._frames = []
        self.observations = []

    def _capture(self):
        runtime = self.runtime
        if self._tick == runtime.tick:
            return
        manager = runtime.task.cameras
        runtime.task._update_render()
        manager.update_picture()
        pairs = list(zip(manager.static_camera_list, manager.static_camera_name))
        if getattr(manager, "collect_wrist_camera", False):
            pairs.extend(
                [(manager.left_camera, "left_camera"), (manager.right_camera, "right_camera")]
            )
        cameras = [(camera, name) for camera, name in pairs if self.camera_name in {"all", name}]
        if not cameras:
            raise PerceptionUnavailable(f"camera unavailable: {self.camera_name}")
        self._frames = []
        for camera, name in cameras:
            # RoboTwin get_segmentation() colorizes/truncates IDs to uint8.
            # Read the original uint32 actor channel instead. Position is GL
            # camera space in metres, so model_matrix transforms it directly.
            segmentation = np.asarray(camera.get_picture("Segmentation"))[..., 1]
            position = np.asarray(camera.get_picture("Position"))
            transform = np.asarray(camera.get_model_matrix(), dtype=np.float64)
            self._frames.append((segmentation, position, transform, name))
        self._tick = runtime.tick

    def pose(self, actor_ids, name):
        self._capture()
        points = []
        for segmentation, position, transform, _camera in self._frames:
            mask = np.isin(segmentation, tuple(actor_ids)) & (position[..., 2] < 0)
            if position.shape[-1] > 3:
                mask &= position[..., 3] < 1
            camera_points = position[..., :3][mask]
            points.append(camera_points @ transform[:3, :3].T + transform[:3, 3])
        world = np.concatenate(points, axis=0)
        matrix, receipt = estimate_point_cloud_pose(world, min_points=self.min_points)
        self.observations.append(
            {
                **receipt,
                "actor": name,
                "tick": int(self.runtime.tick),
                "camera": self.camera_name,
                "matrix": matrix.tolist(),
            }
        )
        import sapien
        import transforms3d

        return sapien.Pose(matrix[:3, 3], transforms3d.quaternions.mat2quat(matrix[:3, :3]))


def _entity_id(entity):
    value = getattr(entity, "per_scene_id", None)
    if value is None:
        raise PerceptionUnavailable("entity has no segmentation per_scene_id")
    return int(value)


class PerceivedNativeActor:
    """Native planning geometry with world frames supplied solely by cameras.

    Local contact/functional geometry belongs to the public asset registry.
    Articulated point bases use independently segmented link observations;
    unobserved links fail explicitly rather than using simulator transforms.
    """

    def __init__(self, original, source: CameraPoseSource, name):
        self.name = name
        self.config = deepcopy(getattr(original, "config", {}))
        self.POINTS = dict(getattr(original, "POINTS", {}))
        self.source = source
        native = getattr(original, "actor", original)
        links = getattr(native, "get_links", list)()
        self._link_ids = {link.get_name(): (_entity_id(link.entity),) for link in links}
        self._ids = (
            tuple(i for ids in self._link_ids.values() for i in ids)
            if links
            else (_entity_id(native),)
        )

    def get_name(self):
        return self.name

    def get_pose(self):
        return self.source.pose(self._ids, self.name)

    def get_point(self, kind, index, representation="pose"):
        key = self.POINTS.get(kind)
        values = self.config.get(key, [])
        if not 0 <= int(index) < len(values):
            return None
        item = values[int(index)]
        if isinstance(item, dict):
            ids = self._link_ids.get(item.get("base"))
            if not ids:
                raise PerceptionUnavailable("functional point link lacks segmentation identity")
            base = self.source.pose(ids, self.name + ":" + str(item["base"]))
            local = np.asarray(item["matrix"], dtype=float).copy()
        else:
            base = self.get_pose()
            local = np.asarray(item, dtype=float).copy()
        local[:3, 3] *= np.asarray(self.config.get("scale", 1))
        matrix = base.to_transformation_matrix() @ local
        if representation == "matrix":
            return matrix
        import sapien
        import transforms3d

        q = transforms3d.quaternions.mat2quat(matrix[:3, :3])
        if representation == "list":
            return [*matrix[:3, 3].tolist(), *q.tolist()]
        if representation == "p":
            return matrix[:3, 3]
        if representation == "q":
            return q
        return sapien.Pose(matrix[:3, 3], q)

    def get_contact_point(self, index=0, representation="pose"):
        return self.get_point("contact", index, representation)

    def get_functional_point(self, index=0, representation="pose"):
        return self.get_point("functional", index, representation)

    def iter_contact_points(self, representation="list"):
        for index in range(len(self.config.get(self.POINTS.get("contact"), []))):
            yield index, self.get_contact_point(index, representation)

    def get_qpos(self):
        raise PerceptionUnavailable("articulation qpos is not observable from a segmented pose")
