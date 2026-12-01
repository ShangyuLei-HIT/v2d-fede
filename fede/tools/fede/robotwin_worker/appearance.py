"""Pass-B scene appearance changes using an independent random stream.

Only renderer materials/textures and light colours are touched. A physical
state digest is checked immediately, and every changed property is restored
when the replay finishes (including failures and prefix returns).
"""

from __future__ import annotations

import hashlib

import numpy as np


class VisualAugmentation:
    def __init__(self, runtime, config, *, texture_factory=None):
        if not isinstance(config, dict):
            raise TypeError("visual_augmentation must be an object")
        self._restore = []
        self.receipt = {
            "schema": "fede.pass_b_scene_augmentation.v1",
            "seed": int(config.get("seed", 0)),
            "rng": "isolated_numpy_generator",
            "materials": [],
            "lights": [],
            "physics_changed": False,
        }
        rng = np.random.default_rng(self.receipt["seed"])
        before = runtime.digest()
        self.receipt["physics_digest_before"] = before
        try:
            if config.get("material", True):
                selected = set(config.get("actors", runtime.actors))
                materials = []
                seen = set()
                for name, actor in runtime.actors.items():
                    if name not in selected:
                        continue
                    native = getattr(actor, "actor", actor)
                    links = getattr(native, "get_links", list)()
                    entities = [link.entity for link in links] if links else [native]
                    for entity in entities:
                        for component in getattr(entity, "get_components", list)():
                            for shape in getattr(component, "render_shapes", ()):
                                parts = getattr(shape, "parts", ()) or [shape]
                                for part in parts:
                                    material = getattr(part, "material", None)
                                    if material is None or id(material) in seen:
                                        continue
                                    seen.add(id(material))
                                    materials.append((name, material))
                if config.get("texture", True) and texture_factory is None:
                    from sapien.render import RenderTexture2D

                    texture_factory = lambda array: RenderTexture2D(
                        array, "R8G8B8A8Unorm", srgb=True
                    )
                for name, material in materials:
                    previous = {
                        key: getattr(material, key)
                        for key in ("base_color", "base_color_texture", "roughness", "metallic")
                    }
                    previous["base_color"] = np.asarray(previous["base_color"]).copy()
                    self._restore.append((material, previous))
                    color = np.r_[rng.uniform(0.25, 1.0, 3), 1.0]
                    material.base_color = color
                    material.roughness = float(rng.uniform(0.2, 0.9))
                    material.metallic = float(rng.uniform(0.0, 0.2))
                    item = {
                        "actor": name,
                        "base_color": color.tolist(),
                        "roughness": material.roughness,
                        "metallic": material.metallic,
                    }
                    if config.get("texture", True):
                        # A repeated checker with small independent noise creates a
                        # real renderer texture, without touching physical meshes.
                        yy, xx = np.indices((64, 64))
                        pattern = ((xx // 8 + yy // 8) % 2)[..., None] * 0.25 + 0.65
                        pixels = np.empty((64, 64, 4), dtype=np.uint8)
                        pixels[..., :3] = np.clip(
                            (pattern + rng.uniform(-0.05, 0.05, (64, 64, 3))) * 255, 0, 255
                        ).astype(np.uint8)
                        pixels[..., 3] = 255
                        material.base_color_texture = texture_factory(pixels)
                        item["texture_sha256"] = (
                            "sha256:" + hashlib.sha256(pixels.tobytes()).hexdigest()
                        )
                    self.receipt["materials"].append(item)
            if config.get("lighting", True):
                scene = runtime.task.scene
                previous = np.asarray(scene.ambient_light).copy()
                self._restore.append((scene, {"ambient_light": previous}))
                ambient = rng.uniform(0.25, 0.75, 3)
                scene.set_ambient_light(ambient)
                self.receipt["lights"].append({"kind": "ambient", "color": ambient.tolist()})
                for attr in ("direction_light_lst", "point_light_lst"):
                    for light in getattr(runtime.task, attr, ()):
                        self._restore.append((light, {"color": np.asarray(light.color).copy()}))
                        color = rng.uniform(0.5, 1.5, 3)
                        light.set_color(color)
                        self.receipt["lights"].append({"kind": attr, "color": color.tolist()})
            after = runtime.digest()
            self.receipt["physics_digest_after"] = after
            self.receipt["physics_changed"] = before != after
            if before != after:
                raise RuntimeError("scene appearance augmentation changed physical state")
            self.receipt["restored"] = False
        except BaseException:
            self.restore()
            raise

    def restore(self):
        for target, values in reversed(self._restore):
            for key, value in values.items():
                setter = getattr(target, "set_" + key, None)
                if setter:
                    setter(value)
                else:
                    setattr(target, key, value)
        self._restore.clear()
        self.receipt["restored"] = True
