from types import SimpleNamespace

import numpy as np
import pytest
from robotwin_worker.appearance import VisualAugmentation


class Scene:
    def __init__(self):
        self.ambient_light = np.ones(3) * 0.5

    def set_ambient_light(self, value):
        self.ambient_light = np.asarray(value)


def runtime():
    material = SimpleNamespace(
        base_color=np.ones(4), base_color_texture=None, roughness=0.5, metallic=0.1
    )
    component = SimpleNamespace(render_shapes=[SimpleNamespace(material=material)])
    actor = SimpleNamespace(get_components=lambda: [component])
    return SimpleNamespace(
        actors={"table": actor},
        task=SimpleNamespace(scene=Scene()),
        digest=lambda: "frozen-physics",
    ), material


def test_scene_augmentation_changes_actual_render_material_restores_and_isolates_rng():
    scene, material = runtime()
    rng_state = np.random.get_state()
    first = VisualAugmentation(scene, {"seed": 3}, texture_factory=lambda value: value)
    assert not np.array_equal(material.base_color, np.ones(4))
    assert material.base_color_texture.shape == (64, 64, 4)
    assert first.receipt["physics_changed"] is False
    assert first.receipt["physics_digest_before"] == first.receipt["physics_digest_after"]
    after = np.random.get_state()
    assert after[0] == rng_state[0] and np.array_equal(after[1], rng_state[1])
    assert after[2:] == rng_state[2:]
    first.restore()
    assert material.base_color_texture is None
    np.testing.assert_array_equal(material.base_color, np.ones(4))
    np.testing.assert_array_equal(scene.task.scene.ambient_light, np.ones(3) * 0.5)
    second = VisualAugmentation(scene, {"seed": 3}, texture_factory=lambda value: value)
    assert second.receipt["materials"] == first.receipt["materials"]
    second.restore()


def test_augmentation_rejects_any_physics_mutation_and_restores():
    scene, material = runtime()
    values = iter(["before", "after"])
    scene.digest = lambda: next(values)
    with pytest.raises(RuntimeError, match="physical state"):
        VisualAugmentation(scene, {"seed": 3}, texture_factory=lambda value: value)
    np.testing.assert_array_equal(material.base_color, np.ones(4))
