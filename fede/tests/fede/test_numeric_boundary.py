"""Security boundary regression: generated numeric code must not gain I/O/P3."""
from __future__ import annotations

import textwrap
from types import SimpleNamespace

import numpy as np
import pytest
from robotwin_worker.actors import ActorProxy, Pose
from robotwin_worker.executor import BlockExecutor
from robotwin_worker.facade import Facade

from fede_runtime.gate import check_program
from fede_runtime.safe_numpy import numeric_getattr, safe_numpy_namespace


def _program(body, helpers=""):
    return ('PROGRAM = {"schema": "fede.program.v1"}\n' + helpers
            + "def block_01_test(self):\n" + textwrap.indent(body, "    ") + "\n")


@pytest.mark.parametrize("body", [
    'np.loadtxt("PATH")',
    'reader = np.loadtxt\nreader("PATH")',
    'n = np\nreader = n.fromfile\nreader("PATH")',
    'n = [np][0]\nn.save("PATH", [1])',
    'np.zeros(2).tofile("PATH")',
    'a = np.zeros(2)\nwriter = a.dump\nwriter("PATH")',
    'np.float64(1).tofile("PATH")',
    'np.lib.npyio.DataSource().open("PATH")',
    'np.memmap("PATH", mode="w+", shape=(1,))',
    'np.fromregex("PATH", "(.)", dtype=float)',
    'np.zeros(1).ctypes.data',
    'np.zeros(1).base',
    'np.zeros(1).data',
    'a = np.zeros(1)\na.dtype = "O"',
    'np.float64.mro()',
    'self.rng.bit_generator.ctypes',
    '"{0.backend.secret}".format(self)',
    'f = "{s.backend.secret}".format_map\nf({"s": self})',
    's = self\ns.backend = None',
    's = self\ndel s.backend',
    's = self\ndel s.mem',
])
def test_gate_rejects_numeric_io_and_dynamic_attribute_bypasses(tmp_path, body, monkeypatch):
    sentinel = tmp_path / "protected.txt"
    sentinel.write_text("PRIVATE_STATE")
    source = _program(body.replace("PATH", str(sentinel)))
    assert not check_program(source).ok

    def no_io(*args, **kwargs):
        pytest.fail("generated NumPy I/O reached the real module")

    monkeypatch.setattr(np, "loadtxt", no_io)
    monkeypatch.setattr(np, "fromfile", no_io)
    monkeypatch.setattr(np, "save", no_io)
    result = BlockExecutor(Facade()).run(source)
    assert result.ok is False and result.error.startswith("code_contract:")
    assert sentinel.read_text() == "PRIVATE_STATE"


@pytest.mark.parametrize("body", [
    "n = np\nself.mem['value'] = n.empty(10)",
    "n = np\nself.mem['value'] = n.random.default_rng()",
    "n = np.linalg\nself.mem['value'] = n.linalg",
    "self.mem['value'] = np.ones(2).flat",
    "self.mem['value'] = np.dtype('float64').type",
    "self.mem['value'] = np.array([self])",
    "self.mem['value'] = np.ones(2).astype('O')",
    "self.mem['value'] = np.pad([1.], 2, mode='empty')",
    "self.mem['value'] = np.add([1.], [2.], where=False)",
    "self.mem['value'] = np.add([1.], [2.], where=False, out=(None,))",
    "s = self\nself.mem['value'] = s.backend",
    "self.mem['value'] = helper_alias(self).registry",
    "self.mem['value'] = [self][0].anchors",
    "self.mem['value'] = deepcopy(self).backend",
])
def test_runtime_guard_resolves_aliases_and_forbids_unsafe_actual_receivers(body):
    helpers = "def helper_alias(self):\n    return self\n"
    source = _program(body, helpers)
    # These examples deliberately pass the static path check, so the worker
    # must enforce capabilities on the actual runtime object.
    assert check_program(source).ok
    facade = Facade(backend=SimpleNamespace(secret="P3_ORACLE"))
    result = BlockExecutor(facade).run(source)
    assert not result.ok
    assert "value" not in facade.mem
    assert "P3_ORACLE" not in str(result)


def test_numerical_namespace_is_read_only_and_raw_arrays_are_guarded():
    namespace = safe_numpy_namespace()
    with pytest.raises(AttributeError):
        _ = namespace.loadtxt
    with pytest.raises(AttributeError):
        namespace.zeros = lambda shape: np.ones(shape)
    with pytest.raises(AttributeError):
        numeric_getattr(np.array([1.]), "tofile")
    with pytest.raises(AttributeError):
        numeric_getattr(np, "array")
    with pytest.raises(ValueError):
        numeric_getattr(np.array([object()], dtype=object), "tolist")


@pytest.mark.parametrize("source", [
    _program("def _fede_numeric_getattr(value, name):\n    return value\nself.mark('x')"),
    _program("self.mark('x')", "def helper_override(_fede_numeric_getattr):\n    pass\n"),
    _program("try:\n    int('x')\nexcept ValueError as _fede_numeric_getattr:\n    pass"),
])
def test_generated_code_cannot_shadow_internal_guard_bindings(source):
    result = check_program(source)
    assert not result.ok and any(error.rule == "G010" for error in result.errors)


def test_common_vectors_matrices_rng_and_typed_memory_still_execute():
    actor = ActorProxy("object", provider=lambda *args: Pose((1., 2., 3.)))
    facade = Facade(actors=[actor], rng=np.random.default_rng(123))
    source = _program('''n = np
v = n.array([1., 2., 3.], dtype=np.float64)
w = helper_scale(self, v)
self.mem["vector"] = w
self.mem["matrix"] = np.eye(3) @ w
self.mem["norm"] = np.linalg.norm(w)
self.mem["dot"] = np.dot(v, w)
self.mem["inverse"] = np.linalg.inv(np.diag([1., 2., 4.])).tolist()
self.mem["shape"] = np.arange(6).reshape(2, 3).T.shape
self.mem["cast"] = v.astype(np.float32).tolist()
self.mem["rng"] = self.rng.uniform(0, 1, 3)
self.mem["actor"] = self.object
self.mem["pose"] = self.object.get_pose()
self.mem["rotation"] = t3d.quaternions.quat2mat([1., 0., 0., 0.])
self.mem["label"] = f"norm={self.mem['norm']:.3f}"
self.mem["copy"] = deepcopy(self.mem["pose"])
self.mem["masked"] = np.add(v, w, where=[True, False, True], out=np.zeros(3))
''', 'def helper_scale(self, v):\n    return v * 2\n')
    source += '\ndef block_02_memory(self):\n    self.mem["saved_actor"] = self.mem["actor"].get_pose()\n'
    result = BlockExecutor(facade).run(source)
    assert result.ok, result.error
    np.testing.assert_allclose(facade.mem["vector"], [2, 4, 6])
    np.testing.assert_allclose(facade.mem["matrix"], [2, 4, 6])
    np.testing.assert_allclose(facade.mem["masked"], [3, 0, 9])
    np.testing.assert_allclose(facade.mem["inverse"], np.diag([1, .5, .25]))
    assert facade.mem["norm"] == pytest.approx(np.sqrt(56))
    assert facade.mem["dot"] == 28
    assert facade.mem["shape"] == (3, 2)
    assert facade.mem["actor"] is actor
    assert facade.mem["copy"] == facade.mem["pose"] == facade.mem["saved_actor"] == Pose((1., 2., 3.))


def test_actor_private_underlying_object_stays_unavailable_after_aliasing():
    source = _program("a = self.object\nself.mem['value'] = a._real_actor")
    assert not check_program(source).ok
    actor = ActorProxy("object", real_actor=SimpleNamespace(secret="P3_ORACLE"))
    result = BlockExecutor(Facade(actors=[actor])).run(source)
    assert not result.ok and "P3_ORACLE" not in str(result)


def test_numeric_rejection_can_be_caught_with_the_declared_api_exception():
    source = _program("try:\n    np.array([self])\nexcept ValueError:\n    self.mem['rejected'] = True")
    facade = Facade()
    result = BlockExecutor(facade).run(source)
    assert result.ok and facade.mem["rejected"] is True
