"""Meaningful host/agent boundary checks for the paper-native worker."""
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import requests

from tools.fede.aspire_native_worker import (
    PAPER_COMMIT,
    PUBLIC_FUNCTIONS,
    ROBOSUITE_COMMIT,
    check_source,
    configure_segmentation_service,
    execute_public,
    is_transport_error,
    monitor_remote_transport,
    numeric_capability_contract,
    public_api_documentation,
    public_observation,
    run_attempt,
    segmentation_endpoint,
    validate_request,
    write_artifact_manifest,
)


@pytest.mark.parametrize("endpoint", ["http://127.0.0.1:8117", "http://localhost:8117/", "http://[::1]:8117"])
def test_segmentation_endpoint_accepts_explicit_loopback_roots(endpoint):
    assert segmentation_endpoint(endpoint) == endpoint.rstrip("/")


@pytest.mark.parametrize("endpoint", ["https://127.0.0.1:8117", "http://example.com:8117", "http://127.0.0.1:8117/segment",
    "http://user:pass@127.0.0.1:8117", "http://127.0.0.1:8117?x=y", "http://127.0.0.1:8117#x", "http://127.0.0.1:99999"])
def test_segmentation_endpoint_rejects_remote_auth_and_nonroot_urls(endpoint):
    with pytest.raises(ValueError):
        segmentation_endpoint(endpoint)


def test_segmentation_adapter_is_bound_before_initialization_and_hash_checked():
    module = SimpleNamespace(SERVICE_URL="http://127.0.0.1:8114")
    metadata = {"backend": "sam3.1-modelscope", "adapter_sha256": "a" * 64, "fully_loaded": True}
    calls = []

    def get(url, **kwargs):
        calls.append((module.SERVICE_URL, url, kwargs))
        return SimpleNamespace(status_code=200, json=lambda: metadata)

    result = configure_segmentation_service({"segmentation_service_url": "http://127.0.0.1:8117"}, module=module, requester=get)
    assert calls == [("http://127.0.0.1:8117", "http://127.0.0.1:8117/metadata", {"timeout": 5., "allow_redirects": False})]
    assert result["metadata_sha256"].startswith("sha256:")
    assert result["adapter_sha256"] == "a" * 64 and not result["fallback_used"]
    with pytest.raises(ValueError, match="metadata hash changed"):
        configure_segmentation_service({"segmentation_service_url": "http://127.0.0.1:8117",
            "segmentation_metadata_hash": "sha256:" + "0" * 64}, module=module, requester=get)
    with pytest.raises(RuntimeError, match="HTTP 302"):
        configure_segmentation_service({"segmentation_service_url": "http://127.0.0.1:8117"}, module=module,
            requester=lambda *args, **kwargs: SimpleNamespace(status_code=302))


def test_camera_observation_drops_hidden_pose_and_instance_labels():
    camera = {"images": {"rgb": np.zeros((2, 2, 3), dtype=np.uint8),
                         "depth": np.ones((2, 2)), "segmentation": np.ones((2, 2))},
              "intrinsics": np.eye(3), "pose_mat": np.eye(4)}
    raw = {"agentview": camera, "robot0_robotview": camera,
           "robot0_joint_pos": np.arange(7), "hammer_poses": {"handle": np.ones(7)},
           "object-state": np.ones(8), "reward": 1, "success": True}
    public = public_observation(raw)
    assert set(public) == {"agentview", "robot0_robotview", "robot0_joint_pos"}
    assert set(public["agentview"]["images"]) == {"rgb", "depth"}
    public["robot0_joint_pos"][0] = 500
    assert raw["robot0_joint_pos"][0] == 0


@pytest.mark.parametrize("source", [
    "env.robosuite_env._check_success()", "APIS['franka']", "import os",
    "import numpy as _np", "x.__class__", "f.x = 1", "from numpy import load",
    "'{0.__globals__}'.format(get_observation)",
    "_private = 1", "x._", "import numpy as _", "def f(_private): pass",
    "def _private(): pass", "try:\n pass\nexcept Exception as _private:\n pass",
])
def test_gate_rejects_host_access(source):
    with pytest.raises(ValueError):
        check_source(source)


def test_numeric_import_and_arrays_work_but_numpy_file_access_does_not(tmp_path):
    result = execute_public("import numpy as np\nprint(float(np.linalg.norm(np.array([3., 4.]))))", {})
    assert result["program_ok"] and result["stdout"].strip() == "5.0"
    destination = tmp_path / "forbidden.npy"
    with pytest.raises(AttributeError, match="np.save"):
        check_source(f"import numpy as np\nnp.save({str(destination)!r}, [1])")
    # Dynamic aliases remain guarded when their receiver is known at runtime.
    result = execute_public(f"numeric = np\nnumeric.save({str(destination)!r}, [1])", {})
    assert not result["program_ok"] and not destination.exists()


def test_placeholder_is_allowed_for_discarded_values_and_loop_indices():
    result = execute_public("import numpy as np\na, _ = (3, 4)\n"
                            "for _ in range(2):\n a += 1\nprint(a)", {})
    assert result["program_ok"] and result["stdout"].strip() == "5"


@pytest.mark.parametrize("source, name", [
    ("np.percentile([1, 2], 50)", "np.percentile"),
    ("import numpy as numeric\nnumeric.percentile([1, 2], 50)", "numeric.percentile"),
    ("import numpy\nnumpy.random.default_rng()", "numpy.random"),
    ("np.linalg.tensorinv(np.eye(2))", "linalg.tensorinv"),
])
def test_static_numeric_capability_check_rejects_before_execution(source, name):
    with pytest.raises(AttributeError, match=name):
        check_source(source)


def test_static_check_does_not_execute_program_or_import_numeric_models(monkeypatch):
    import builtins

    original = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if name.split(".")[0] in {"numpy", "aspire", "robosuite", "torch", "jax"}:
            raise AssertionError(f"static check imported {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    check_source("import numpy as numeric\nnumeric.linalg.svd([[1.]])\n"
                 "raise RuntimeError('policy must never execute in static check')")
    with pytest.raises(SyntaxError):
        check_source("def incomplete(")


def test_horizon_and_attempt_identity_cannot_be_silently_reused(tmp_path):
    with pytest.raises(ValueError, match="horizon"):
        validate_request({"seed": 101, "probe": True, "max_steps": 1000})
    (tmp_path / "result.json").write_text("retained evidence")
    with pytest.raises(FileExistsError):
        run_attempt({"seed": 101, "probe": True}, tmp_path)
    assert (tmp_path / "result.json").read_text() == "retained evidence"


def test_program_rejection_is_policy_failure_not_infrastructure(tmp_path):
    result = run_attempt({"seed": 101, "source": "import os"}, tmp_path)
    assert result["execution_complete"]
    assert not result["infrastructure_failure"]
    assert not result["program_ok"] and not result["native_success"]
    assert result["status"] == "program_rejected"


def test_manifest_excludes_parent_logs_that_flush_after_worker_exit(tmp_path):
    (tmp_path / "worker.log").write_text("closed worker evidence")
    for name in ("launcher.log", "outer.log"):
        (tmp_path / name).write_text("")
    write_artifact_manifest(tmp_path)
    manifest = json.loads((tmp_path / "artifact_manifest.json").read_text())
    assert [entry["path"] for entry in manifest["files"]] == ["worker.log"]
    assert {entry["path"] for entry in manifest["excluded"]} == {"launcher.log", "outer.log"}
    (tmp_path / "launcher.log").write_text("parent subprocess stdout flushed after child exit")
    assert manifest["files"][0]["size_bytes"] == len("closed worker evidence")


def test_public_prompt_is_documentation_without_upstream_solutions():
    docs = public_api_documentation()
    assert "solve_ik_arm0" in docs and "segment_sam3_text_prompt" in docs
    assert "UNPRIVILEGED_ORACLE_CODE" not in docs
    assert "oracle_code" not in docs
    assert "p_hand = p_input" in docs and "robot0-base" in docs
    assert "Column R[:,i]" in docs and "observation_steps" in docs
    for names in numeric_capability_contract().values():
        for name in names:
            assert name in docs


def test_unsupported_numeric_rejection_retains_type_without_starting_simulator(tmp_path):
    result = run_attempt({"seed": 101, "source": "np.percentile([1, 2], 50)"}, tmp_path)
    assert result["status"] == "program_rejected" and result["execution_complete"]
    assert result["error"]["type"] == "AttributeError"
    assert result["initial_state_hash"] is None
    assert not result["infrastructure_failure"]


def test_transport_classifier_follows_causes_but_not_error_message_text():
    try:
        try:
            raise requests.ConnectTimeout("service did not accept connection")
        except requests.RequestException as exc:
            raise RuntimeError("upstream request wrapper") from exc
    except RuntimeError as exc:
        assert is_transport_error(exc)
    assert not is_transport_error(RuntimeError("ConnectionError: bad policy input"))
    assert not is_transport_error(requests.HTTPError("500 invalid target"))
    result = execute_public("raise ValueError('no valid grasp found')", {})
    assert not result["program_ok"] and not result["transport_error"]


def test_recovered_request_and_valid_empty_masks_are_not_infrastructure(monkeypatch):
    responses = [requests.ConnectionError("temporarily absent"), SimpleNamespace(status_code=200, results=[])]

    def request(*args, **kwargs):
        outcome = responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(requests.Session, "request", request)
    failures = []
    with monitor_remote_transport(failures):
        try:
            requests.post("http://127.0.0.1:8114/segment")
        except requests.ConnectionError:
            pass
        assert requests.post("http://127.0.0.1:8114/segment").results == []
    assert failures == []
    assert requests.Session.request is request


@pytest.mark.parametrize("statuses, expected_failure", [
    ([500], True), ([503], True), ([500, 503, 200], False),
    ([400], False), ([422], False), ([200], False),
])
def test_swallowed_service_errors_are_infrastructure_but_client_errors_and_recovery_are_not(
    monkeypatch, statuses, expected_failure,
):
    pending = iter(statuses)

    def request(*args, **kwargs):
        response = requests.Response()
        response.status_code = next(pending)
        response.url = "http://127.0.0.1:8114/segment"
        response._content = b'{"results": []}'
        return response

    monkeypatch.setattr(requests.Session, "request", request)
    failures = []
    with monitor_remote_transport(failures):
        for _ in statuses:
            try:
                response = requests.post("http://127.0.0.1:8114/segment")
                response.raise_for_status()
                masks = response.json()["results"]
            except requests.RequestException:
                # The paper SAM3 text client hides the terminal HTTP error.
                masks = []
    assert masks == []
    assert bool(failures) is expected_failure
    if expected_failure:
        assert failures[0]["type"] == "HTTPServiceError"
        assert failures[0]["http_status"] == statuses[-1]
    assert requests.Session.request is request


@pytest.mark.parametrize("failure_mode", ["none", "connection", "http500", "http503"])
def test_recording_never_adds_observation_calls_or_changes_step_kwargs(tmp_path, monkeypatch, failure_mode):
    """Observation invokes physics forward upstream; recording must reuse results."""
    from tools.fede import aspire_native_worker as worker

    observation_calls, native_calls = [], []
    camera = {"images": {"rgb": np.zeros((4, 4, 3), dtype=np.uint8),
                         "depth": np.ones((4, 4))},
              "intrinsics": np.eye(3), "pose_mat": np.eye(4)}
    observation = {"agentview": camera, "robot0_robotview": camera,
                   "robot0_joint_pos": np.zeros(7)}

    def unavailable_request(*args, **kwargs):
        if failure_mode == "connection":
            raise requests.ConnectionError("SAM3 service not available")
        response = requests.Response()
        response.status_code = int(failure_mode.removeprefix("http"))
        response.url = "http://127.0.0.1:8114/segment"
        return response

    monkeypatch.setattr(requests.Session, "request", unavailable_request)

    class FakeEnv:
        def __init__(self, **kwargs):
            self._sim_step_count = 0
            model = SimpleNamespace(**{key: np.zeros(3) for key in (
                "body_pos", "body_quat", "geom_pos", "geom_size")})
            data = SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1))
            self.robosuite_env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data),
                                                step=self.step, close=lambda: None)

        def reset(self, **kwargs):
            return observation, {}

        def step(self, action, **kwargs):
            native_calls.append((np.array(action), kwargs))
            return {"agentview_image": camera["images"]["rgb"]}, 0, False, {}

        def get_observation(self):
            observation_calls.append(self._sim_step_count)
            return observation

        def task_completed(self):
            return False

    class FakeApi:
        def __init__(self, env, **kwargs):
            self.env = env

        def get_observation(self):
            return self.env.get_observation()

        def open_gripper(self):
            self.env.robosuite_env.step(np.zeros(16), skip_render_images=True)
            self.env._sim_step_count += 1

        def segment(self):
            # Mirror the paper SAM3 client's empty-return behavior on failure.
            if failure_mode != "none":
                try:
                    requests.post("http://127.0.0.1:8114/segment").raise_for_status()
                except requests.RequestException:
                    return []
            return []

        def functions(self):
            functions = dict.fromkeys(PUBLIC_FUNCTIONS, lambda: None)
            functions.update(get_observation=self.get_observation,
                             open_gripper_arm0=self.open_gripper,
                             segment_sam3_text_prompt=self.segment)
            return functions

    for name, exports in {
        "aspire.sim.cap.envs.simulators.robosuite_handover": {"RobosuiteHandoverEnv": FakeEnv},
        "aspire.sim.cap.integrations.franka.control_reduced_skill_library": {
            "FrankaControlApiReducedSkillLibrary": FakeApi},
    }.items():
        module = ModuleType(name)
        module.__dict__.update(exports)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(worker, "git_identity", lambda path: {
        "commit": ROBOSUITE_COMMIT if path.name == "robosuite" else PAPER_COMMIT,
        "tracked_changes": "", "status": ""})
    # This fixture tests recorder/transport behavior, not simulator checkpoint
    # fidelity. The v2 checkpoint module has separate stateful contract tests.
    from tools.fede import aspire_checkpoint
    monkeypatch.setattr(aspire_checkpoint, "identity", lambda *args, **kwargs: {"synthetic": True})
    monkeypatch.setattr(aspire_checkpoint, "save_checkpoint", lambda *args, **kwargs: {
        "controller_state_hash": "synthetic-controller", "rng_hash": "synthetic-rng"})
    result = run_attempt({"seed": 101, "capture_videos": False,
                          "source": "open_gripper_arm0()\nobservation = get_observation()\nmasks = segment_sam3_text_prompt()"}, tmp_path)
    assert result["program_ok"], result
    expected_infrastructure_failure = failure_mode != "none"
    assert result["execution_complete"] is not expected_infrastructure_failure
    assert result["infrastructure_failure"] is expected_infrastructure_failure
    assert observation_calls == [1]
    assert len(native_calls) == 1 and native_calls[0][1] == {"skip_render_images": True}
    feedback = json.loads((tmp_path / "public_feedback.json").read_text())
    generation = json.loads((tmp_path / "generation_feedback.json").read_text())
    assert generation["information_access"]["world_fact_read"] is True
    assert set(generation["channels"]) == {"world_fact", "robot_observable", "scene_metadata", "task_context"}
    assert result["agent_profile"] == "offline_data_engine"
    assert feedback["observation_steps"]["call-0000-open_gripper_arm0"]["rgb_observed_step"] == 0
    assert feedback["observation_steps"]["after"]["rgb_observed_step"] == 1
    if expected_infrastructure_failure:
        assert result["error"]["type"] == "RemoteTransportError"
        assert feedback["infrastructure_errors"][0]["tool"] == "segment_sam3_text_prompt"
