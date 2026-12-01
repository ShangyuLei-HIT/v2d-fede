"""CPU checks for profile forwarding; these do not launch a native process."""
from types import SimpleNamespace

import pytest

from fede.eal import cli
from tools.run_eal_scene_native import tote_policy_profile, tote_reference_privileges, validate_tote_worker_scope


def test_tote_cli_defaults_offline_and_forwards_explicit_reference_profile(tmp_path, monkeypatch):
    parser = cli.build_parser()
    default = parser.parse_args(["tote-run", "--output", str(tmp_path / "default")])
    assert default.agent_profile == "offline_data_engine"
    args = parser.parse_args(["tote-run", "--output", str(tmp_path / "reference"),
                              "--agent-profile", "aspire_reference", "--policy", "test:policy"])
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda command, **kwargs:
                        calls.append(command) or SimpleNamespace(returncode=0))
    assert cli.cmd_tote_run(args) == 0
    command = calls[0]
    assert command[command.index("--agent-profile") + 1] == "aspire_reference"


def test_native_tote_reference_retains_authored_controller_flat_observation():
    assert tote_policy_profile({}) == "offline_data_engine"
    assert tote_policy_profile({"agent_profile": "aspire_reference"}) == "aspire_reference"
    assert tote_policy_profile({"reference": True, "agent_profile": "offline_data_engine"}) == "online_runtime"
    assert validate_tote_worker_scope({"mode": "qualification", "reference": True}) == "qualification"


def test_g1_engineering_witness_has_explicit_native_contact_feedback():
    assert tote_policy_profile({"reference": True}, robot="g1_dex3") == "offline_data_engine"
    assert tote_policy_profile({"reference": True}, robot="pal_tiago_dual") == "online_runtime"
    assert "native_cargo_pose_and_gripper_contacts" in tote_reference_privileges("g1_dex3")
    assert "native_cargo_pose_and_gripper_contacts" not in tote_reference_privileges("pal_tiago_dual")


@pytest.mark.parametrize("robot", ["g1_dex3", "pal_tiago_dual"])
def test_engineering_profile_selection_does_not_expand_actual_aspire_inputs(robot):
    assert tote_policy_profile({"agent_profile": "aspire_reference"}, robot=robot) == "aspire_reference"


def test_aspire_map_override_is_rejected_before_simulation_app_import(tmp_path):
    from tools.run_tote_exchange_eal import main
    with pytest.raises(SystemExit) as error:
        main(["--output", str(tmp_path / "not_created"), "--agent-profile", "aspire_reference",
              "--reference-workcell-map"])
    assert error.value.code == 2
    assert not (tmp_path / "not_created").exists()
