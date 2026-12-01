from fede_runtime.native_gate import check_native_program


def test_discarded_native_action_is_rejected_but_composed_action_is_valid():
    prefix = 'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_act(self):\n'
    bad = check_native_program(prefix + '    self.open_gripper(ArmTag("left"))\n')
    assert not bad.ok and any(error.rule == 'N001' for error in bad.errors)
    good = check_native_program(prefix + '    self.move(self.open_gripper(ArmTag("left")))\n')
    assert good.ok
    stored = check_native_program(prefix + '    action = self.open_gripper(ArmTag("left"))\n    self.move(action)\n')
    assert stored.ok


def test_native_gate_checks_metadata_and_requires_recovery_strategy():
    body = '\ndef block_01_wait(self):\n    self.delay(1)\n'
    assert not check_native_program('PROGRAM = {"schema": "fede.program.v1", "recovery_strategy": "invented"}' + body).ok
    assert not check_native_program('PROGRAM = {"schema": "fede.program.v1"}' + body, require_recovery=True).ok
    assert check_native_program('PROGRAM = {"schema": "fede.program.v1", "recovery_strategy": "regrasp"}' + body, require_recovery=True).ok
