"""Source-model TIAGo++ empty-hand posture for low location-label reads.

The wrists sit near base-frame [0.10, +/-0.40, 0.75] m with a 0.20 m
torso lift. These bounded joint targets are an engineering reference preset,
independent of cargo state or barcode identity. Native visibility remains a
separate acceptance gate.
"""
from __future__ import annotations

LEFT_ARM = (-0.4913544631633542, -0.7460515562041955, 1.3864353305519268,
    2.3561899999891693, 0.9053404297419725, -1.0837421236735496, 0.0)
RIGHT_ARM = (-0.4915829552915202, -0.7471361937236808, 1.3855677042162704,
    2.356189999999982, 0.8967598656395035, -1.0730196863412997, 0.0)


def low_hands_scan_targets(profile):
    """Return fresh, profile-bounded actuator targets for this source model."""
    if profile['id'] != 'pal_tiago_dual':
        raise ValueError('Low-hands scanner preset requires the TIAGo++ source model')
    targets = {'torso_lift_joint': .2, 'head_1_joint': 0., 'head_2_joint': 0.}
    for side, arm in [('left', LEFT_ARM), ('right', RIGHT_ARM)]:
        if len(profile['joint_groups'][side+'_arm']) != len(arm):
            raise ValueError('Scanner preset arm joint layout changed')
        targets.update(zip(profile['joint_groups'][side+'_arm'], arm))
        targets.update(dict.fromkeys(profile['joint_groups'][side+'_gripper'], .003))
    for name, value in targets.items():
        lower, upper = profile['joints'][name]['control_limits']
        if not lower <= value <= upper:
            raise ValueError('Scanner target outside source joint bounds: '+name)
    return targets
