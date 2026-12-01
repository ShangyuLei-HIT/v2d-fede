"""Portable constructors for adapted ASPIRE skills; native tools validate use."""
def Pose(position, quaternion_wxyz, frame):
    return dict(position=position, quaternion_wxyz=quaternion_wxyz, frame=frame)


def ArmCommand(mode, target, gripper_position=None):
    value = dict(mode=mode, target=target)
    if gripper_position is not None: value["gripper_position"] = gripper_position
    return value


def RobotAction(arms):
    return dict(arms=arms)


def MotionStrategy(ik_solver="source_lsq", trajectory_planner="interpolation", pose_planner="composed"):
    return dict(ik_solver=ik_solver, trajectory_planner=trajectory_planner, pose_planner=pose_planner)


def Trajectory(joint_positions, dt_s, joint_names, planner, collision_aware, expected_start,
               arm="primary", gripper_positions=None, embodiment=None):
    return dict(joint_positions=joint_positions, dt_s=dt_s, joint_names=joint_names, planner=planner,
                collision_aware=collision_aware, expected_start=expected_start, arm=arm,
                gripper_positions=gripper_positions, embodiment=embodiment)


def SynchronizedTrajectory(joint_positions, dt_s, joint_names, planner, collision_aware, expected_start,
                           gripper_positions=None, embodiment=None):
    return dict(joint_positions=joint_positions, dt_s=dt_s, joint_names=joint_names, planner=planner,
                collision_aware=collision_aware, expected_start=expected_start,
                gripper_positions=gripper_positions, embodiment=embodiment)


CONSTRUCTORS = {function.__name__: function for function in (
    Pose, ArmCommand, RobotAction, MotionStrategy, Trajectory, SynchronizedTrajectory)}
