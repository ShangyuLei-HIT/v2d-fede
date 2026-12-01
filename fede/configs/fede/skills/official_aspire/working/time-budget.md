

## FEDE Logistics Sorting Adaptation

This working entry applies to offline G1/TIAGO logistics sorting and tote exchange. Both world_fact and robot_observable are authorized, separately recorded inputs. Native physical commands and frozen task predicates remain authoritative. Treat upstream R1/Panda/OmniGibson examples below as algorithmic guidance: use the current FEDE API signatures and source robot geometry, never their dimensions, joint names, base commands, or hardware assumptions.

Read api.capabilities(), api.get_task_context(), api.get_observation(), api.get_robot_state() and api.knowledge('action_contract') first. Navigate with api.plan_navigation([x,y]) and api.navigate_to_pose(x,y,yaw). Search using current RGB-D, api.segment_text / segment_points, localize_object and fresh observations. Source IK is api.solve_ik. Request collision planning with strategy={'trajectory_planner':'curobo'} on plan_motion or plan_synchronized_motion; no interpolation fallback is collision-aware. Execute via api.execute_trajectory or native api.command. Check api.close_gripper contact completion, then separately verify actual object lift and stable placement. TIAGO uses its real differential wheels and torso; G1 retains balance control and has no independent lifting torso. No elevation platform may be added. Unreachable G1 upper totes remain inventory with an explicit skip reason.

Use the existing FEDE wall/native-step/provider budgets, root identities, repair lineage, evolutionary population and independent verifier. Global skills and outer Agent remain frozen until the development round is sealed. Formal held-out evidence cannot tune them. Record useful/wrong/misleading/not-applicable with api.report_skill_usage using the frozen skill ID/version/hash. Read complete sections using api.read_skill; a path is not disk access.

# Time budget

An episode is bounded by `MAX_STEPS` simulator ticks (30 per simulated second; 6000 = 200 s) and
by wall clock. Rough costs measured or expected on one RTX 4090:

| Call | Steps | Wall clock | Note |
|---|---|---|---|
| Isaac launch + scene load | 0 | 35–50 s with warm caches; about 190 s the first time a scene loads; +5 min shader compile on a fresh machine | outside the step budget |
| `localize_object` | 0 | 1–3 s | one SAM3 round trip |
| `turn_in_place(0.5)` (servo) | 5 (servo, measured 2026-09-12) | seconds | in place |
| `navigate_to_pose(..., "curobo")` | 100–600 | 20–60 s | includes one base plan |
| `move_to_pose` (cuRobo arm plan) | 50–400 | 5–30 s | first plan of a session warms cuRobo up (up to a minute) |
| `close_gripper` / `open_gripper` | ≤40 | 1–2 s | |
| `generate_grasps` | 0 | 2–5 s | one Contact-GraspNet round trip |

Budgets to respect inside a policy: at most 12 search turns; one standoff navigation; four
grasp attempts. A policy that spends its steps searching never reaches the grasp; when a run
ends with `step_limit`, cut an earlier block before touching the grasp.

**Every attempt replays every earlier block**, so a block's cost is paid again on each of the
attempts that follow it. A block that turns twelve times to find the object costs its steps and
seconds for the rest of the seed; once you know which turn found it, that block is the first
thing to trim in Stage 1, and in Stage 2 you cannot trim it at all.

Per attempt, a run took 45–170 s end to end on this bench; budget five minutes. At roughly two
minutes an attempt, ten learning seeds are a few hours and the twenty-five evaluation seeds are
most of a day. Plan around that and run campaigns in the background.
