# Native tote controller protocols v1 and G1 clearance v2

Frozen content revision: tote_q14_combined_g1_clearance_rest_v2_tiago_v19_r7.
Existing v1 protocol/handoff schemas and the skill entry version remain v1.
G1 clearance recovery is a separate explicit v2 controller/request schema. The full
content and source hash are frozen per context as a separate frozenSkill_input,
with Agent/Harness, TaskProgram and physical recovery lineages recorded
separately. Validation evidence is recorded separately; this guide asserts no
physical pass.

FEDE offline Data Engine unscored short tool qualification, G1 and TIAGO only.
This is not a completed exchange, workflow, native task-success claim or a
reference ASPIRE benchmark. The complete native inventory/work order and all
frozen predicates remain unchanged; native task_success is recorded honestly.

controller_step(observation, public_task) defaults to protocol='legacy' and
keeps the full original authored controller behavior. Opt in explicitly on the
FIRST call with protocol='loaded_tote_tools_v1', repeat that mode on every
subsequent call, and never edit public_task to choose a mode. The first
controller construction locks the protocol inside the physical root.

The short mode reuses source pickup motor laws and physical guards, then hands
control to the TaskProgram for measured bilateral lift (at least .07m),
contained-cargo collision-aware planning/execution, and guarded return to the
original support. TIAGO explicitly selects a .105m qualification fork-lift goal,
disclosed by pickup_action_contract revision tiago_loaded_tools_0105m_authority_v3
with qualification_lift_target_m=.105 and legacy_lift_target_m=.15.
The lift phase alone uses torso=.3465m, a tighter .06rad IK trust region,
and a .15rad upper planning reserve on arm_left_5_joint, matching the
unchanged original compensation cap. Contact approach remains at .33m.
The original max100 IK budget, source control limits, .012m/.05rad
lift convergence guards, 8s path and 20s timeout remain unchanged.
The .105m value is a source-recipe TCP height offset above the authored
handle TCP height, not measured box lift. The action contract records
qualification_lift_target_kind=source_recipe_tcp_height_offset and
required_actual_tote_lift_m=.07. Actual tote rise is always measured
from its fresh initial native pose. TCP-to-tote relative motion includes
handle take-up/compliance; it does not establish object lift.
This declared strategy addresses sealed-q12 relative motion and wrist
motor saturation and q14 retained-branch IK residual outside the original
.05rad orientation gate at .34m torso. The legal .3465m torso endpoint restores
CPU IK reach while preserving every convergence guard; it is not a native
tracking or lift-success claim.
The preserved G1 v2 section below retains its historical V16 reference;
the current separate TIAGO qualification selects V19 and this contract. This separate
loaded_tote_tools_v1 action scope does not complete the original .15m full
exchange pickup. G1 retains its original .08m full-source pickup preflight.
The V19 TIAGO consumer requires a real .5s bilateral support-free stable
endpoint with finite three-component linear/angular velocity readback. It
validates the initial rigid pose and each observed sample before any further
stability command; the first valid sample permits the .5s window. It then
requests .02m toward the robot along fresh measured base -X;
G1 retains its existing .02m vertical tool displacement. These are requested
native actions; CPU checks do not establish executed physical progress.
The controller completing its pickup prefix is not the short program completing
its return and is not native task success. TIAGO uses only the original fold,
source approach/dock and loaded contact phases; it does not pre-plan dispatch,
replacement or barcode suffixes that this short qualification never consumes.
Legacy full exchange and complete-workflow evaluation keep the original task.

The tote_v19_tiago_lift0105_authority_retreat002 functional diagnostic
consumer supports exactly one exchange target and rejects multiple targets before any API or physical call.
The host producer selects the first original ordered_exchange_targets job and
records its detached selected_goal. That producer ordering agreement does not
establish multi-target support in this diagnostic consumer or its case gate.

In existing v1 modes, G1 additionally requests native rest recovery after actual stopped docking and
before original complete strict source pickup preflight. controller_status.request
uses schema fede.native_controller.rest_preparation_request.v1, protocol,
root-local token, job_index, pick_phase, identity, requested_time_s,
requires_action, joint_names, joint_goals and finite action constraints. The
token is namespaced by host controller instance; actual physical-root identity
comes from the SDK seal. Goals are measured joint coordinates, not motor
references or clearance certificates. nominal_rest_joint_goals retains frozen
Settings.placement.rest_arm. joint_goals explicitly selects that nominal recipe
plus preparation_offset_rad={right_shoulder_pitch_joint:-.05}: the right
shoulder pitch preparation goal is .15rad from the nominal .20rad. This
disclosed source-relative endpoint lies inside the existing host .10rad rest
envelope; it is not an exact nominal-rest claim. The nominal source recipe,
host .5s body stability, 15s deadline and complete strict four-waypoint IK
checks remain unchanged. Native collision-aware planning/execution is required
for this endpoint and its whole path.

For each requires_action token, execute exactly one existing collision-aware
move_synchronized(curobo) using its requested measured goals and limits. Existing
execution applies native reference-minus-encoder compensation once; do not add
an old offset or relabel a path motor_reference. After actual movement discard
the earlier controller command, obtain a fresh observation, and continue the
same host controller. Tokens already attempted never authorize a second attempt;
failed/uncertain attempts remain failed. The host checks fresh arms and body
height/roll/pitch/waist/velocity over a stable window, then original four-waypoint
source IK (.004m/.06rad, unchanged .08m lift). An unanswered request expires in
15 simulation seconds as protocol_request_unfulfilled. Source refusal is terminal.

Never set body poses/baseZ/waist, use prior-root coordinates or IK solutions,
reset roots/controllers, modify graders, or clear a failed status. Never lower
native predicates, legacy/full-exchange lift targets or physical guards. The
explicit TIAGO .105m short-mode qualification action goal is a separate recorded
contract; never present it as original .15m full-exchange pickup completion or
silently reduce that declared short-mode goal.
Source guidance and CPU checks establish no native grasp/collision/return pass.

## Complete G1 exchange with rest preparation

protocol='native_rest_preparation_v1' is a separate G1-only full controller mode.
It retains the entire original work order, dispatch/replacement/scanning suffixes
and native grader, with the same typed per-pick rest preparation before full
source IK. It never reports pickup as loaded_tote_tools handoff or skips the
remaining exchange. Use one native recovery per new request token and the same
fresh host checks. TIAGO rejects this full G1 recovery mode. Full multi-job
reachability remains unverified until actual native trials; do not infer task
success from the source repair or a qualification return.


## G1 loaded qualification with physical clearance recovery v2

FIRST select protocol='loaded_tote_tools_clearance_v2' and repeat it on every
controller_step. This is G1-only, offline_data_engine-only and locked per root.
It retains the original loaded pickup/handoff, tool action, original-support
return and native final evidence. The v1 handoff schema remains unchanged.
The separate tote_v17_g1_clearance_rest_v2 consumer rejects TIAGO; TIAGO keeps
the V16 .08m short lift, measured .02m inward tool goal and all original checks.

After actual stopped docking, the host selects the shortest of .30/.45/.60m
horizontal backward targets that passes its fresh source navigation map with
the actual full-robot radius and original full-source 3D straight sweep. It
executes the existing NativeNavigator velocity commands, preserves arm motor
references, and requires actual original .04m/.08rad arrival, .025m/s stop and
.5s stability. There is no baseZ assignment or pose/state teleportation. If no
candidate is legal it stops; obstacles are retained. The old dock is saved from
this fresh actual base XY/yaw, not another root's coordinates.

Only after real retreat, schema
fede.native_controller.clearance_rest_sequence_request.v2 publishes a unique
parent token and three ordered arm_stages. Stage 1 restores pitch/elbow while
keeping fresh measured shoulder roll/yaw/wrists (left pitch .20, right .07,
elbows nominal .60). Stage 2 adducts to nominal rest except right pitch .07.
Stage 3 sets final right pitch .15. nominal_rest_joint_goals retains the full
Settings recipe, with final preparation_offset_rad={right_shoulder_pitch_joint:-.05}.
All goals are measured joints. Each stage calls the existing collision-aware
move_synchronized(curobo) exactly once from actual current readback/full scene;
the v2 max_sim_seconds argument clamps path-plus-tracking command count using
the actual decoded trajectory dt before any motor action (never the requested dt alone);
hypothetical preparation requests are never execution inputs. Existing motor
offset compensation is applied once by the API. No collision geometry, joint
limits, speed/acceleration/jerk or source-native motor guards are relaxed.

This explicit v2 has a finite shared 400 native arm-command / 16 simulation
second window, 20 seconds for each real retreat/redock leg and 60 seconds from
the original request through verification. Root/task budgets remain unchanged;
v1's 300/14/15 windows are preserved and v1 is not claimed to pass. Actual
decoded/exported points, endpoint tracking commands and native-clock time are
charged to the shared arm budget. No path may be truncated to fit. Each stage
records the parent token, stage index, one attempt, exact goals, remaining
budget, execution and fresh readback. Any failure or uncertainty forbids replay
and remaining stages stop. Successful-stage ledger entries never authorize a
new attempt. The consumer reserves 20.5s for redock and host stability before
each arm call and discards the earlier host idle after actual motion.

The host then physically redocks using fresh full-source collision checks and
actual arrival/stopped windows while preserving final arm motor references.
Only after actual redock does it require original nominal .10rad arm readiness,
.10rad/s arm speed, .5s body stability and original body-span limits. It runs
the original complete four-waypoint source IK from fresh measured body and
actual tote (.004m/.06rad, unchanged .08m lift and max300 solver evaluations).
Source refusal is terminal. A consumer ledger cannot certify rest or full IK.

The preserved full315-scene hypothetical GPU prior returned 201+81+21=303
points at .04s (12.12s), exceeding v1's 300 before tracking. This supports only
the explicit v2 planning prior: real retreat, fresh scene, tracking, redock,
native contact/lift and guarded original-support return remain to be executed.
CPU geometry and hypothetical planner results do not establish physical pass.

## Information channels and downstream views

All non-legacy modes are available only to offline_data_engine and reject
reference ASPIRE/online profiles. Host handoff.initial_tote/support and final
native containment evidence are world_fact from actual PhysX/body/contact
channels, not robot sensors. Rest targets are frozen control_geometry; actual
arm/pelvis/waist readback is robot_observable with source-FK provenance. Keep
those recorded channels separate. Existing downstream online training exports
remain robot-only; a typed status does not promote teacher world facts into
robot observations or grant online callers these modes.

## Qualification return and evidence

After actual first contact with the original support, the host executes its
original release/withdraw suffix; a consumer acknowledgement cannot release it.
Fresh native containment must still include every expected product after that
suffix and after the consumer's stability windows. The return windows are
1.0s plus 0.5s: the first window is conservatively longer than Tote v11's
0.5s plus 0.5s. Original velocity (.02m/s, .1rad/s), displacement (.003m) and
rotation (.02rad) limits remain. G1's original source support-settle window is
additional real physical time, not a replacement for these checks.

The accepted explicit controller_step protocol is recorded through the existing
immutable cap.api.controller_step trace, with status='ok', error=null and
inputs.kwargs.protocol. A rejected call, absent mode or final_memory claim does
not establish the short mode. Acceptance must conservatively use the full
source scope without an accepted host trace anchored to the native root.
