---
name: logistics-pick
source_skill: aspire.grasp
status: imported_unverified
scope: logistics_sorting
---

# Logistics parcel pick

**Trigger:** a parcel is localized but the first grasp or lift does not produce
native contact, stable attachment, or the expected object motion.

Use the official staged pre-grasp → grasp → lift → re-observe skeleton. Adapt
the grasp frame and approach direction from the measured parcel geometry and
the robot-specific reach envelope; do not copy LIBERO/Panda offsets. Prefer a
small set of distinct, collision-safe grasp hypotheses over repeated retries
of one pose. Treat a completed command as an attempt only until native contact
and post-lift evidence confirm the parcel moved with the robot.

Record grasp candidates, contact/hand state, lift result, and target identity in
the primitive trace. If the lift fails after a physical prefix, re-observe the
current root and repair only the remaining suffix.

**FEDE lowering:** use the declared native grasp/IK/planning capabilities and
the frozen parcel predicate. Never synthesize contact, object pose, or success
from the model response.
