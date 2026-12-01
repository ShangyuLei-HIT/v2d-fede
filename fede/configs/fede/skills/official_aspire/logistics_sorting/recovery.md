---
name: logistics-recovery
source_skill: aspire.iterative-debugging
status: imported_unverified
scope: logistics_sorting
---

# Same-root logistics recovery

**Trigger:** a native command, planner, grasp, placement, scanner, or provider
step fails after the episode has already made physical progress.

Use ASPIRE's trace-guided repair loop: identify the failing primitive from its
return status and nearby observations, state one physical hypothesis, patch the
TaskProgram, and re-execute only the unresolved suffix. Preserve completed
subgoals in memory and verify them from the current native predicates before
acting again. Keep the failure trace and counterexample with the proposed
skill.

Never reset the scene, replay a completed prefix, teleport an object, alter a
grader, or treat a generated `success` value as a terminal result. A repair is
eligible for the shared library only after an independent verifier reproduces
it with native evidence on the declared scope.
