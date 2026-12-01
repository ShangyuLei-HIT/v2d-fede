---
name: logistics-navigation
source_skill: aspire.transport
status: imported_unverified
scope: logistics_sorting
---

# Logistics navigation and approach-stances

**Trigger:** `PLANNING_ERROR`, collision-buffer rejection, an unreachable
standoff, or a grasp approach that works from one side but not another.

Carry over ASPIRE's waypoint and multi-angle approach idea, then enumerate the
actual FEDE approach axes and measured stances through the native planning
capabilities. Compare legality, clearance, distance, and the frozen stance
tolerance before choosing a candidate. Never assume `candidates[0]` is legal,
and never keep retuning the same rejected coordinate.

For a repair, retain the successful physical prefix and change only the failed
approach suffix. The candidate trace must contain the planner return status,
the rejected reason, the selected approach, and the native post-action state.
No textual “planned” flag or authored pose may stand in for a native terminal
action.

**FEDE lowering:** use the currently exposed `plan_navigation` and
`plan_pick_stances` capabilities where present; use `solve_ik` only as a
measured-state planning query. The native evaluator remains authoritative for
collision, contact, and task predicates.
