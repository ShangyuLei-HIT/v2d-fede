---
name: logistics-localize
source_skill: aspire.localize
status: imported_unverified
scope: logistics_sorting
---

# Logistics localization and identity checks

**Trigger:** the target parcel is partly occluded, visually similar to another
parcel, or visible from only one side of the workcell.

Use the official multi-prompt and re-observation pattern from `localize.md`,
but bind every candidate to the native work order's target entity. Combine
fresh `robot_observable` evidence with the authorized offline `world_fact`
geometry in CaP; keep those channels labelled separately in the trace. Ask for
additional measured views or a scan only when the current native observation
cannot distinguish identity. Do not select the first detector result by list
order and do not turn an authored pose into a new world fact.

Before a pick, record the candidate identity, source tote/pile, measured pose,
visibility/point count, and the reason the candidate satisfies the frozen work
order. A later placement or scanner result must confirm the same entity; visual
confidence alone is not task success.

**FEDE lowering:** use the task's existing observation and knowledge/planning
capabilities. The model may request a replan, but only the native host may
advance a scan or action and return the resulting evidence.
