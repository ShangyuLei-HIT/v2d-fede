---
name: logistics-place
source_skill: aspire.grasp
status: imported_unverified
scope: logistics_sorting
---

# Logistics conveyor/bin placement

**Trigger:** the parcel is held, but placement misses the target, causes a
spill/unstable stack, or leaves scanner/terminal registration incomplete.

Carry the official lift → transport → descend → release structure. Keep the
parcel clear of walls and neighbouring parcels during transit, approach the
placement surface from an observed safe side, and release only after the
native target and scanner context are still valid. Add a short native settling
phase when the task contract requires it, then re-observe the parcel and
registration state.

The evidence must distinguish command acceptance, physical release, parcel
stability, and final work-order completion. A visible parcel near the conveyor
is not enough to claim success.
