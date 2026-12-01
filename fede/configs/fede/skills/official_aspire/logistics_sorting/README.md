# FEDE logistics adaptation of the ASPIRE seed library

This directory contains the logistics edits that are merged directly into the
official ASPIRE working entries (`grasp`, `localize`, `transport`, and
`manipulation`). It is a source patch set, not a second active library. The
upstream files are pinned in `../seed/` and the merged working hashes are
recorded in `manifest.json`.

The adaptations are guidance only until an independent FEDE native verifier
reproduces them on the target task, robot, and seeds. They must not be added to
the released `SkillRegistry` merely because a model found the text useful.

Every logistics skill must preserve:

- the separate `world_fact` and `robot_observable` channels for offline CaP;
- the ASPIRE robot-only boundary when the `aspire_reference` profile is used;
- native actions, contacts, scanner state, and frozen task predicates as the
  only source of physical success;
- same-root recovery after a failed prefix, with no reset or teleport.

The original ASPIRE skills depend on LIBERO/Robosuite public APIs. The files
below describe the corresponding FEDE planning concepts and must be lowered
through the current EAL capability contract before execution.
