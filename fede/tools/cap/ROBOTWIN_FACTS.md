# RoboTwin fact check (ea8b211)

The v2 specification was checked against the read-only checkout at
`renference/code/RoboTwin-2.0`, commit `ea8b211`.  The lifecycle, 250 Hz scene,
CuRobo table-only world, sticky `plan_success`, native action fields, two-pass
replay pipeline, and API counts in §3 agree with source.  The exact counts and
line references are recorded in `runs/test/cap-fact-check/source_fact_report.md`.

Known source deviation: `press_stapler.play_once` has no explicit mid-program
`check_success()` call.  Its `stage_success_tag` predicate is still checked by
RoboTwin's per-tick `take_action`; the worker therefore monitors it every tick.
