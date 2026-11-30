# Structured trajectory generation — reconstructed release template

Compose the five modules below. Select one category and request a batch of 20 candidates. This is a documented reconstruction, not a recovered verbatim prompt.

## Global
Generate independent rare-event sequences with 20 time steps (0–19), 3–40 vehicles including two core vehicles and background traffic. Use normalized image-plane center coordinates and positive box dimensions. Preserve identities; avoid discontinuous jumps. Vary initial conditions and event timing across sequences.

## Scene (select a category)
- MNS (`moving_to_nearly_static`): A moves toward B, which is nearly stationary.
- SDC (`same_direction_closing`): A leads, B follows along approximately the same direction with a relative speed advantage.
- CC (`crossing_conflict`): A and B travel on intersecting paths toward a shared conflict region.
Background vehicles should follow normal continuous trajectories without unintended conflicts. Vary layout and count.

## Motion
Use continuous position changes, plausible speed changes, stable size and directions consistent with the chosen category. Consult the real-data statistics for numerical ranges rather than inventing scale parameters. Use the category-specific constraints in `quality/validate_trajectories.py` when targeting its historical core-pair audit.

## Event
Start separated; develop the specified interaction progressively. Include a declared `collision_frame` corresponding to the first core-pair axis-aligned bounding-box contact. Avoid premature contact. Preserve sensible post-event motion. The historical validator expects MNS frames 16–19, SDC and CC frames 11–19 (zero-based); these are audit rules, not recovered historical prompt wording.

## Output
Return a JSON array of independent objects, each with `sequence_id`, `scenario_type`, `collision_frame`, `vehicle_A`, `vehicle_B` and background `vehicle_*` keys. Each core vehicle contains 20 ordered frame objects with fields `t`, `x`, `y`, `w`, `h`. Background tracks may cover a subset of the window; retain actual frame indices. Do not output derived velocity channels; conversion computes them. Use unique identifiers.
