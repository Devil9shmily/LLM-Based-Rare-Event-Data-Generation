# Gemini validation checklist (translated from the supplied notes)

| Dimension | Check |
|---|---|
| Format completeness | 20 frames, required fields, consecutive time indices |
| Spatial validity | Normalized x/y; positive w/h |
| Motion continuity | Teleportation, abnormal speeds or abrupt changes |
| Collision consistency | Declared collision frame versus first bounding-box contact |
| Scene semantics | MNS/SDC/CC motion relationships |
| Distance trend | Overall approach |
| Direction | Same direction for SDC; crossing for CC |
| Speed | Reasonable changes |
| TTC | Increasing collision risk over time |
| Diversity | Repetition of speed curves, directions and collision times |

This is the supplied review checklist, not an original Gemini output transcript. The historical Python validator checks the two core entities, reports approximate TTC and several warning metrics, and does not implement every checklist item as a hard gate (notably collection diversity and TTC trend). Bounding-box contact is a geometric proxy, not proof of physical impact.
