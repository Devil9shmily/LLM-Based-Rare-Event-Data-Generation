# Feedback LLM instruction — reconstructed template

Inputs: current five-module prompt, programmatic diagnostic report (pass counts, failed sequence IDs and reasons, statistics), and target category.

Identify dominant failure types, locate affected modules, and propose specific edits. Keep unaffected requirements unchanged. Return a concise diagnosis, module-to-edit mapping, and revised prompt text for the next candidate batch. Do not edit the candidate data directly or claim that untested edits improve validity.

Mapping: structure → Global/Output; motion → Motion; interaction → Scene/Motion; incomplete event → Event; repeated configurations → Scene/Motion/Event. Use numeric evidence where available. Regenerate candidates and recompute diagnostics before accepting changes.
