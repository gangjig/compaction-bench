# Changelog

## 0.1.1 — 2026-11-28

- Spec loader strictness: `task_from_dict` now validates a step's
  `critical` and `segment` fields as strictly as `tokens`. `critical`
  must be a boolean (a string like `"false"` previously coerced to
  `True`); `segment` must be an integer (floats were silently
  truncated, and NaN raised a raw `ValueError` instead of `SpecError`).
  A non-list `checkpoints` value likewise raises `SpecError` instead of
  a raw `TypeError`. Well-formed specs are unaffected.

## 0.1.0 — 2026-11-05

Initial release.

- Bench spec model: tasks as step lists (token size, `critical` fact flags,
  conversation `segment` ids) plus checkpoints that name the facts which
  must still be available at a given step.
- Five strategies: `full`, `single-action`, `end-of-conversation`,
  `sliding-window`, `periodic-summary`. Summaries are modelled with a
  fixed token cost and a bounded fact capacity (FIFO eviction).
- Deterministic simulator reporting success, peak context, and total
  context tokens per run; aggregation ranked by success rate, then cost.
- CLI: `run`, `demo` (three built-in tasks), `strategies`; Markdown and
  JSON output; optional per-million-token price for cost estimates.
- Motivated by NVIDIA's "You don't need long context" (2026); see the
  Credits section of the README.
