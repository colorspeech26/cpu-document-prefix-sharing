# Public data bundle

- `cpu_pairs.json`: per-document timings in seconds for the three archived E1 modes, per-question token-match indicators against both baselines, per-model aggregate scoring and measured shared prefix lengths.
- `resident_cache.json`: archived E2 aggregates, with time, counts, output-match counts, and peak serialized state occupancy. No passages, questions, reference answers, raw token sequences or original generated answers.
- `boundary_cases.json`: archived aggregate diagnostics for versioned-document checkpoints and adaptive capacity.
- `replay_rows.json`: 300 numerical records (100 seeded traces × three capacities); no user data or external corpus. Generated end-to-end from `scripts/replay.mjs`.
- `replay_summary.csv`: summary of the synthetic replay, not an inference benchmark.

The CPU paired measurements are archival and have been reduced to publication fields. Cache simulations and numerical validation can be run from scratch. To inspect the exact questions and answer strings, regenerate the native fixtures locally from the pinned SQuAD dataset. Dataset credit: [Rajpurkar et al., EMNLP 2016](https://aclanthology.org/D16-1264/).

- `audit/`: original E1 and E2 result JSONL, including generated answer text and full output token lists, public question IDs, file SHA-256 and exact fixture SHA-256. These are separate from the compact numerical derivatives. See [audit guide](../docs/AUDIT.md).
- `rerun/`: independent rerun evidence where available, kept separate from archival records. No new sample population or system baseline is implied.
