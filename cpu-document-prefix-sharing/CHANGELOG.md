# Changelog

## v0.2.0 — audit and limited direct rerun

- Publish the original generated answer strings and token arrays with public question IDs and file/fixture digests.
- Add independent SQuAD rescoring and negative controls for tampered data.
- Pin exact converter revisions, weights and engine bytes; keep weights external.
- Report the limited native E1 rerun separately from original measurements.

## v0.1.0 — initial research artifact

- Document-paired archived CPU timings and output-equality indicators for two quantized model sizes.
- Deterministic cache-locality replay covering 100 traces, three capacities and four access patterns.
- Scope-limited manuscript, native benchmark sources, and offline verification.
- No raw prompt corpus, generated answers, model weights, or binary dependencies are distributed.
