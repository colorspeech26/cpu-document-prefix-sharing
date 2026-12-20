# Audit the evidence, not only the summary

The original E1 and E2 logs are in `data/audit/`. These four small JSONL files contain model-generated answer strings, ordered token IDs and original timings. E2 additionally includes a stop flag. Sample IDs link them to the official SQuAD dataset. Full prompts/passages, gold answers, weights, shared libraries and large diagnostic logs are deliberately not bundled. Some model answers quote short spans; the source dataset is credited in the third-party notices.

## No downloads

```sh
python3 scripts/reproduce.py
python3 scripts/audit.py
python3 -m unittest discover -s tests -v
```

The audit checks every archived file against its SHA-256, rejects missing or duplicate rows, and recomputes token equality from full sequences rather than trusting summary flags. For E1 this is **36 comparisons per model**: 18 against batched duplicate prefill and 18 against independent prefill. For E2 this is **48 comparisons per model**, counting both the token sequence and the stop flag. The negative controls change a file and then separately change an output with its checksum refreshed. Both changes must be rejected for the stated reason.

## Score against independently downloaded reference answers

Download [the official Stanford SQuAD dev-v1.1 JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json). Then run:

```sh
python3 scripts/audit.py --squad /path/to/squad_validation.json
```

The script verifies the dataset file hash, joins by public question ID, and independently calculates exact match and token-overlap F1. E1 reports 9/18 and 10/18 exact match for the two models; E2 uses the archived stop requirement for exact match. Note that the historical runner records answer tokens before the end marker; E1 does not claim matching unrecorded termination metadata.

## Rebuild the input and repeat the narrow CPU test

The exact engine archive, dataset, quantized weight URLs, and SHA-256 hashes are in [dependencies.lock](../native/checksums/dependencies.lock). The two GGUFs are third-party conversions of Qwen weights, not assumed interchangeable with other Q4_K_M builds. Seven C++ headers used in the rerun were also byte-for-byte verified against the upstream b11798 headers. The [native guide](../native/README.md) shows how to rebuild prompts and compile. On Linux, with both generation scripts run in the same scratch directory:

```sh
python3 scripts/audit.py --squad /path/to/squad_validation.json --fixtures /path/to/native-run
```

This checks both TSVs and their reference manifests byte-for-byte against the archived fixture hashes. For a fresh native E1 run, pass its output directory via `--rerun-dir`. Fresh timing and comparisons are reported separately from the historical rows. The manuscript numbers refer to the archived original run; a new rerun is a separate measurement, not a replacement.
