# Reproducibility

## 1. Offline artifact check (tested)

From the repository root, run `python3 scripts/reproduce.py` with Python 3.9+ and Node.js 18+. The command validates archived paired rows and output-match indicators, recomputes aggregate latency and document-level bootstrap ranges, runs the deterministic LRU replay, and checks its output against the archived 300 records. The executable check requires neither internet nor an LLM. A GitHub Actions workflow runs the same command; it has not been run on GitHub until the repository is created.

## 2. Repeat the historical CPU measurements (separate, optional)

1. Use Linux x86-64, a C++17 compiler and Python; allocate three available, fixed CPU cores. Record CPU, ISA, OS, compiler, affinity and versions. Do not mix the replay and timing experiments.
2. Obtain the [llama.cpp b11798 release](https://github.com/ggml-org/llama.cpp/releases/tag/b11798) and two **Q4_K_M** GGUF checkpoints from the exact converters and pinned revisions listed in [dependencies.lock](../native/checksums/dependencies.lock), plus Stanford's [SQuAD v1.1 development set](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json). Verify local files against the hashes under `native/checksums/`. Do not substitute similarly named quantizations or regenerate the checksum to suppress a mismatch.
3. Follow the [native build guide](../native/README.md) to generate the fixtures and compile the two harnesses. A limited E1 rerun is documented separately in [rerun notes](RERUN.md); E2 is audited from its archived raw outputs. The offline checks do not claim hardware-independent reproduction of the quoted wall times.
4. For a meaningful replication, run multiple timing repetitions, retain paired document IDs, use the same questions and decoding settings in all arms, and report mismatches rather than discarding them. The 1.66× and 1.77× historical results are not targets that every machine must reproduce.

## Metric definitions

- Speedup = sum of baseline wall times / sum of shared wall times, paired by document. It is not the average of per-document speedups.
- EM is exact match in the archived scoring run. Token equality is assessed separately per question. Archived equality flags were derived from the exact token sequences before the raw sequences were omitted from the public package.
- Peak serialized live state is a bookkeeping quantity in MiB, not process RSS or energy.
- Replay hit rate = cache hits / requests. Replay savings = skipped document prefix tokens / all otherwise-prefilled input tokens. It is not measured latency.
- The sample of six documents is small. Bootstrap intervals describe sensitivity to the observed pairs; they are not production confidence guarantees.

See also [audit guide](AUDIT.md) for independent semantic rescoring and corruption tests.
