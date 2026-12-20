# Document-Scoped Prefix Sharing for CPU LLM Inference

A reproducibility artifact for **same-document multi-question workloads**. We measured how much CPU inference time can be saved by prefilling an identical document once and branching into independent questions, and when cache locality makes that saving disappear.

This is a research benchmark, not a serving engine. It does not introduce prefix caching, benchmark against SGLang, or establish GPU replacement.

## Results at a glance (original run)

| CPU model | Independent prefill | Shared prefill | Speedup | Output token sequences unchanged |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B Q4_K_M | 24.07 s | 14.48 s | **1.66×** | 18/18 |
| Qwen3.5-2B Q4_K_M | 49.46 s | 27.95 s | **1.77×** | 18/18 |

Each row aggregates six SQuAD passages with three questions each on a three-thread CPU setup. Shared prefixes were **103–130 tokens**. Almost all measured savings came from prefill. The paired document-level, 20,000-resample empirical intervals versus independent prefill are approximately [1.54, 1.87] and [1.70, 1.85] for the archived analysis. Those intervals describe sensitivity to the six observed documents, not production performance. Exact match stayed at 9/18 and 10/18: unchanged model outputs are not necessarily correct.

![Median share of input prefill tokens avoided by document access pattern at a capacity of 8,192 prefix tokens](figures/locality.svg)

The chart is a **separate synthetic replay**. At the same capacity, grouping by document avoided 88.81% of input prefill tokens; cycling through all 16 documents avoided 0%. The replay does not run an LLM, measure latency, or estimate cost savings.

## Same-input rerun (v0.2.0)

We repeated the six-document, three-arm CPU test once using the same checksum-verified weights, engine and fixtures. Independent → shared wall time was **28.75 → 17.30 s (1.662×)** and **51.90 → 29.34 s (1.769×)**. Each model matched all **54/54** historical same-mode outputs at the token level. All **18/18** shared outputs per model also matched the independent arm in the new run. These are same-input results, not a held-out long-context replication. [Detailed measurements](docs/RERUN.md) and [raw rerun evidence](data/rerun/) are published separately.

## Reproduce the reported analysis

Requirements: Python 3.9+ and Node.js 18+; no package installation, network, GPU, or model weights needed.

```sh
python3 scripts/reproduce.py
```

This checks the archived paired measurements and independently reruns 100 synthetic traces (25 seeds × four access patterns) at three cache capacities. See [reproduction guide](docs/REPRODUCIBILITY.md) for native CPU reruns, [data documentation](data/README.md) for what is included, and [the manuscript](paper/paper.zh.md) for methods, negative results, and limitations.

## Audit original outputs

```sh
python3 scripts/audit.py
python3 -m unittest discover -s tests -v
```

[Audit guide](docs/AUDIT.md): full generated answer strings and token sequences, exact archived per-arm timings, public question IDs, checksum manifests and independent scoring against Stanford's pinned gold references. The package does not mirror the dataset. See [rerun notes](docs/RERUN.md) for the separate limited CPU rerun.

## Relationship to prior work

- [SGLang / RadixAttention (Zheng et al., NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html): general cross-request KV-prefix reuse.
- [Read Once, Answer Many (Zhao and Flanigan, 2026 preprint)](https://arxiv.org/abs/2611.15130): the same document multi-question workload, optimized by sharing reads in **GPU decoding** against a prefix-cache-enabled SGLang baseline. We measure **CPU prefill** under a different workload; the numbers are not directly comparable.
- [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving (Shirokikh and Nikolenko, 2026 preprint)](https://arxiv.org/abs/2605.05219): exact recurrent checkpoints for partial-prefix overlap; the prototype timing is for a representative layer group, not whole-model CPU serving.

Our contribution is a bounded paired CPU measurement, a stage-wise breakdown, and a controlled cache-locality counterexample. There is no tuned GPU/SGLang head-to-head, production P99 or cost result, or new general-purpose cache algorithm.

## Attribution and usage

See [third-party sources](THIRD_PARTY_NOTICES.md) and [citation template](CITATION.md). Third-party datasets, model weights, headers, and binary libraries are not distributed. Reuse permissions for this repository are set by its owner; this draft does not grant an open-source license.
