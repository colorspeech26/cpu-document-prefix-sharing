# Limited native CPU rerun (E1 only)

The rerun used the exact SHA-256-verified GGUF files, llama.cpp b11798 archive and official Stanford SQuAD dataset recorded in [the lock file](../native/checksums/dependencies.lock). Regenerated fixture and reference files were byte-identical to the historical files. The execution was single-pass on an Intel Xeon Platinum 8573C, pinned to CPU IDs 0–2, with CPU-only inference and the original harness. Both models executed sequentially. Full run metadata is in [run_environment.txt](../data/rerun/run_environment.txt).

A = duplicated prefill in a batch; B = shared prefill; C = independent prefill. Times are sums over six paired documents per arm. “Same mode vs archive” uses 54 comparisons per model (3 arms × 18 questions), whereas the B versus C column has 18 comparisons. EM is independently rescored on the shared arm.

| Model | Original C/B | Rerun C→B (s) | Rerun C/B | Rerun B vs C tokens | Same mode vs archive tokens | Rerun B EM |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 1.662× | 28.75 → 17.30 | 1.662× | 18/18 | 54/54 | 9/18 |
| Qwen3.5-2B | 1.770× | 51.90 → 29.34 | 1.769× | 18/18 | 54/54 | 10/18 |

This is a replication on identical short-prefix inputs, not an external validation dataset, confidence interval across machines, or deployment benchmark. No full model rerun was done for E2; E2's historical logs were independently re-audited. No SGLang/GPU throughput comparison or P99 measurement was added. The archived results remain visible and unchanged.

```sh
python3 scripts/audit.py --squad /path/to/squad_validation.json --rerun-dir data/rerun
```

[Fresh raw rows and summary](../data/rerun/) are separate from [the historical records](../data/audit/).
