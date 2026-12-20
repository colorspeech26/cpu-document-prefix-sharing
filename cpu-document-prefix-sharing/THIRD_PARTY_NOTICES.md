# Third-party sources

| Item | Source | Treatment in this repository |
|---|---|---|
| SQuAD v1.1 | [Stanford SQuAD project](https://rajpurkar.github.io/SQuAD-explorer/) and [dataset paper](https://aclanthology.org/D16-1264/) | Source attribution, sample IDs, and sampling code. Fetch separately from Stanford; consult the upstream terms. No full passages, prompts, questions or gold answers are redistributed. Audited model outputs and token IDs are included; short generated answers may quote source spans. |
| Qwen3.5 Q4_K_M models | [0.8B conversion by bartowski](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF), [2B conversion by SoAIHQ](https://huggingface.co/SoAIHQ/Qwen3.5-2B-GGUF) | No weights included. Download separately and review upstream model terms. |
| llama.cpp | [ggml-org/llama.cpp release b11798](https://github.com/ggml-org/llama.cpp/releases/tag/b11798) | Build/runtime dependency; external headers and binary libraries not included. Retain the upstream notices if redistributing the dependency separately. |
| SGLang and related research | See [README](README.md) and [manuscript](paper/paper.zh.md) | Cited research only. No affiliation or endorsement implied. |

The numerical tables are from the experiment: derived timing records, experiment labels, equality indicators and generated workload counts. They are distinct from the original question-answering corpus.

Pinned revisions and verified SHA-256 values are in [the dependency lock](native/checksums/dependencies.lock).

The [Stanford SQuAD project](https://rajpurkar.github.io/SQuAD-explorer/) identifies its dataset download as [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The audited answer strings are model outputs, not the gold dataset, and can quote short portions of the source. Where a quoted portion is sourced from SQuAD, retain its attribution and applicable upstream terms. [Question-to-source attribution](data/audit/source_attribution.csv) lists the SQuAD question IDs and article titles as recorded in the pinned dataset; article links use those titles and are not asserted to be immutable revision URLs. This notice does not grant a license to project code or alter upstream terms.
