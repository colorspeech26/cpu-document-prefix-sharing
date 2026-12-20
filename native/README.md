# Native CPU benchmark sources

This directory contains original harness and fixture-sampling source files, not a server. Use the same upstream revision as the archived experiment: [llama.cpp b11798](https://github.com/ggml-org/llama.cpp/releases/tag/b11798). These build instructions are guidance for an optional native rerun; this package's verified entry point is the offline analysis.

Create a separate scratch directory. Copy this directory's C++ and Python files and checksum lists into it. Use the exact pinned URLs and hashes in [dependencies.lock](checksums/dependencies.lock). Give the downloaded checkpoints the names `small.gguf` and `qwen.gguf` and SQuAD dev-v1.1 the name `squad_validation.json`. Check the hashes:

```sh
sha256sum -c checksums/small_sha256.txt
sha256sum -c checksums/qwen_sha256.txt
sha256sum -c checksums/squad_validation.sha256
python3 work77.py
python3 work80.py
```

Set `LLAMA_SRC` to an absolute path for the source at b11798 commit `9febe63d5a379f8568bae7116a5b2ba844a4a6`. Set `LLAMA_LIBDIR` to the directory of its compatible shared CPU libraries, including `libllama.so.0`, `libggml-base.so`, `libggml.so`, and the appropriate discoverable CPU backend. The historical harness expects a relative library directory named `prebuilt`; symlink your library directory in the isolated run directory:

```sh
ln -s "$LLAMA_LIBDIR" prebuilt
for target in fork77 cache80; do
  c++ -std=c++17 -O3 -I "$LLAMA_SRC/include" -I "$LLAMA_SRC/ggml/include" \
      "$target.cpp" -L "$LLAMA_LIBDIR" -Wl,--no-as-needed \
      -l:libllama.so.0 -lggml-base -lggml -o "$target"
done
# Set CORES to three CPUs allowed by your Linux cpuset, for example 0-2.
: "${CORES:?set CORES to three permitted CPU IDs}"
for model in small qwen; do
  LD_LIBRARY_PATH="$LLAMA_LIBDIR" taskset -c "$CORES" ./fork77 "$model.gguf" spec77.tsv > "stage77_${model}_rows.jsonl"
  LD_LIBRARY_PATH="$LLAMA_LIBDIR" taskset -c "$CORES" ./cache80 "$model.gguf" spec80.tsv > "stage80_${model}_rows.jsonl"
done
python3 summary77.py
python3 summary80.py
```

For an opt-in E1-only run on Linux, `LLAMA_SRC=/absolute/path/to/b11798 CORES=0-2 bash native/run_e1_once.sh DEP_DIR NEW_RUN_DIR` uses pre-downloaded pinned dependencies, checks hashes and fixtures, and executes each model once with a 240-second cap. Run it from the repository root with a new output directory. It does not schedule future jobs or download anything. The published rerun used the equivalent explicit compile and benchmark commands; this shell wrapper is syntax-checked, not a second model rerun.

The generated fixtures and full logs are for local use and are not intended for public upload. See [third-party notices](../THIRD_PARTY_NOTICES.md) before redistribution.
