#!/usr/bin/env bash
# Explicitly run the bounded native E1 benchmark once. No scheduler or network calls.
set -euo pipefail
export LC_ALL=C
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# != 2 ]] || [[ -z "${LLAMA_SRC:-}" ]] || [[ -z "${CORES:-}" ]]; then
  printf '%s\n' 'Usage: LLAMA_SRC=/path/to/b11798-source CORES=0-2 bash native/run_e1_once.sh DEP_DIR NEW_RUN_DIR' >&2
  exit 2
fi
SRC="$(cd -- "$LLAMA_SRC" && pwd)"
DEPS="$(cd -- "$1" && pwd)"
(cd -- "$SRC" && sha256sum --check "$ROOT/native/checksums/headers.sha256")
taskset -c "$CORES" python3 -c 'import os,sys; sys.exit(0 if len(os.sched_getaffinity(0)) == 3 else "Choose exactly three permitted CPU cores.")'

mkdir -- "$2"
RUN="$(cd -- "$2" && pwd)"
while read -r name url sha; do
  printf '%s  %s\n' "$sha" "$DEPS/$name" | sha256sum --check
done < "$ROOT/native/checksums/dependencies.lock"
mkdir "$RUN/prebuilt"
tar xzf "$DEPS/engine.tar.gz" --strip-components=1 -C "$RUN/prebuilt"
ln -s "$DEPS/squad_validation.json" "$RUN/squad_validation.json"
cd -- "$RUN"
python3 "$ROOT/native/work77.py"
python3 "$ROOT/native/work80.py"
python3 "$ROOT/scripts/audit.py" --squad "$DEPS/squad_validation.json" --fixtures "$RUN"
c++ -std=c++17 -O3 -I "$SRC/include" -I "$SRC/ggml/include" "$ROOT/native/fork77.cpp" \
    -L "$RUN/prebuilt" -Wl,--no-as-needed -l:libllama.so.0 -lggml-base -lggml -o "$RUN/fork77"
{
  date -u +%FT%TZ
  uname -srmo
  grep -m1 'model name' /proc/cpuinfo || true
  taskset -c "$CORES" sh -c 'grep Cpus_allowed_list /proc/self/status'
  c++ --version | sed -n '1p'
} > run_environment.txt
for model in small qwen; do
  LD_LIBRARY_PATH="$RUN/prebuilt" timeout 240s taskset -c "$CORES" ./fork77 "$DEPS/$model.gguf" spec77.tsv > "stage77_${model}_rows.jsonl" 2> "stage77_${model}.log"
done
python3 "$ROOT/scripts/audit.py" --squad "$DEPS/squad_validation.json" --rerun-dir "$RUN"
