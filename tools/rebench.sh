#!/bin/zsh
# Capture identical workloads in separate files and keep the original comparison.
set -eu
cd "${0:A:h:h}"
dest="${1:-results/retest}"
if (( $# )); then shift; fi
bench_flags=("$@")
mkdir -p "$dest"
model=(models/*00001-of-00002.gguf)
if [[ ${#model} -ne 1 ]]; then echo "Expected one first shard"; exit 1; fi
ctest --test-dir build --output-on-failure >"$dest/ctest.log" 2>&1 || { cat "$dest/ctest.log"; exit 1; }
cat "$dest/ctest.log"
build/bin/q4-check --cpu >"$dest/reference.json"
Q4_PROJECT=1 build/bin/q4-check >"$dest/metal-final.json"
build/bin/q4-delta-test >"$dest/delta.jsonl" 2>"$dest/delta.log"
Q4_PROJECT=1 Q4_READERS=6 build/bin/q4-replay "$model[1]" >"$dest/replay-final.jsonl"
build/bin/q4-ab "$model[1]" >"$dest/ab.jsonl"
build/bin/q4-ab "$model[1]" --project >"$dest/projections.jsonl"
build/bin/q4-dense "$model[1]" >"$dest/dense.jsonl" 2>"$dest/dense.log"
build/bin/q4-dense "$model[1]" --rows >"$dest/rows.jsonl" 2>"$dest/rows.log"
build/bin/q4-dense "$model[1]" --shared >"$dest/shared.json" 2>"$dest/shared.log"
build/bin/q4-dense "$model[1]" --finish >"$dest/finish.json" 2>"$dest/finish.log"
build/bin/q4-norm >"$dest/norm.json" 2>"$dest/norm.log"
Q4_TEST_OVERLAP=1 build/bin/q4-parity "$model[1]" >"$dest/logits.json" 2>"$dest/logits.log"
cat "$dest/logits.json"
# Give macOS time to reclaim the previous process's shared Metal buffers.
# Sleep only between launches, outside all measured requests.
function run_benchmark {
    sleep 4
    python3 tools/bench.py --memory-profile low "${bench_flags[@]}" "$@"
}
run_benchmark --port 18120 --out "$dest/default.json"
run_benchmark --port 18121 --speed-only --tokens 128 --repeat 1 --out "$dest/longer.json"
run_benchmark --port 18122 --extended --memory-mib 6144 --out "$dest/extended.json"
sleep 4
python3 tools/bench.py --port 18123 --speed-only --backend cpu --memory-mib 6144 --out "$dest/cpu-6144.json"
run_benchmark --port 18124 --speed-only --memory-mib 6144 --prefetch 0 --out "$dest/demand-6144.json"
if command -v opencode >/dev/null; then
    sleep 4
    python3 tools/check_opencode.py --memory-profile low "${bench_flags[@]}" --out "$dest/opencode.json"
fi
