#!/bin/zsh
# Device tests of the native DFlash2 projections, with one process at a time.
set -eu
cd "${0:A:h:h}"
ulimit -c 0
dest="${1:-results/verify-opt-retest}"
mkdir -p "$dest/dev"
model=(models/*00001-of-00002.gguf)
draft=(models/*DFlash2*Q8_0.gguf)
[[ ${#model} = 1 && ${#draft} = 1 ]]
for capture in pairs.jsonl pairs.log selective.jsonl selective.log planned-rollback.json planned-rollback.log planned-draft-rollback.json planned-draft-rollback.log; do
    if [[ -e "$dest/$capture" ]]; then
        print -u2 "Use a fresh results directory. $dest/$capture already exists."
        exit 1
    fi
done
build/bin/q4-dense "$model[1]" --verify-pairs >"$dest/pairs.jsonl" 2>"$dest/pairs.log"
Q4_TEST_SELECTIVE=1 build/bin/q4-dense "$model[1]" --verify-pairs >"$dest/selective.jsonl" 2>"$dest/selective.log"
(
    unset Q4_BATCH_PROJECT
    export Q4_VERIFY_MV=1 Q4_VERIFY_DENSE=124 Q4_ROUTE_PLAN=1 Q4_QUEUE_DEPTH=8
    build/bin/q4-rollback "$model[1]" 5 "$draft[1]" >"$dest/planned-rollback.json" 2>"$dest/planned-rollback.log"
    sleep 4
    build/bin/q4-draft-rollback "$model[1]" "$draft[1]" >"$dest/planned-draft-rollback.json" 2>"$dest/planned-draft-rollback.log"
)
python3 -B tools/verify_sweep.py --directory "$dest/dev"
python3 -B tools/verify_report.py --directory "$dest/dev" --control "$dest/dev/base.json" --out "$dest/summary.md"
