# Reproducing the guarded December hardware run

Start from this prepared checkout with the pinned IQ2_XXS targets and local drafts. [The original procedure](../qualification/REPRODUCE.md) lists all programs, client settings, prompts and prerequisites. Use one hardware job at a time on an otherwise quiet Mac. Never run two supervisors to try to increase coverage. Check that no regular server is using the models.

For a fresh run, choose unused result and synthetic cache paths. Keep at least 16 GiB free in addition to each disk cache quota. The short tests use a 256 MiB cumulative swap-out budget. Long tests use 384 MiB. The shared process monitor also enforces headroom of 768 MiB during service, the profile cap and sustained swap protection. Worker admission and runtime pressure checks still apply. A failed check has to be investigated. Keep both the stopped attempt and any complete rerun.

```sh
ulimit -c 0
OUT=$(mktemp -d "$PWD/results/live-XXXXXXXX")
P="$PWD/.deps/research/stability-$(basename "$OUT")"
Q4_TEST_OPENCODE_MOCK=1 python3 -B -Werror::ResourceWarning -m unittest discover -s tests -p 'test_*.py' -v
ctest --test-dir build --output-on-failure
```

Run the [turnover, stress, coding, long and client checks](../qualification/REPRODUCE.md) in their own empty output directories. For the small damage fixture, run these in order, stopping if any command fails. Change `M` from `qwen4` to `inkling` for the second test. Do not use this with an existing project cache. Each damage probe locks the idle source and changes only a disposable copy, then checks recovery in a second process on the repaired copy. A cut simulates loss of a payload write. The source and original model files are preserved.

```sh
set -e
M=qwen4
for phase in seed damage torn restore; do
  python3 -B tools/reliability.py --model "$M" --phase "$phase" --cache "$P-$M-small" --out "$OUT/$M-$phase"
done
python3 -B tools/reliability.py --model "$M" --phase config --cache "$P-$M-small" --restored "$OUT/$M-restore/session.json" --out "$OUT/$M-config"
python3 -B tools/reliability.py --model "$M" --phase restore --cache "$P-$M-small" --out "$OUT/$M-relaunch" --crash
python3 -B tools/reliability.py --model "$M" --phase wake --cache "$P-$M-wake" --out "$OUT/$M-wake"
```

The wake probe runs the normal model workers and injects two 120-second clock discontinuities into the disposable proxy only. It checks retirement while idle and during confirmed prefill with seven queued callers. All eight interrupted requests must return 503 without an automatic restart. A subsequent explicit request must work. This does not certify power management or Metal after actual physical sleep. See the [separate natural sleep procedure](../qualification/REPRODUCE.md#switching-and-endurance).

## Capture history

[The queue](dispatch.py) and [runner](resume.py) are local to this capture directory. [Admission records](admission.jsonl) preserve the exact argv at each start. The queue takes a single lock, checks the peer lock, disk quota, normal pressure, available memory, compression growth and a quiet swap interval. It launches the first eligible pending test, never counting time waiting as endurance. A plus suffix isolates a synthetic cache series. An at-sign labels a new attempt in the same series. Only terminal, successful captures unlock dependencies. A transport success still needs separate model answer scoring. A cooldown after a guard is followed by independent tests. Failed stages require review before a new attempt. Some generated synthetic caches were removed after the corresponding runs. Use fresh names and recreate the fixtures when reproducing tests.

To regenerate the derived measurements from the local evidence run `python3 -B results/hardware-v1-1217/collect.py`. [The summary](summary.json) retains failed entries. Sampled physical and RSS maxima are separate measurements of the worker family. Peak Metal includes shared allocations. Swap and compression counters apply to the whole computer. Generation excludes the first speculative batch. Comparisons across backends exclude reused or deduplicated inputs. Report the regraded streak separately from the original checker result.
