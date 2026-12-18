# Completing qualification on an idle M1 Pro

Use this Mac's existing prepared workspace, local draft pairs and original GGUFs. The [prior procedure](../stability/REPRODUCE.md) covers preparation, target and draft rollback, full vocabulary parity and the original short benchmark. No additional downloads are required. Use one test at a time. Keep the lid open and the Mac on power. Stop on a guard or resource warning. A failed admission is an unstarted test. Choose a new capture name on a retry. Restore and damage probes require an actual successful stress run first.

```sh
ulimit -c 0
D=$(mktemp -d "$PWD/results/qualification-run-XXXXXXXX")
P="$PWD/.deps/research/stability-$(basename "$D")"
Q4_TEST_OPENCODE_MOCK=1 python3 -B -Werror::ResourceWarning -m unittest discover -s tests -p 'test_*.py'
ctest --test-dir build --output-on-failure
python3 -B results/qualification/measure.py
```

The first suite includes synthetic workers, real local sockets and the installed OpenCode client pointed at a fixture. The measurement script reads existing captures only. The following commands use real weights.

## Native Qwen

The first two commands reproduce the newly completed serial check. For a new pair, run `native-fidelity` without `--serial` too and compare its output instead of the earlier capture. The next comparison uses the nine [fixed coding tasks](coding-method.md). Check emitted choices, model scores and draft counters separately.

```sh
python3 -B tools/reliability.py --model qwen4 --phase native-fidelity --serial --out "$D/serial"
python3 -B tools/fidelity_compare.py results/stability/qwen-recheck/fidelity.json "$D/serial/fidelity.json" --out "$D/check.json"
python3 -B tools/reliability.py --model qwen4 --phase native-coding --out "$D/spec-code"
python3 -B tools/reliability.py --model qwen4 --phase native-coding --serial --out "$D/serial-code"
python3 -B tools/release_coding.py --compare "$D/spec-code" "$D/serial-code" --out "$D/code-check.json"
python3 -B tools/reliability.py --model qwen4 --phase native-session --out "$D/native-session"
```

## Switching and endurance

The first test uses the default volatile cache. It requires 21 alternating launches, checks preceding worker PIDs, checks strict SSE and a typed tool call, samples the guarded worker tree and takes Metal snapshots from the owned server. It continues in five-minute blocks with repeated mixed requests for at least two hours including the initial switches. Use 120–240 minutes. The second test explicitly enables persistence with a new, private synthetic cache. Both models must have cold first visits, adopt states on return and reproduce the previous answer with actual nonzero reused tokens.

```sh
python3 -B tools/switch_check.py --switches 20 --duration-minutes 120 --out "$D/endurance.json"
python3 -B tools/switch_check.py --switches 4 --cache "$P-switch" --out "$D/reuse.json"
```

Review the time series of footprint, RSS, compressor, swap-outs, disk reads and each worker's `memory_actual`. Compare like-for-like repeat windows. Confirm no surviving worker PIDs, guard, audit failure or retries. Process disappearance establishes ownership cleanup. A driver-level memory release claim also requires Metal and system observations. Never add overlapping Metal allocations to physical footprint. A measurement gap over five seconds or a wall/monotonic clock difference over two seconds invalidates uninterrupted runs.

For actual wake recovery, use a **separate** idle switch session, record `/status` before and after a normal sleep of more than one minute, and require a wake reset, retirement of the original process group and a correct fresh turn. Repeat with a pending turn and check it ends without an automatic replay. Do not force a system sleep during another workload. The host test simulates a clock discontinuity only.

## Cache, interruption, concurrency and clients

Set `M` once for `qwen4` and repeat for `inkling`. Use the same shell as above. `--crash` targets only the private frontend identified in the trial's own process tree. Each damage test exclusively locks an idle synthetic source, verifies its state CRCs, then alters a separate copy. One flips one bit in each occupied state. The other leaves valid records and cuts the payload file one byte short of the first complete state. This simulates an interrupted write. A successful probe must detect the corresponding damage counter, match fresh output, then restore on a further restart in the disposable copy. A live power loss is outside the simulation.

```sh
M=qwen4
C="$P-$M"
python3 -B tools/reliability.py --model "$M" --phase stress --cache "$C" --out "$D/$M-stress"
python3 -B tools/reliability.py --model "$M" --phase restore --cache "$C" --out "$D/$M-restore"
python3 -B tools/reliability.py --model "$M" --phase damage --cache "$C" --out "$D/$M-damage"
python3 -B tools/reliability.py --model "$M" --phase torn --cache "$C" --out "$D/$M-torn"
python3 -B tools/reliability.py --model "$M" --phase config --restored "$D/$M-restore/session.json" --cache "$C" --out "$D/$M-config"
python3 -B tools/reliability.py --model "$M" --phase restore --cache "$C" --out "$D/$M-recovery" --crash
python3 -B tools/reliability.py --model "$M" --phase coding --cache "$P-$M-code" --out "$D/$M-code"
python3 -B tools/reliability.py --model "$M" --phase client --cache "$P-$M-client" --out "$D/$M-client"
```

The configuration check compares automatic and fixed-width verification with the original cache still present. It requires a completed restore on that directory and rejects a hit under the changed configuration. Inspect the content, prefix counts, model identity, pressure, cancellation counters and tool checks. During prefill the test requires actual worker progress, a 429 on overflow and zero output at disconnect. It verifies the proxy and worker both register cancellation. The concurrent recovery check submits three different answer requests. Captures with a failed checker, leftovers or a guard never qualify.

## Long contexts and profiling

Use the [Inkling diagnostic pair](inkling.md) for the short, isolated instrumented comparison. Run the [incremental client checks](client-method.md) only for windows admitted and validated with direct requests. Use the original smaller prefill binary for the following direct trials. The second is a research-only stretch trial outside the supported server limit. It keeps the higher launch floor, physical cap, memory pressure checks and cumulative swap guard.

```sh
TRIAL=98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL" --kv-format int8 --memory-profile performance --ctx 135168 --metal-mib 8704 --start-mib 9400 --min-host-mib 768 --max-swapout-mib 384 --lengths 131072 --out "$D/131k.json"
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL" --kv-format int8 --memory-profile performance --ctx 204800 --metal-mib 9600 --start-mib 9800 --min-host-mib 768 --max-swapout-mib 384 --allow-untested-context --lengths 200000 --out "$D/200k.json"
```

Verify actual counted input, ticket 641783, broken total 20, expected 91 and a multiplication fix. Report output cutoffs separately. Require a stable worker identity throughout. Do not use partial runs for throughput, accuracy or a higher release window.
