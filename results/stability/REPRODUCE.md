# Reproducing the stability checks

Run from the prepared workspace on the Mac. Use a new output directory and no other inference workers. The large-device probes are independent, serial runs. Do not run the next command if a guard refused startup or pressure is increasing. All models, source archives, drafts and tools used here are already local. Use Python 3.12 or newer.

## Host, templates and small Metal fixtures

```sh
mkdir results/retest-stability
D="$PWD/results/retest-stability"
Q4_TEST_OPENCODE_MOCK=1 python3 -B -Werror::ResourceWarning -m unittest discover -s tests -p 'test_*.py'
ctest --test-dir build --output-on-failure
python3 -B tools/test_peer_cache.py
python3 -B tools/peer_manifest.py
python3 -B tools/check_templates.py --out "$D/templates.json"
python3 -B tools/coding_cases.py --rescore results/dual/qwen4-16k.json results/dual/inkling-bf16.json results/dual/inkling-context.json --out "$D/rescored.json"
```

The first command group includes localhost fixtures and real OpenCode against a mock provider. `tools/test_peer_cache.py` reads pinned Git blobs and requires local Command Line Tools. If rebuilding native code, run `JOBS=2 zsh tools/build.sh` first. Use `ulimit -c 0` for local device diagnostics.

## Native Qwen

```sh
MODEL=models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
DRAFT=models/Qwen4-35B-A3B-DFlash2-attn_mix-Q8_0.gguf
Q4_TEST_OVERLAP=1 build/bin/q4-parity "$MODEL"
(
  export Q4_VERIFY_MV=1 Q4_VERIFY_DENSE=124 Q4_ROUTE_PLAN=1 Q4_QUEUE_DEPTH=8 Q4_TEST_CACHE=512
  build/bin/q4-rollback "$MODEL" 5 "$DRAFT"
  build/bin/q4-draft-rollback "$MODEL" "$DRAFT"
)
python3 -B build/before-stability/tools/bench.py --dflash2 --memory-mib 4096 --cache-mib 768 --tokens 128 --repeat 1 --extended --port 18765 --out "$D/control.json"
python3 -B tools/bench.py --dflash2 --memory-mib 4096 --cache-mib 768 --tokens 128 --repeat 1 --extended --port 18765 --out "$D/candidate.json"
python3 -B tools/reliability.py --model qwen4 --phase native-client --wait 300 --out "$D/client"
python3 -B tools/reliability.py --model qwen4 --phase native-fidelity --wait 300 --out "$D/spec"
python3 -B tools/reliability.py --model qwen4 --phase native-fidelity --serial --wait 300 --out "$D/serial"
python3 -B tools/fidelity_compare.py "$D/spec/fidelity.json" "$D/serial/fidelity.json" --out "$D/compare.json"
```

The first five commands above reproduce the engine settings. The recorded runs also used the [benchmark monitor](../../tools/peer_bench.py) from an external parent with a 768 MiB reserve and a 128 MiB cumulative host swap-out cutoff. See [logits](logits.guard.json), [target](rollback.guard.json), [draft](draft-rollback.guard.json), [control](control-run.guard.json) and [candidate](candidate-run.guard.json). The reliability runner includes this monitor. Compare only noncached, identical requests and inspect the individual replies. Serial and speculative decoding on the same native backend differ in the draft setting. The client fixture runs an unchanged test after strict source validation. Generated programs in the coding battery are only interpreted by the bounded checker.

## When both full workers have headroom

These are outstanding live qualifications. A completed harness run still requires inspection of individual pass flags, telemetry and errors. Do not equate a configured context or an empty cache namespace with a successful trial.

```sh
python3 -B tools/switch_check.py --out "$D/switch.json"
python3 -B tools/reliability.py --model qwen4 --phase client --out "$D/qwen-client" --cache .deps/research/stability-client-qwen
python3 -B tools/reliability.py --model inkling --phase client --out "$D/ink-client" --cache .deps/research/stability-client-ink
```

For each of `qwen4` and `inkling`, set `M` separately. The `stress` command needs a fresh synthetic cache name. It tests branch and project isolation, cancels a stream, queues requests and checks tools. Restore must show actual cached tokens and the right answer. The damage test exclusively locks the clean idle source, validates CRC-32C and flips bits in a private disposable copy. It requires a checksum failure and a correct cold answer. The optional crash check interrupts only the private identified frontend. Do not use a daily cache here.

```sh
M=qwen4
P=".deps/research/stability-prefix-$M"
python3 -B tools/reliability.py --model "$M" --phase stress --cache "$P" --out "$D/$M-stress"
python3 -B tools/reliability.py --model "$M" --phase restore --cache "$P" --out "$D/$M-restore"
python3 -B tools/reliability.py --model "$M" --phase damage --cache "$P" --out "$D/$M-damage"
python3 -B tools/reliability.py --model "$M" --phase restore --cache "$P" --out "$D/$M-recovery" --crash
```

## Long-context qualification

Use an idle, powered Mac with the lid open. Keep host pressure checks enabled. The full tests can take many minutes. Inputs are counted through the model's template and checked against actual server usage. An interrupted request has no measured decode rate. The original 200K test is gated behind `--allow-untested-context` for Inkling only.

```sh
TRIAL=98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62
python3 -B tools/prepare_inkling_trial.py --check-only --expected-sha256 "$TRIAL"
python3 -B tools/dual_bench.py --model qwen4 --ctx 204800 --metal-mib 7680 --start-mib 8960 --min-host-mib 768 --max-swapout-mib 384 --lengths 16384 32768 65536 131072 200000 --out "$D/qwen-context.json"
python3 -B tools/dual_bench.py --model inkling --kv-format int8 --ctx 66560 --start-mib 8192 --min-host-mib 768 --max-swapout-mib 384 --lengths 16384 32768 65536 --out "$D/ink-context.json"
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL" --ctx 135168 --metal-mib 8704 --memory-profile performance --kv-format int8 --start-mib 9400 --min-host-mib 768 --max-swapout-mib 384 --lengths 131072 --out "$D/ink-131k.json"
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL" --allow-untested-context --ctx 204800 --metal-mib 9600 --memory-profile performance --kv-format int8 --start-mib 9800 --min-host-mib 768 --max-swapout-mib 384 --lengths 200000 --out "$D/ink-200k.json"
```

Use `--prefix` on a separate Qwen long run with `--lengths 131072 200000` to test cumulative append lengths. `--prefix-opencode` tests the stock CLI. The incremental event client is a separate path. See [previous observations](../prefix/REPORT.md).
