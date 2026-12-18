# Qwen4 and Inkling 2 Mini on the same 16 GB M1 Pro

**Start with Qwen4 at 16K, Balanced, BF16 KV** for interactive OpenCode work. It was faster at both prefill and generation and handled the two-turn change in our coding fixture. Inkling is available on the same endpoint with its own DFlash2 draft. Each passed two of four short BF16 coding tasks and the real two-file OpenCode task. These are small local regression checks. They do not establish production coding accuracy or equivalence to full-precision models.

The stock Inkling worker finished 65,536 tokens with INT8 KV. **An isolated build with a smaller prefill group completed 131,072 tokens**, including retrieval and the Python fix. Qwen4 completed all five long tasks, reaching 8.056 GB peak footprint across the sweep. No million-token input was tested. The [hashes](targets.sha256) cover all three original GGUF files.

See [setup and switching](../../docs/switching.md), [all counters and individual cases](MEASUREMENTS.md), [the native Qwen comparison](../verify-opt/REPORT.md) and [peer methodology](../dflash/REPORT.md). These paired trials use the pinned external Metal runtime. The original native C++/Objective-C++ engine remains a separate Qwen option.

## Short requests

The [Qwen4](qwen4-16k.json) and [Inkling](inkling-bf16.json) captures used the same user text at a configured 16,384-token window. Each prompt was processed in full, using distinct cache salts, temperature zero and seed 42. The two tokenizers give 54 and 46 input tokens respectively. The 512-output allowance is a ceiling. Inkling finished in 230 tokens. Rates use generated steps after the first token. TTFT and wall rate include prompt costs. All GB figures are decimal.

| Model, BF16 KV | Prompt t/s, first | First TTFT s | First / repeat decode t/s | Longer decode t/s | Longer wall t/s | Peak footprint / RSS / Metal GB | Host swap-outs MiB |
|---|---:|---:|---:|---:|---:|---|---:|
| Qwen4 | 69.53 | 0.779 | 30.46 / 30.83 | 29.72 | 28.51 | 6.709 / 1.839 / 5.511 | 79.81 |
| Inkling | 28.66 | 1.606 | 19.14 / 19.01 | 20.34 | 18.04 | 7.021 / 1.781 / 5.987 | 0.69 |

Both used the original weights. Qwen preserved its 40 routed layers with 256 experts each, shared experts, top-eight decisions and original 11,520,258,048-byte IQ4_NL lookup tensor. The downloaded Inkling GGUF contains 24 physical blocks with 128 experts each and top-eight routing. It uses its own attention, loop and tokenizer. No layer, choice or target weight was removed. The peer's adaptive verification and arithmetic can still change text. The second of the two short Qwen outputs matched the serial reference exactly. The first differed. Use the [native verifier](../verify-opt/REPORT.md) for closer reference matching.

[An uncapped reasoning trial](inkling-8g.json) at effort none consumed 126 reasoning tokens out of 128 on each of two requests and returned no visible answer. Its six-token stream had no text. Answer-only Inkling requests subsequently used `thinking_token_budget=0` and a 24-token allowance for the streaming smoke test, while the Qwen streaming test used six. The production launcher imposes no additional thinking budget by default. A separate INT8 KV run completed its short and coding tasks before the host guard stopped a long prompt.

## Coding and tools

| Test | Qwen4 BF16 KV | Inkling BF16 KV | Inkling INT8 KV |
|---|---|---|---|
| Pagination bug | Failed, returned one for empty input | Passed | Passed |
| Minimum ledger reserve | Passed | Passed | Passed |
| LRU trace | Failed | Failed | Failed |
| Tariff and follow-up revision | Both passed | Both failed | Both passed |
| Exact cases | 2/4 | 2/4 | 3/4 |
| SSE and required lookup | Both passed | Both passed | Both passed |

Pagination uses the fewest pages, including zero pages for zero entries. The prompt mentions the erroneous current result of one and can be misread. The [checker](../../tools/coding_cases.py) interprets a bounded subset of Python and compares individual inputs. Generated source is never passed to an execution shell or Python evaluator. We regraded the captured texts after supporting an unreachable literal ValueError guard and bounded loops over the tariff test inputs. The [coding-v3 results](dev/rescored-v3.json) raised Inkling BF16 from 1/4 to 2/4 and INT8 from 2/4 to 3/4. Qwen4 stayed at 2/4. The INT8 session also used a different context and memory plan. One extra passed case is insufficient evidence of a general KV quality improvement.

The [live switch check](switch.json) loaded Qwen, Inkling and Qwen again. The first streamed OK took 30.53, 31.96 and 31.12 seconds respectively, including startup. All three required calls to `lookup("main.cpp")` matched. Prior process IDs were gone before each subsequent load, and none remained after shutdown. Peak physical footprint was 7.157 GB, with 25.56 MiB of system swap-outs. The test checked worker identity, clean teardown and reuse of the same worker within a model. Each load gets a new temporary cache directory.

The real OpenCode 1.18.33 harness created two files and allowed only reads of those files. Both models read `billing.py` and `test_billing.py`, identified 20 as actual and 91 as expected, and suggested `return price * quantity`. Each used two requests. Times cover the client session after model startup. Tool reads were executed by OpenCode.

| OpenCode model | Fresh / reused input | Output | Mean TTFT s | Prompt / decode t/s | Client wall s | Footprint / RSS / Metal GB | Decode expert hits | Process reads GB/s |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| [Qwen4](qwen4-code.json) | 1190 / 768 | 218 | 2.75 | 221.60 / 21.15 | 18.56 | 6.222 / 1.732 / 5.132 | 49.0% | 3.23 |
| [Inkling](inkling-code.json) | 1154 / 736 | 172 | 4.38 | 132.27 / 15.81 | 24.31 | 6.965 / 1.889 / 5.987 | 58.5% | 3.06 |

Both OpenCode runs observed a pressure warning, nominal thermal state and zero host swap-outs. Memory peaks cover the server family, excluding OpenCode and the benchmark client. Metal and RSS overlap physical memory. Available counters measure process read traffic and backend-requested bytes, not bare NVMe bandwidth.

## Actual long inputs

The [prefix trials](../prefix/REPORT.md) separately tested repeated edits at 131,072 and 200,000 tokens through both the local API and OpenCode. The last input reached 200,850 tokens with 200,320 reused.

[The driver](../../tools/dual_bench.py) sizes a build transcript with each model's own chat count endpoint, embeds two Python sources and a release ticket halfway through the records and verifies the actual input count from the response. Log counts vary by tokenizer. The fresh trials below have zero prompt reuse and reserve 192 output tokens. Both stock sweeps used 204,800 positions. Passing requires the ticket and numbers on the first line and the corrected return statement on the next. It does not grade the free-form explanation and extra tests. This synthetic retrieval task is narrower than repository understanding.

| Actual input | Qwen4 prompt t/s · TTFT s · decode t/s | Retrieval + fix | Inkling prompt t/s · TTFT s · decode t/s | Retrieval + fix |
|---:|---|---|---|---|
| 16,384 | 334.04 · 49.05 · 15.63 | Pass | 250.27 · 65.46 · 15.60 | Failed, repeated log |
| 32,768 | 315.68 · 103.80 · 16.05 | Pass | 236.96 · 138.29 · 12.68 | Pass |
| 65,536 | 287.84 · 227.68 · 16.68 | Pass | 210.17 · 311.83 · 12.25 | Pass |
| 131,072 | 276.61 · 473.85 · 13.95 | Pass | 160.39 · 817.19 · 11.31, smaller group | Pass |
| 200,000 | 273.39 · 731.55 · 14.63 | Pass | Swap guard stopped both builds | Unscored |

[Qwen4 with BF16 KV](qwen4-context.json) used an 8 GiB temporary disk quota and a 7,680 MiB Metal ceiling on Balanced. All five requests completed with 8.056 GB sampled peak footprint, 3.355 GB peak RSS, 7.150 GB peak Metal allocation, 1,398 MiB minimum reclaimable headroom and zero host swap-outs. Startup advertised 131,057 resident positions. The 131,072-token and 200,000-token requests read 277.5 MB and 67.93 GB of spilled KV respectively. At 200K the full request took 742.20 seconds for 154 output tokens, or 0.21 outputs/s end to end. This setting has only 768 expert slots. Use it for infrequent long jobs.

### Smaller Inkling prefill groups

The [isolated build](dev/inkling-build.log) changes two host files in a temporary copy of qwen4m1. The [builder](../../tools/prepare_inkling_trial.py) checks the release identity before compilation, keeps both original Metal libraries and sets one 2,048-row prefill chunk per group for Inkling. The stock worker groups four chunks. The trial holds the expert store at the measured 2,768,762,384-byte floor, including 438,304,768 bytes of staging, 896 cache slots and all 3,072 eligible experts. Shared prefill allocation fell from 1,055,997,952 to 596,770,816 bytes. The window reservation fell from 1,445 to 485 pages. The original model, draft and INT8 KV setting are unchanged.

The [short tests and 32,768-token check](inkling-chunk-check.json) used 135,168 positions and 8,704 MiB Metal. Both 128-token strings and the entire 32K answer matched the stock INT8 worker. The latter took 143.38 s to first token versus 138.29 s on stock. The longer deduplication answer used different examples. Both [coding scores](dev/inkling-trial-rescore.json) were 3/4, and streaming and required lookup passed. The check peaked at 7.205 GB sampled footprint with zero host swap-outs. This is an optional memory optimization. Results include differences in process history, runtime scheduling, available memory and context limits.

At [131,072 uncached tokens](inkling-chunk-131k.json) the same setup produced 90 output tokens in 825.20 seconds overall. Peak footprint, RSS and Metal were 8.407, 1.819 and 7.578 GB respectively, with 1,393 MiB minimum headroom. System swap usage dropped from 1,274 to 1,258.62 MiB. Cumulative host swap-outs were 0.625 MiB. One status sample saw a pressure warning. The thermal samples were nominal.

The [separate 200,000-token retry](inkling-chunk-200k.json) used 204,800 positions and 9,600 MiB Metal. The [log](inkling-chunk-200k.log) confirms 200,000 uncached input tokens. The worker shut down during prefill with HTTP 503 after 396.19 MiB of system swap-outs exceeded the 384 MiB guard. Swap usage rose by 220.19 MiB, from 1,258.62 to 1,478.81. Sampled peak footprint was 8.942 GB, RSS 2.070 GB and minimum host headroom 1,330 MiB. The 5.364 GB Metal figure in the detailed tables is a startup snapshot only. The process stayed below the 12 GB ceiling, but host swap activity made the run unsuitable for daily use.

The [power log](dev/inkling-200k-power.txt) also shows repeated sleep and wake events after the lid closed. An idle-sleep assertion tied to the worker did not prevent lid sleep. The request ran from 22:05:50 on 16 December to 00:53:21 on 17 December, including those interruptions. The monitor recorded 1,232.73 seconds on its monotonic clock including startup. There is no valid completed prefill rate, TTFT, generation rate or accuracy result for Inkling at 200K. Neither attempt establishes a hard architectural maximum. The longest successful Inkling test remains 131,072.

### Original Inkling pressure stops

Both stock runs used the Performance profile with a 10,368 MiB Metal limit and an 11,444 MiB process limit. The planner reported 205,649 resident positions and the server advertised 204,800. Inkling keeps active KV in unified memory. The server logs confirm both input lengths and zero cached tokens. Neither stock request returned output.

- **131,072 tokens.** The [sweep log](inkling-context.log) shows request 14 started at 20:32:25. Sustained host swap-outs stopped the server at 20:39:37, about 432 seconds later, with HTTP 503. The [whole sweep](inkling-context.json) peaked at 8.620 GB sampled footprint and 1.845 GB RSS. Minimum host headroom was 1,162 MiB. The last completed request reported a 7.306 GB Metal peak. The sweep ended before submitting 200,000 tokens.
- **200,000 tokens.** A [fresh server](inkling-200k.log) started the request at 20:47:07. The [isolated attempt](inkling-200k.json) ended with HTTP 503 about 435 seconds later when cumulative host swap-outs passed the 384 MiB guard. Sampled footprint peaked at 8.632 GB and RSS at 2.027 GB. Minimum host headroom was 1,436 MiB. The only Metal snapshot, 5.754 GB at startup, cannot establish the peak during prefill.

The benchmark counts cumulative host swap-outs using 16 KiB pages. A separate monitor sampled used swap every 15 seconds over shorter intervals. The two measures cover the entire Mac, including other processes. The logs do not establish net swap growth over either full run.

| Inkling run | Whole-run swap-outs MiB | Separate monitor window | Window swap-outs MiB | Used swap at first → last sample MiB | Net change MiB |
|---|---:|---|---:|---:|---:|
| [Sweep ending at 131,072](dev/inkling-long-host.jsonl) | 1,869.56 | 20:32:57–20:39:27 | 733.50 | 1,995.94 → 2,617.44 | +621.50 |
| [Isolated 200,000](dev/inkling-200k-host.jsonl) | 451.75 | 20:47:35–20:54:20 | 31.38 | 2,662.19 → 2,629.56 | −32.63 |

The isolated run recorded another 409.50 MiB of host swap-outs after the monitor's last sample. This explains why the guard fired even though used swap had fallen during the sampled interval.

## Reproduction

The workspace retains raw responses, including incomplete attempts. The [detailed tables](MEASUREMENTS.md) also show two Inkling startup limits, one Qwen planner rejection and a tokenizer-padding retry. In a fresh directory, run these commands one at a time after checking host headroom. Paths assume the repository root.

```sh
mkdir -p results/retest-dual
python3 tools/dual_bench.py --model qwen4 --basic --coding --out results/retest-dual/qwen4-16k.json
python3 tools/dual_bench.py --model inkling --basic --coding --out results/retest-dual/inkling-bf16.json
python3 tools/switch_check.py --out results/retest-dual/switch.json
python3 tools/check_opencode.py --peer --peer-model qwen4 --ctx 16384 --debug-fixture --out results/retest-dual/qwen4-code.json
python3 tools/check_opencode.py --peer --peer-model inkling --ctx 16384 --debug-fixture --thinking-budget 0 --out results/retest-dual/inkling-code.json
python3 tools/dual_bench.py --model qwen4 --ctx 204800 --metal-mib 7680 --lengths 16384 32768 65536 131072 200000 --out results/retest-dual/qwen4-context.json
python3 tools/dual_bench.py --model inkling --ctx 204800 --memory-profile performance --metal-mib 10368 --kv-format int8 --basic --coding --lengths 16384 32768 65536 131072 200000 --out results/retest-dual/inkling-context.json
python3 tools/dual_bench.py --model inkling --ctx 204800 --memory-profile performance --metal-mib 10368 --kv-format int8 --start-mib 9800 --min-host-mib 768 --max-swapout-mib 384 --lengths 200000 --out results/retest-dual/inkling-200k.json
python3 tools/dual_report.py results/retest-dual/{qwen4-16k,inkling-bf16,qwen4-context,inkling-context,inkling-200k}.json --out results/retest-dual/MEASUREMENTS.md
python3 tools/coding_cases.py --rescore results/retest-dual/{qwen4-16k,inkling-bf16,inkling-context}.json --out results/retest-dual/rescored-v3.json
```

### Optional lower-memory Inkling retry

Use the [setup notes](../../docs/switching.md#optional-inkling-prefill-build) to build and set `TRIAL_SHA`. Use the exact SDK and pinned source recorded in the build log. Each command below starts a new worker. Run them one at a time and monitor headroom.

```sh
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL_SHA" --memory-profile performance --kv-format int8 --min-host-mib 768 --max-swapout-mib 384 --ctx 135168 --metal-mib 8704 --start-mib 7600 --basic --coding --lengths 32768 --out results/retest-dual/inkling-chunk-check.json
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL_SHA" --memory-profile performance --kv-format int8 --min-host-mib 768 --max-swapout-mib 384 --ctx 135168 --metal-mib 8704 --start-mib 9400 --lengths 131072 --out results/retest-dual/inkling-chunk-131k.json
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL_SHA" --memory-profile performance --kv-format int8 --min-host-mib 768 --max-swapout-mib 384 --ctx 204800 --metal-mib 9600 --start-mib 9800 --lengths 200000 --out results/retest-dual/inkling-chunk-200k.json
```
