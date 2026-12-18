# M1 Pro v1.0 qualification · 17 December 2026

This report records the initial checks. See the [subsequent live hardware report](../hardware-v1-1217/REPORT.md) for updated release gates and results following memory recovery.

**Hold the stable release.** Qwen4 remains the default. Its native speculative decoder matched the serial decoder on 21 uncached requests. The dual server still needs live lifecycle, endurance and persistence evidence. Inkling remains available within existing limits. Its 200K stretch test is outside release scope. No speed change, model substitution, routing change, model download or relaxed guard is included.

## Decision by feature

| Feature | Evidence and disposition |
|---|---|
| Qwen4 native DFlash2 | **Pass on the matched battery.** New serial control and previous speculative capture on the same native implementation, plus earlier device parity and rejection tests. Usable for local work. Same-backend agreement cannot establish independent reference accuracy. |
| Qwen4 on the dual endpoint | **Provisional.** Earlier requests through 200,850 input tokens succeeded. This round's [fresh startup](qwen4-stress/session.json) was refused. No new multi-hour result. |
| Inkling 2 Mini | **Provisional at short context.** [Fresh startup](inkling-stress/session.json) refused. The previous 65K and single 131K successes are useful evidence. Repeat reliability remains open. Keep the 131K build optional. |
| Model turnover, release and cancellation | **Host checks passed, device validation pending.** Real local processes with scripted responses, actual socket cancellation and simulated clock reset. Still need 20 full-model transitions, Metal release, prefill and generation cancellation, overload, crash recovery, clean restart and physical sleep/wake. |
| Persistence | **Opt-in only.** Synthetic damage, crash, recovery, isolation and quota evidence. No confirmed live disk restore, cross-model replay or clean rebuild on this host. Same-worker reuse is independently documented. |
| OpenCode | **Short native path usable.** Prior native event output and real edit passed. Client fixture checks are separate from live model performance. Expanded multi-turn tasks and long event latency need both real workers. |
| Coding and instructions | **Known model failures.** Same two protocol failures and two original coding failures with and without native drafting. No new nine-case model scores. Review generated code and run tests. |
| Endurance | **Unqualified.** The requested [20-switch, 120-minute run](switch.json) stopped before launch. Zero model endurance minutes. No long-run memory trend can be inferred. |

## New matched Qwen comparison

The [serial run](qwen-serial/session.json) used the original target, Qwen chat interface, 8,192 context, 4,096 MiB process ceiling and 640 MiB expert cache. The [previous speculative session](../stability/qwen-recheck/session.json) used the same settings with DFlash2. The [comparator](qwen-compare.json) checked payload equality except the random cache salt, zero cache reuse and zero deduplication. All **21/21** matched in visible text, separate reasoning, ordered function payloads and finish reason. This is API-level agreement. It does not assert that every logit or every other backend is identical. All three contradictory or invalid reasoning inputs returned HTTP 400 on the new serial run.

| 21 requests per mode | Prefill t/s | Decode t/s | Peak physical GB | Sampled peak RSS GB | Peak Metal GB | Host swap-outs MiB |
|---|---:|---:|---:|---:|---:|---:|
| Previous native DFlash2 | 34.79 | 11.83 | 3.488 | 3.377 | 3.207 | 0 |
| New native serial | 31.86 | 7.92 | 2.968 | 2.901 | 2.752 | 0 |

[Measurements](measurements.json) come from [this calculation](measure.py). Each run processed 4,632 input tokens and 703 post-first emissions. Rates pool the relevant token counts and phase durations. Physical peak uses lifetime task counters. Metal allocations overlap physical footprint. GB is decimal. No client process is added to the worker. DFlash2 accepted 555 of 747 draft proposals across 150 verification steps. Serial recorded no drafting. Both sessions ended cleanly with zero task swap-ins. The runs happened at different times. This small-cache mixed correctness suite cannot be compared directly with the earlier 21.36 t/s daily native benchmark or the separate 54-token coding prompt. The [previous matched frozen and rebuilt runs](../stability/REPORT.md#3-performance-and-inkling-profile) remain the build comparison.

Both modes passed 9/11 protocol checks, 2/4 original coding cases and 3/4 clarified cases. The system-priority answer ran into its token limit. The answer-only response included working. The original pagination and LRU cases failed. Clarifying empty-page behavior fixed pagination alone. These observed failures also occur without speculation. They do not isolate quantization as a cause. The [prior dual regrade](../stability/rescored-v4.json) gave 2/4 each for Qwen and Inkling BF16 KV and 3/4 for Inkling INT8 KV in a different memory plan. No quality upgrade can be inferred from that difference.

The [nine new fixed checks](coding-method.md) include bounded Python and TypeScript evaluation, read-only in-memory SQLite, debugging, a two-file repair, structured output, strict formatting and a typed tool round trip. The evaluator never runs arbitrary model-generated programs. The TypeScript subset does not certify type-checking. Both native launch attempts stopped at [2,453](native-coding/session.json) and [2,330 MiB](spec-coding/session.json) against 4,608 MiB. [Qwen](qwen4-coding/session.json) and [Inkling](inkling-coding/session.json) peer attempts stopped before loading. A blocked run carries no score.

## Memory, admission and Inkling

The first dual test saw 2,525 MiB reclaimable. The [host trace](host-while-waiting.jsonl) later recorded elevated pressure for 48/48 samples over 236.8 seconds, with 1,833–2,250 MiB reclaimable and no test model loaded. System swap in use began at 5,450 MiB, peaked at 8,227 MiB and ended at 5,520 MiB. The cumulative host page-out counter advanced by 18,017 MiB. These are distinct measures. This activity cannot be attributed to inference. No unrelated application was stopped. The sampling interval covers other host activity and small fixture tests.

The original traces show why 9,800 MiB cannot guarantee safe completion. The start column is the first measured free plus reclaimable estimate. Peak is the maximum sampled process-family footprint. Neither failed 200K request produced a qualified output.

| Existing direct capture | Start / minimum MiB | Peak GB | Host swap-outs MiB | Outcome |
|---|---:|---:|---:|---|
| [Single chunk 131,072](../dual/inkling-chunk-131k.json) | 9,845 / 1,393 | 8.407 | 0.625 | 11.31 decode t/s, retrieval and fix passed |
| [Stock 200K attempt](../dual/inkling-200k.json) | 10,227 / 1,436 | 8.632 | 451.75 | 384 MiB guard |
| [Single chunk 200K attempt](../dual/inkling-chunk-200k.json) | 10,240 / 1,330 | 8.942 | 396.19 | 384 MiB guard, sleep interruptions |

The one-chunk plan reports 5,562.90 MiB fixed runtime and 5,807.27 MiB minimum required. The minimum includes only a floor for dynamic storage. At 540,672 bytes per 32 INT8 KV positions, 4,096 pages for 131,072 tokens account for 2,112 MiB. The nominal 6,250 pages at 200K account for 3,222.66 MiB before reply space and extent rounding. These are logical plan sizes. Actual live memory includes dynamic allocations and other processes. The larger plan's resident bound of 230,225 positions does not guarantee macOS headroom. Inkling requires resident active KV. Its persistent disk tier cannot replace it. Two failed trials above the threshold cannot establish an exact new safe minimum. Keep the 9,800 MiB floor, 768 MiB reserve and 384 MiB cumulative cutoff. [131K](inkling-131072.preflight.json) and [200K](inkling-200000.preflight.json) retries were refused. Interrupted runs now fail on sample gaps over five seconds or clock divergence over two seconds.

The [Inkling investigation](inkling.md) found 83.54 resident misses per decoded token versus 84.87 for Qwen, yet 2.610 versus 1.449 MB read per miss including read-ahead. Hint generation follows physical block 17 with 18 even when the loop returns to 6. Actual impact is unknown. The separately compiled timing probe captures repeated expert misses, staging, evictions, reader waits, draft and verification spans and inter-buffer gaps. The [control](inkling-control.preflight.json) and [probe](inkling-probe.preflight.json) did not pass 6,912 MiB admission. No unmeasured prefetch, dequantization or scheduling changes entered either model's daily path.

## OpenCode and session behavior

The [last native three-turn attempt](native-session/session.json) timed out waiting for admission with 2,177 MiB of the required 4,608 MiB available. The dual qualification runner uses 6,800 MiB for short Qwen and 7,600 MiB for stock Inkling, above the production launch floors of 6,656 and 7,424 MiB. Long tests require 8,960 MiB for Qwen, 9,400 MiB for Inkling at 131K and 9,800 MiB for Inkling at 200K. Headroom is required alongside normal pressure.

The earlier [real native run](../stability/native-client/stream.json) took 0.953 s to start OpenCode. First flushed text arrived 6.419, 0.841 and 0.826 s after each submission. Turn durations were 13.836, 7.409 and 7.991 s. The [file task](../stability/native-client/fixture.json) took 0.680 s to start, 70.508 s to visible text and 88.810 s to finish. It read both files, edited the source and passed the unchanged test. That earlier capture timed receipt of tool results. The new [three-turn workflow](client-method.md) separates tool execution time, delivery, visible output and independent testing. [Qwen](qwen4-client/session.json) and [Inkling](inkling-client/session.json) live runs await memory.

[Prior Qwen same-worker evidence](../prefix/MEASUREMENTS.md) showed 1.80–2.75 s server TTFT after 131K and 1.87–2.90 s after 200K. The separate CLI runs displayed cached text after 12.09–15.75 s and 6.47–15.59 s respectively. Those are distinct from event-client timings. The new incremental tests require actual template counts, unchanged prefixes, cumulative 100, 250 and 500 token additions, stable worker identity, matching usage and visible text. Admission blocked [Qwen 131K](qwen4-stream-131072.preflight.json), [Qwen 200K](qwen4-stream-200000.preflight.json), [Inkling 131K](inkling-stream-131072.preflight.json) and [Inkling 200K](inkling-stream-200000.preflight.json). No claim of sub-four-second visibility on those windows.

## Supported configurations and daily use

| Model and KV | Total positions allowed, including output | Largest relevant prior input | Recommendation |
|---|---:|---:|---|
| Qwen4 BF16 dual | 204,800 | 200,850 with reuse, 200,000 fresh | Default 16,384. Use the long configuration only with room for the client and disk quota. |
| Inkling BF16 | 16,384 | Short coding verified | Default for ordinary use. |
| Inkling stock INT8 | 66,560 | 65,536 at 12.25 t/s | Optional. One earlier 16K retrieval answer repeated the log. |
| Inkling single chunk INT8 | 135,168 | 131,072 once | Optional hash-pinned build pending repetition. No daily 200K. |

Use Balanced at 10 decimal GB. Low allows 8 GB, Performance 12 GB and Maximum 13 GB. Automatic chooses at worker startup. Limits do not reserve memory. Low can refuse Inkling startup. The guard and full routing take priority. No disk persistence by default. Start one server from the project root when pressure is normal.

```sh
python3 -B tools/switch.py --memory-profile balanced --inkling-thinking-budget 0
```

Use another terminal for OpenCode. The explicit Inkling thinking budget is for short answer-only work. Omit it when reasoning is desired.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/qwen4-35b-a3b
```

Choose `q4m1/inkling-2-mini` in the model picker. For incremental terminal output use `python3 -B tools/opencode_stream.py --model qwen4 'Explain this failure.' 'Suggest a regression test.'`. See [context settings](../../docs/switching.md). Stop with Control-C before switching launchers. For a smaller native Qwen-only session with adequate free memory, run `python3 -B tools/run.py --dflash2 --ctx 8192 --memory-mib 4096 --cache-mib 640` and use `--ctx 8192` on the event client. The [frozen fallback](../stability/REPORT.md#1-changes-and-fallback) remains intact. Do not use it to bypass admission.

## Validation and remaining gates

**[170/170 host and integration tests](host.log) and [7/7 native device tests](ctest.log) passed.** The complete host run took 26.205 s with resource warnings treated as errors. Native fixtures took 3.63 s. The installed OpenCode client flushed text before the terminal event in all eight scripted prefix trials. It completed the three-turn read, edit and follow-up fixture with both aliases, including the independent test. The fixture uses a scripted provider and a whitespace counter. It cannot establish either model's accuracy, actual token capacity or latency. The two native fidelity captures also agreed on every request's full usage object.

The [reproduction guide](REPRODUCE.md) gives the order, private cache setup and pass criteria. The five [socket tests](sockets.log) passed, including the actual eight-slot queue, 429 on overflow and recovery after prefill disconnect. The [process fixture](../../tests/test_switch_process.py) exercised 20 alternating real process changes with synthetic responses, a simulated clock discontinuity, abrupt child exit, 44 successful requests and cleanup of all 46 fixture processes. This is host evidence. Hardware acceptance still requires both real models, Metal release observations, cancellations, worker loss, real sleep/wake, server and cache restarts, altered projects and branches, incompatible settings, damaged or truncated payload recovery and an uninterrupted two-to-four-hour run. The original [four pinned cache suites](../stability/cache-engine.log) cover storage mechanics. Actual model-backed replay remains a separate gate.
