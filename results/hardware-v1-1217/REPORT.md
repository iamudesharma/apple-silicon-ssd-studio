# Live v1.0 qualification · M1 Pro, 16 GB · 17 December 2026

**Testing stopped by request at 21:50:33 IST.** The dispatcher exited. The peer lock was free, no inference process remained and automatic resumption is off. The host had 2,672 MiB available and 31.5 GiB of disk space free. All memory guards stayed enabled. No clock or sleep setting was changed.

**Daily choice** — Qwen4, Balanced, 16K BF16, with the same worker kept warm. Use Inkling as an optional second model for reviewed short tasks. The 20-switch test, both stress tests and all host and native checks passed. Neither model has a completed two-hour endurance run. See [the release decision](#release-decision-and-daily-use) and [reproduction notes](REPRODUCE.md).

**Release decision remains on hold.** These are hardware measurements with the existing IQ2_XXS weights and drafts. Qwen4 remains the default. Keep persistence opt-in. No production model or Metal implementation was changed during this follow-up. The [admission log](admission.jsonl) records queue activity and pressure, and [session summaries](summary.json) record complete and interrupted captures. [Earlier qualifications](../qualification/REPORT.md) cover the baseline and fallback.

## Real process turnover and resource use

[Twenty consecutive switches](switch+quiet.json) completed in 469.13 s. All 21 launches, 21 strict SSE replies and 21 typed tool calls passed. Eleven Qwen and ten Inkling loads alternated. All previous launcher and worker PIDs disappeared on each change, and none remained on shutdown. No retries, engine restarts, transport failures or host swap-outs occurred. Reclaimable memory went from 9,272 MiB to a minimum of 1,634 MiB and ended at 8,933 MiB. The sampled peak family footprint was 7.219 GB. The sum of lifetime task peaks reached 7.336 GB. Per-process Metal peak readings topped out at 5.511 GB for Qwen and 5.987 GB for Inkling. Some worker snapshots reported pressure warnings. Process exit and reclaimed system memory support cleanup. We have no independent driver-wide allocation trace. Do not add Metal bytes to physical footprint.

The [first attempt](switch.json) began at 8,243 MiB available and stopped during warmup at 354.23 MiB host swap-outs, above its 256 MiB cutoff. No workers survived. The successful sequence started from scratch after recovery. These short tests alone cannot qualify multi-hour stability.

## Coding accuracy and hardware performance

The [fixed tasks](../qualification/coding-method.md) produced ten requests per arm including the tool result. Rates pool actual fresh prompt rows or post-first-batch decode tokens over their respective timed intervals. Two short SQL responses were graded as delivered, including any unwanted Markdown. Decimal GB below uses simultaneous sampled footprint and separate peak Metal counters. All four runs recorded zero system swap-outs. Context, cache size, backend, tokenization and hardware load affect the timings.

| Run | Prefill t/s | Generation t/s | Peak physical GB | Peak Metal GB | Strict tasks |
|---|---:|---:|---:|---:|---:|
| [Qwen4 dual worker](qwen4-coding+fix/coding.json) | 90.35 | 28.38 | 6.380 | 5.511 | 6/9 |
| [Inkling dual worker](inkling-coding/coding.json) | 52.35 | 18.48 | 7.092 | 6.017 | 7/9 after checker correction |
| [Qwen native DFlash2](spec-code/coding.json) | 36.97 | 10.98 | 3.467 | 3.207 | 6/9 |
| [Qwen native serial](serial-code/coding.json) | 33.15 | 8.14 | 2.935 | 2.752 | 6/9 |

Across the ten short requests per worker, Qwen emitted 560 timed decode tokens in 19.73 s and Inkling 436 in 23.59 s. Qwen was 54% faster on this sample. The median server time to first token was 1.16 s for Qwen and 1.88 s for Inkling. Draft acceptance was 419/485 (86.4%) and 341/487 (70.0%). Peak sampled RSS was 1.821 and 1.807 GB respectively. Worker-level decode expert counters reported 59.8% and 63.4% hits and 70.73 and 105.79 GB read respectively. These last counters include worker activity outside individual requests. They measure expert data traffic, not raw NVMe transfer rates. The [earlier matched short pair](../stability/inkling-profile.md) measured 123 MB per token for Qwen and 218 MB for Inkling.

The [previous 54-input, 128-output native comparison](../verify-opt/REPORT.md) improved from 9.97 to 21.36 t/s at 6.21 GB, with 19.43 t/s pooled across seven longer requests. This round's smaller 4,096 MiB native configuration and varied short coding tasks have different cache capacity and acceptance. They do not establish a change in speed on the original benchmark.

* [Native comparison](compare-code.json) matched all ten choices, requests and usage counters with zero cache reuse at an 8,192 context, 4,096 MiB process ceiling and 640 MiB expert cache. The drafter proposed 679 tokens and accepted 427. The dual workers used Balanced, BF16 KV and a 16,384 context. Their tool follow-ups reused 224 and 160 tokens respectively. This does not measure independent full-precision accuracy.
* The [first Qwen dual attempt](qwen4-coding/coding.json) failed at the tool request. The pinned frontend [excludes the first native emission](../../.deps/research/qwen4m1/server/metrics.py#L394) from decode timing. That request emitted eight tokens initially and 31 subsequently. The checker now verifies batch accounting against the worker's interval and reported rates. The full suite was rerun with the same prompts. The original capture is retained.
* The [streak regrade](streak-check.json) corrected the bounded interpreter's rejection of Python `not xs` on a list. Inkling passed all eight examples on the original answer, changing 6/9 to 7/9. No other original failure was promoted. Both workers passed TypeScript, the two-file repair, schema and tool round trip. Both missed the exact Python trace. Qwen included unwanted prose and exhausted both SQL token budgets, although the isolated SELECTs passed both datasets. Inkling returned malformed control tags before the overlap function. No output was stripped or rewritten.
* [Host regressions](host.log) passed 174/174. [Native CTest](ctest.log) passed 7/7. These include the new first-batch, bounded-interpreter, telemetry and warmup accounting checks.

## Inkling diagnostics

At 16K with the isolated one-chunk prefill build and BF16 KV, [automatic control](control.json) generated 18.97 and 19.65 t/s on the short coding pair. [Automatic diagnostics](probe.json) measured 19.06 and 18.11. The cold replies matched. The warm replies differed in word order. [Fixed-width control](control-all.json) measured 18.68 and 18.44, [fixed-width diagnostics](probe-all.json) 18.85 and 18.58. Both fixed-width pairs matched in full choices and usage. Keep the probe isolated.

Warmup commands are validated against the pre-request counter snapshot and excluded. [Automatic trace](profile-summary.json) reconciled 254 decoded tokens over 58 commands. There were 21,644 repeated expert routes, 1,110 repeated misses and 965 cases where a prior visit in the same command also missed. Expert traffic was 55.11 GB during decode, including read-ahead. Command averages were 5.92 ms for draft GPU span, 228.85 ms for target including commit, 81.68 ms of inter-buffer gaps and 93.50 ms in demand reads. These overlap. Gaps do not establish device-wide idleness. [Fixed-width trace](profile-all.json) counted 1,261 rereads among 23,673 misses. These measurements do not justify dropping experts or changing routing.

## OpenCode on the real client

Times below use the supported event integration. Each pair is submission to flushed text / turn completion in seconds. Tool times are reported execution intervals in ms. First visible text excludes tool payloads and thinking. The client used disposable files and an unchanged independent test.

| Worker | Client startup | Diagnosis | Edit | Recall | Read, read, edit ms | Total s |
|---|---:|---:|---:|---:|---|---:|
| [Qwen native](native-session/coding-session.json) | 1.04 | 47.68 / 63.11 | 7.41 / 17.54 | 1.68 / 2.59 | 10, 4, 7 | 84.31 |
| [Qwen dual](qwen4-client/coding-session.json) | 0.71 | 14.24 / 18.27 | 8.20 / 15.52 | 1.77 / 2.19 | 7, 4, 6 | 36.72 |

Both sessions read the files, produced a working edit and returned `BILL-473,57` in the last turn. Both failed the overall strict contract. The native answer began with 12 instead of 20. The dual worker gave the correct totals on separate labeled lines. The [standalone dual edit](qwen4-client/fixture.json) passed. [Qwen protocol](qwen4-client/fidelity.json) passed 9/11 with system priority and answer-only instruction failures. No inference crash or swap-out was recorded in either three-turn session.

## Session tests and pressure refusals

[Inkling live stress](inkling-stress/session.json) reused 3,328 of 3,348 tokens on the exact repeat and return. A changed project, conversation and branch each registered zero hits with correct answers. Prefill interruption was confirmed before any generated token and after active scheduler work. Prefill and generation cancellations drained in 0.334 and 0.223 s. The ninth request returned 429. Three queued computations, post-cancel streams and the tool call passed with one worker. Peak sampled footprint was 7.703 GB, Metal 6.577 GB and host swap-outs zero.

[Qwen's first stress test](qwen4-stress/session.json) reused 4,064 tokens and showed isolated cold requests. A compression guard then interrupted branch testing. The same guard stopped the initial [damaged](inkling-damage/switch.log) and [cut](inkling-torn/switch.log) checkpoint trials and [persistent switching](prefix-switch.log). The initial [131K Qwen event test](qwen4-events131072.log) failed post-verification headroom. These attempts do not count as completed validations.

The [Qwen stress rerun](qwen4-stress+retry/session.json) completed with the revised wake handling. It reused 4,064 of 4,078 tokens on the exact repeat and return. Changed projects, conversations and both edited branches were cold. Edited answers matched separate fresh requests. Scheduler progress advanced from 224 to 225 units with zero generated tokens at disconnection. Prefill and generation cancellations drained in 0.111 and 0.219 s. The full queue returned 429. Three subsequent queued answers came back correctly as 32, 33 and 34. The recovery streams and tool check passed without restarting the worker. Peak sampled footprint was 6.481 GB, peak Metal 5.533 GB and swap-outs zero.

[Inkling restart](inkling-restore/session.json) recovered nine states and 650 KV blocks. The first request after restart reused 3,328 tokens with a disk source. The counterfactual fresh request reused zero. Both and the final replay produced `COBALT`. Worker TTFT was 0.967 s restored, 14.848 s fresh and 0.926 s on replay. Initial wall time including worker startup was 23.09 s. Peak sampled physical memory was 7.507 GB with zero swap-outs.

### Wake handling and fidelity follow-up

A request already queued or partially read could be sent after a wake to a newly loaded worker. [The switch](../../tools/switch.py) now tracks clock changes across request admission, body reads, the queue, startup and the final worker identity check. It cancels interrupted requests and reloads on demand. Three pre-fix regressions reproduced the fault. The [expanded host suite](host-wake.log) passed 177/177 after correction. No production model, kernel, expert selection or memory threshold changed.

[Cross-backend Qwen comparison](qwen-cross.json) found identical replies for 13 of 17 comparable cold payloads. Four additional requests were excluded for mismatched or reused inputs. The native and dual workers differed on system priority, answer-only output and both versions of the LRU trace. Both scored 2/4 on the original four checks and 3/4 on the clarified battery. Treat the native serial comparison as evidence about the native verifier only.

### Long-context pressure evidence

The [direct Inkling 131,072 attempt](inkling-131072.json) stopped during prefill after 600 seconds. The [Qwen 131,072 OpenCode attempt](qwen4-events131072@repeat.json) also stopped during prefill after 271 seconds. Both [Inkling](inkling-131072.log) and [Qwen](qwen4-events131072@repeat.log) recorded rapid compression shutdowns. Sampled peaks were 7.824 and 7.101 GB. Maximum system compressor occupancy was 4,330 and 4,594 MiB. Both recorded zero swap-outs and zero surviving workers. The client observer rejected another completion attempt after Qwen shut down. Neither run produced a qualified answer or latency.

A similar amount of available memory at admission can lead to different outcomes. The earlier [successful Inkling run](../dual/inkling-chunk-131k.json) started at 9,845 MiB available with 1,119 MiB compressed. This interrupted attempt started at 9,847 MiB with 2,167 MiB compressed. The prior [stock](../dual/inkling-200k.json) and [one-chunk](../dual/inkling-chunk-200k.json) 200K attempts began above 10,200 MiB and exceeded 384 MiB of swap-outs. The 9,800 MiB minimum does not guarantee successful admission through completion. Keep the existing threshold and pressure protections. Inkling needs resident active KV.

[Smaller Qwen Metal trial](qwen4-events131072+spill@quiet.json) used 6,912 MiB instead of 7,680 with the same BF16 KV, 204,800 window and 8 GiB temporary SSD quota. Its resident context plan fell to 94,193 positions. The 131,072-token cold request hit the same compression protection before emitting an answer. Sampled physical peak was 7.128 GB and compression reached 4,194 MiB. No swap-outs occurred. No benefit was demonstrated. Keep the existing default.

[Qwen simulated wake](qwen4-wake/session.json) passed with real workers. The idle group retired. During a 10,469-token prefill, seven more requests waited, the ninth was refused with 429, and all eight admitted requests ended with 503 on the simulated jump. Both old process groups disappeared. Three intentional launches yielded exactly three completed checks, with no replay or error count. The sampled peak was 6.132 GB and swap-outs zero. The first [Inkling wake](inkling-wake/switch.log) reached the idle reset but stopped during the next warmup on compression. [Inkling crash probe](inkling-crash/switch.log) also stopped on compression before the controlled interruption. [Repeat Metal regression checks](ctest-wake.log) passed 7/7.

[Inkling protocol](inkling-client/fidelity.json) passed 9/11. The system case truncated and the answer-only response failed. The [short event client](inkling-client/stream.json) saw its first text at 3.93, 7.26 and 3.93 s after each submission, with 0, 160 and 256 cached tokens. The messages contained model control tags. Transport completion cannot certify those answers. [Qwen](qwen4-client/stream.json) took 3.13, 1.21 and 1.12 s with 0, 192 and 288 cached tokens. Inkling's following [editing workflow](inkling-client/switch.log) hit the compression guard and launch refusals. Its parent session failed.

## Release decision and daily use

| Capability | Disposition at shutdown |
|---|---|
| Qwen4 dual endpoint | Recommended daily default with review of generated code. Fresh load, turnover, queue, cancellations and the standalone OpenCode edit passed. The strict three-turn contract failed. |
| Inkling 2 Mini | Optional short-context use. Fresh load, turnover, queue, cancellations and a real disk restart passed. Control-tag leakage and an interrupted OpenCode editing workflow remain. |
| Persistence | Keep opt-in. [Small Inkling seed](inkling-seed+scope/session.json) succeeded before shutdown. Qwen's independent disk restart, cross-model re-adoption, damage and truncation recovery, and configuration invalidation still require completed hardware checks. Same-worker isolation passed for both. |
| Recovery | Real Qwen workers passed simulated clock changes. Inkling's simulation was interrupted. Real sleep and wake, and controlled crash recovery on both workers remain unverified. |
| Endurance | The uninterrupted 469 s switch test is the completed turnover evidence. The 120-minute endurance test did not start. Queue wait time and interrupted runs count for zero endurance credit. |
| Long contexts | Earlier evidence below. Neither fresh 131K retry completed this time. No 200K follow-up was admitted. Inkling 200K remains outside the supported range. |
| v1.0 | **Hold for both models.** No remaining jobs are running or scheduled. |

### Previous long-context measurements

These [older direct retrieval and repair checks](../stability/REPORT.md) give generated tokens/s. They are separate from this run's coding and OpenCode measurements. Direct calls used BF16 KV on Qwen and INT8 KV on Inkling.

| Actual prompt | Qwen4 | Inkling |
|---:|---:|---:|
| 16,384 | 15.63 | 15.60, incorrect retrieval |
| 32,768 | 16.05 | 12.68 |
| 65,536 | 16.68 | 12.25 |
| 131,072 | 13.95 | 11.31 once, optional one-chunk build, peak 8.407 GB |
| 200,000 | 14.63 | No qualified output |

In the [separate previous Qwen prefix run](../prefix/REPORT.md), server first-token time at 131K fell from 465.48 s to 1.80–2.75 s for cumulative additions of 100, 250 and 500 tokens. At 200K it fell from 738.85 s to 1.87–2.90 s. The last input had 200,850 tokens. Previous stock CLI follow-ups displayed text after 12.09–15.75 s at 131K and 6.47–15.59 s at 200K. There is no new long-window incremental OpenCode result.

The ordinary launcher permits up to 204,800 total positions for Qwen, 16,384 for Inkling BF16 and 66,560 for stock Inkling INT8. The optional one-chunk Inkling INT8 build permits 135,168. Reserve room for the answer. A configured maximum does not guarantee available memory.

### Startup

From the prepared project directory, start one server when there is adequate memory. At shutdown the host was below both stock launch floors of 6,656 and 7,424 MiB. Balanced uses a 10 GB ceiling. Low, Performance and Maximum have 8, 12 and 13 GB ceilings. Automatic selects a budget at startup. The zero Inkling thinking budget is for concise tasks. Omit that flag when reasoning is desired.

```sh
python3 -B tools/switch.py --memory-profile balanced --ctx 16384 --inkling-thinking-budget 0
```

In another terminal from the same directory, start [OpenCode](../../docs/switching.md) and select `q4m1/inkling-2-mini` in the model picker when needed.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/qwen4-35b-a3b
```

For incremental terminal output through the event client, use `python3 -B tools/opencode_stream.py --model qwen4 'Explain this failure.' 'Suggest a regression test.'`. Use Control-C to stop the server. The [fallback](../stability/REPORT.md#1-changes-and-fallback) remains available. The remaining private synthetic stress and seed caches were retained for later verification.
