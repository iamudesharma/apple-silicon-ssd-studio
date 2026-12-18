# Fused decode and asynchronous Metal encoding on M1 Pro

**The 128-token request reached 9.79 generated tokens/s at 5.55 GB peak footprint.** The [previous run](../verified/REPORT.md) reached 9.97. The 54-token prompt processed at 23.59 tokens/s. At 102.11 ms per generated token the new path still needs to save 52.11 ms to reach 20 tokens/s. This is the non-speculative control for the DFlash2 experiments.

The tests used the 16 GB M1 Pro on 16 December 2026 and both original UD-IQ2_XXS GGUF shards on the internal SSD. Context was 4,096, batch 32, one sequence, six readers, a 4,096 MiB adaptive expert ceiling, and eight prefetch candidates except for the demand control. Each request used the same Python prompt with no reuse, temperature zero and seed 42. The first token is produced during prompt processing. Rates use 62 actual decode steps for two 32-token responses, or 127 for one 128-token response. Tests ran sequentially. This [binary manifest](binaries.sha256) records the build before adding the optional drafter.

## Same five workloads

The [comparison with the previous build](comparison.json) and [comparison with the original 65.73 ms profile build](original-comparison.json) validate settings, counters, memory and text. Changes in this table are relative to the previous build. All GB values are decimal.

| Workload | Cap MiB | Prompt tokens/s | Decode tokens/s | Change | Peak footprint GB | Peak RSS GB | System swap-out pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](cpu-6144.json) | 6144 | 5.06 | 3.64 | −19.0% | 4.88 | 4.47 | 0 |
| [Metal demand only](demand-6144.json) | 6144 | 16.09 | 8.15 | −8.8% | 4.38 | 4.25 | 4,188 |
| [Metal extended](extended.json) | 6144 | 30.88 | 10.74 | −2.2% | 5.97 | 5.84 | 11,864 |
| [Metal default](default.json) | 6656 | 30.05 | 10.45 | +0.5% | 5.70 | 5.61 | 0 |
| [Metal long](longer.json) | 6656 | 23.59 | 9.79 | −1.8% | 5.55 | 5.17 | 0 |

All 574 samples showed zero task swap-ins. The host did page out memory, so a swap-free host cannot be claimed. RSS and footprint are overlapping metrics. The first long [startup](longer-refused.log) stopped before inference because of low reclaimable memory. The retry used the same settings after memory became available. The [runner](../../tools/rebench.sh) now allows four seconds between launches, outside timed requests. The adaptive cache gave back space during pressure. The unchanged CPU path also slowed considerably. These historical differences cannot isolate the kernel effect.

### SSD and expert pool

Counters cover prompt and generation together. Ready hits require no outstanding read. Joined hits reuse a request still in flight. Requested throughput uses logical expert, token and Engram bytes divided by the union of reader busy intervals. Process throughput uses macOS process read bytes over request wall time. Neither metric measures peak device bandwidth. Wait covers route acquisition, necessary joins and embedding reads per decode step.

| Workload | Ready | Joined | Expert GB issued | Requested GB/busy s | Process GB/wall s | Peak pool GB | Wait ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 90.30% | 0.26% | 14.65 | 1.82 | 0.40 | 2.34 | 34.25 |
| Demand only | 71.35% | 0 | 13.96 | 2.34 | 1.03 | 2.27 | 31.15 |
| Extended | 88.62% | 4.94% | 10.93 | 2.87 | 1.25 | 3.86 | 16.51 |
| Default | 88.96% | 4.71% | 10.85 | 2.70 | 1.20 | 3.58 | 17.96 |
| Long | 85.89% | 2.35% | 11.70 | 2.56 | 0.81 | 3.43 | 20.11 |

Long decode alone selected 40,640 experts and found 34,357 ready (84.54%). It issued 6.66 GB of expert reads. Of 2,411 attempts to continue past a GPU synchronization point, 987 succeeded and 1,424 took the fallback. This implies 33.23 waits per step, compared with the original 41. A wait can only be skipped when all eight actual selections are resident.

## Timing the changed code

The [same-binary profiles](trace-comparison.json) were captured separately, in control, optimized, optimized, control order. Disable the new work with `--no-fuse-norm --no-fuse-down --no-overlap`. Both settings retain the earlier quantized projections and conditional scheduling. The optional third graph remains off. Part of the separate draft download overlapped these diagnostics. The unprofiled five workloads finished before that download.

| Profile | Tokens/s | Step ms | GPU ms | Lookup and route wait ms | Graph waits/step |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Control](control.profile.json) | 8.42 | 118.78 | 64.38 | 31.84 | 35.52 |
| [Optimized](trace.profile.json) | 9.42 | 106.12 | 59.99 | 24.82 | 34.71 |
| [Optimized repeat](trace-repeat.profile.json) | 9.55 | 104.66 | 57.98 | 24.37 | 35.48 |
| [Control repeat](control-repeat.profile.json) | 9.11 | 109.77 | 60.35 | 26.24 | 35.61 |

Over 254 steps per setting, **GPU execution fell from 62.37 to 58.99 ms** (5.4%) and throughput by elapsed time rose from 8.75 to 9.49 tokens/s. The [original GPU profile](../fused/profile.profile.json) measured 65.73 ms. The new 105.39 ms mean step contained 58.99 ms of Metal execution, 24.59 ms of route and lookup waits and 21.81 ms of other elapsed time. Host synchronization includes GPU execution. Waiting at commit is included in both the Metal submission interval and the route wait counter. Adding these intervals again would double count. Both optimized traces recorded global swap-outs, 2,396 and 1,896 pages respectively. All four had zero task swap-ins. Cache size, system load and GPU timings varied.

- Combining convolution, SiLU and Q/K normalization and combining the recurrent output normalization with its gate removed 90 dispatches per token. The [randomized check](norm.json) matched all 2,506,752 values. The first gate implementation changed rounding and was discarded. Adjacent-lane shuffles preserve the FP32 boundary in the retained kernel.
- Combining the shared Q8 down projection with the scalar gate, routed sum and four residual updates removed another 80 dispatches. [Median GPU time](finish.json) fell from 31.04 to 24.89 microseconds with identical output. The [shared gate and up test](shared.json) measured 23.25 to 14.18 microseconds.
- Every step executed 1,289 useful dense dispatches, down from 1,459 and originally 2,009. This excludes skipped grids, residency probes and expert dispatches. All 40 expert calls, 111 tiled dense projections and 80 narrow mixers are counted. The [expert comparison](projections.jsonl) checked 417,792 outputs bitwise across the three layouts. GPU time fell 25.9%, 23.5% and 12.9% compared with the one-row kernels. The [row](rows.jsonl) and [threadgroup](dense.jsonl) tests cover ten matrices. [Replay](replay-final.jsonl) took 152.93 ms cold and 31.58 ms warm with maximum relative L2 error 3.33 × 10⁻⁷ or less.
- Direct Metal handoffs can now encode work during outstanding SSD reads. [The commit hook](../../tools/profile_hooks.py) checks every selected slot before the GPU can consume it. A [separate 2 GiB cache comparison](../overlap-dev/overlap-check.json) held both fusions on and tested the join timing alone in both orders. Generation averaged 9.27 → 9.56 tokens/s and wait time averaged 24.03 → 23.45 ms. The GPU time varied as well, limiting attribution.

## Fidelity and integration

[Seven native tests](ctest.log) passed. The [Gated DeltaNet test](delta.jsonl) covered 1, 17 and 64 tokens with maximum absolute error below 3 × 10⁻⁸. All 2,979,840 [Metal logits](logits.json) matched bitwise at 12 positions. All 12 top choices matched the CPU expert reference with maximum KL divergence 6.41 × 10⁻¹⁰ or less. The [repeated prompt run](../overlap-dev/warm.json) matched 5,959,680 Metal logits and exercised delayed joins and optional three-graph execution.

Every layer retains 256 eligible experts and computes its eight selected experts. The extended run recorded 24,944 Engram rows and 488,000 expert requests. The [separate route comparison](../overlap-dev/route-check.json) verified identical ordered IDs for all 7,266 routed rows (58,128 selections) across four implementations, including 5,080 decode routes. A [cache simulation](../overlap-dev/simulation.json) found 2,134 first-time selections during decode, limiting a policy that can only reuse past observations to 94.75% ready hits even with unlimited capacity. Simulated hits assume immediate reads.

All nine timed texts and all benchmark answers matched both earlier builds. Scores stayed at **5/6 and 19/24**. These are small checks. Streaming, structured tool calls and the local [OpenCode check](opencode.json) passed. See the [reproduction commands](../../README.md#reproduce-measurements) and [design notes](../../docs/design.md).
