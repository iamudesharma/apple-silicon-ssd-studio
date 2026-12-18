# Quantized expert and dense projections on the 16 GB M1 Pro

This suite measured the projection changes before the [optional three-graph experiment](../chains/REPORT.md). The [final build rerun](../verified/REPORT.md) uses the same five workloads, with that experiment disabled by default.

On 16 December 2026 the [128-token workload](longer.json) improved from **9.54 to 10.77 generated tokens/s** (+12.9%). Prompt processing improved from **29.24 to 32.28 tokens/s**. The [profiled run](trace.profile.json) averaged **58.10 ms of GPU work** per token, down 11.6% from the [previous 65.73 ms](../fused/profile.profile.json). The five unprofiled workloads peaked at **6.42 GB** of process footprint and **6.28 GB** of RSS.

**20 tokens/s remains unmet.** The unprofiled long run took 92.86 ms per decode step. It needs a further 42.86 ms reduction to reach 50 ms. Even the mean GPU time alone in the instrumented run exceeded that budget. These numbers describe this checkpoint, request, build and active Mac. They do not establish an absolute hardware limit.

## Matched API runs

The [comparison](comparison.json) checks the [preceding build](../fused/REPORT.md) against the [projection binaries](binaries.sha256). Each workload launched a fresh one-sequence loopback server with the original 23.40 GB UD-IQ2_XXS files including Engram on the internal SSD. The 4,096-token context, batch size 32, six readers, up to 4,096 MiB of expert slots, temperature zero, seed 42, and 54-token Python prompt are unchanged. Prefetch is eight except on the demand-only run. Profiling was off. The short tests used two 32-token responses, and the long test one 128-token response. The prompt yields the first output token, leaving 62 and 127 timed decode steps respectively. Prompt reuse was zero. Experts can remain cached between requests.

Rates are in tokens/s. Each pair shows the earlier and new measurements. Peaks include startup and correctness checks for the new process. Footprint and RSS overlap and must not be added. GB and MB are decimal.

| Workload | Budget MiB | Prompt | Generation | Change | Peak footprint GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](cpu-6144.json) | 6144 | 5.07 → 5.81 | 3.79 → 4.69 | +23.8% | 5.17 | 4.74 |
| [Metal without prefetch](demand-6144.json) | 6144 | 21.10 → 22.49 | 8.02 → 9.82 | +22.5% | 5.06 | 4.95 |
| [Metal extended](extended.json) | 6144 | 29.85 → 36.49 | 10.20 → 10.91 | +7.0% | 5.99 | 5.85 |
| [Metal default](default.json) | 6656 | 29.85 → 31.68 | 9.74 → 11.23 | +15.3% | 6.42 | 6.28 |
| [Metal long](longer.json) | 6656 | 29.24 → 32.28 | 9.54 → 10.77 | +12.9% | 6.05 | 5.66 |

The CPU control uses none of the new Metal projections. Its change illustrates the contribution of storage, memory availability and scheduling on a shared Mac. The long Metal run's decode-ready hit rate increased from 87.10% to 89.59%, and route and lookup waits fell from 20.42 to 15.63 ms/step. The full generation gain includes those effects.

### Storage and cache behavior

These counters cover the timed requests including their prompts. A ready hit already has all three packed matrices. A join waits for a previously issued read. Requested throughput divides logical expert, Engram and token bytes by the union of worker busy intervals. Process reads divide macOS process disk bytes by request wall time. These measurements include different kinds of traffic and neither measures the SSD's maximum bandwidth.

| Run | Ready | Joined | Expert GB issued | Requested GB/busy s | Process GB/wall s | Peak cache GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 90.03% | 0.06% | 15.215 | 2.243 | 0.506 | 2.689 |
| Demand only | 80.14% | 0.00% | 9.657 | 2.616 | 0.920 | 2.944 |
| Extended | 91.69% | 3.80% | 8.045 | 2.881 | 0.986 | 3.855 |
| Default | 89.48% | 5.24% | 9.810 | 2.986 | 1.160 | 4.294 |
| Long | 89.56% | 2.61% | 7.626 | 2.592 | 0.601 | 3.934 |

No sampled task ledger recorded a swap-in. The timed sections recorded zero new system swap-out pages. The extended process observed 19,076 system-wide swap-out pages by the end of the extra checks. That counter covers all applications. These measurements do not prove that macOS never paged out model data. Cache limits remained adaptive and the OS settings were unchanged.

## Metal profiling

The [trace comparison](trace-comparison.json) validates the profiles from their logs, the returned text, routing checks, peak memory and the [profile reducer's](../../tools/profile_report.py) executed operation counts. Each profile used 127 decode steps. Step times are from the server. GPU intervals sum command buffer GPU timestamps and include both expert and dense execution. Host synchronization includes GPU execution, so adding it to GPU time would double count work. Route waits include expert and embedding acquisition.

| Profile | Tokens/s | Step ms | GPU ms | Host sync ms | Route wait ms | Graph waits/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier build](../fused/profile.profile.json) | 10.12 | 98.78 | 65.73 | 76.17 | 15.97 | 30.93 |
| [Current binary, old path](control.profile.json) | 10.03 | 99.67 | 66.74 | 77.07 | 16.54 | 31.79 |
| [Projection defaults](trace.profile.json) | 11.18 | 89.41 | 58.10 | 67.98 | 15.33 | 30.54 |
| [Larger limits](capacity.profile.json) | 9.57 | 104.51 | 63.31 | 74.43 | 22.88 | 32.55 |

- The same-binary control disables `--project`, `--tile-dense`, `--quad-mixer` and `--fuse-shared`. The previous server requested the narrow mixer but preparation had overwritten its host selector. The [build](../../tools/prepare.py) now composes patches and checks that the selectors survived. GPU time fell by 8.64 ms (13.0%) relative to this control.
- In the new trace the 89.41 ms step included 58.10 ms of GPU execution, 15.33 ms of route waits and 15.98 ms of remaining elapsed time. The last interval includes submission, synchronization overhead, other CPU work and sampling. It is a residual, not a separately isolated operation. Individual GPU times ranged from 37.30 to 78.29 ms.
- The trace recorded 1,329 successful continuations, leaving 3,878 of 5,207 possible graph waits. The unprofiled long run recorded 1,313 successful continuations in 2,687 attempts, implying 30.66 waits/step. Every traced decode step ran 40 optimized expert operations, 111 tiled dense projections and 80 narrow mixers. There were 330 fused operations, 3,950 graph nodes and 1,459 useful dense dispatches per step, down from 1,539 dispatches in the preceding build and 2,009 before dense fusion. Counts exclude the two routed dispatches per layer, residency tests and zero-work indirect grids.
- The larger-limit run used 7,296 MiB for the process and 5,120 MiB for experts. Pressure limited the pool to 3.78 GB peak. The control, default and larger-limit profiles saw 2,140, 4,340 and 8,732 new system swap-out pages respectively and zero observed task swap-ins. The higher limits remain an experiment.

### Equal cache ceiling and reversed order

The four extra runs capped expert storage at 2,560 MiB. All reached the same 2,683,895,808-byte peak pool. All four returned identical text and showed zero new system swap-outs and task swap-ins. Actual cache occupancy and disk stalls still varied. The runs, in order, were [optimized 9.84](tiled-1.json), [control 8.77](plain-1.json), [control 9.81](plain-2.json) and [optimized 10.33](tiled-2.json) tokens/s.

Aggregating the 254 decode steps of each setting by elapsed time gave **9.26 → 10.08 tokens/s**. Mean GPU time fell from **67.90 to 61.05 ms** (10.1%). Route waits averaged 22.54 → 20.21 ms. Graph waits averaged 32.72 → 33.78. The [second control](plain-2.profile.json) and [second optimized run](tiled-2.profile.json) had similar decode-ready hits (86.55% and 86.54%) and nearly identical graph wait counts (4,137 and 4,138). Their GPU times were 67.74 and 60.34 ms.

## Which operations changed

The [expert test](projections.jsonl) alternated execution order for 68 input pairs per packed format, excluding four warm-ups from the time medians. It used the first eight experts from real layers and compared 417,792 FP32 outputs bitwise. The [dense row test](rows.jsonl) compared the prior path with one, two and four rows. The [mixer test](dense.jsonl) also varied SIMD grouping. Each dense timing is a median over 12 samples. The [shared SwiGLU test](shared.json) compared the full expression in 64 timed pairs. These isolated GPU timings do not predict full-request latency by simple addition.

| Operation | Earlier µs | Selected µs | Reduction |
| --- | ---: | ---: | ---: |
| Routed layer 0, IQ2_XXS / IQ2_XS | 177.42 | 133.56 | 24.7% |
| Routed layer 28, IQ2_XS / IQ2_S | 189.31 | 146.79 | 22.5% |
| Routed layer 36, IQ2_S / IQ3_XXS | 196.40 | 170.69 | 13.1% |
| Q4_K recurrent QKV and gate | 92.24 | 83.41 | 9.6% |
| Q6_K recurrent output | 40.77 | 38.18 | 6.3% |
| Q5_K vocabulary output | 2,700.29 | 2,253.85 | 16.5% |
| Q8_0 shared down | 14.18 | 8.64 | 39.1% |
| Narrow Q4_K mixer | 32.69 | 12.90 | 60.5% |
| Shared Q8_0 gate, up and SwiGLU | 16.91 | 8.84 | 47.7% |

The [IQ decoder](../../kernels/iq.metal) applies sign masks to four packed magnitudes at a time. The [expert kernels](../../kernels/moe.metal) reuse activation loads for two adjacent rows in each SIMD group. The [matrix projections](../../tools/mixer_hooks.py) select row counts by shape. The [shared projection](../../kernels/q8_mv.metal) removes two intermediate dispatches per layer. Unsupported shapes retain their original implementation. All weights remain in the original GGUF formats.

The [intermediate suite](../projected/comparison.json) before adding shared SwiGLU fusion reached 10.56 tokens/s on the long test. Separate full-model traces gave [59.79 ms](../projection-dev/shared-a.profile.json), [56.41 ms with shared fusion off](../projection-dev/plain-share.profile.json) and [55.65 ms](../projection-dev/shared-b.profile.json). The overlapping results do not isolate an end-to-end speed gain for this last fusion alone. The original exploratory `dense-a` trial did not select the new code and is excluded. The isolated tests and executed projection counts above were captured after correcting preparation.

## Correctness and limits

- [All six native tests](ctest.log) passed. The [40-layer replay](replay-final.jsonl) read 290.98 MB in the cold pass (127.10 ms elapsed), then had 320 ready hits and zero expert reads on the warm pass (32.03 ms elapsed). Maximum relative L2 error against the CPU expert path was 3.33 × 10⁻⁷ or less. This replay omits the rest of the model. [Gated DeltaNet](delta.jsonl) tested 1, 17 and 64 tokens with maximum absolute output/state error 2.98 × 10⁻⁸.
- All 256 candidates per layer remained eligible. The extended process recorded 1,559 token positions including startup, 24,944 Engram row reads, 61,000 evaluated FFN rows and 488,000 expert requests. The first 39 layers used every position. The final layer used the 199 positions requesting logits. Each single-token decode used all 40 layers and 320 expert selections. Failed continuations wait for every required expert.
- [Teacher-forced logits](logits.json) matched the previous Metal path bitwise at all 12 positions across 248,320 vocabulary entries, or 2,979,840 values. CPU experts agreed on 12/12 argmax tokens, with maximum KL divergence 6.41 × 10⁻¹⁰ and maximum logit RMSE 5.12 × 10⁻⁵. The [larger-pool test](logits-warm.json) had the same results and exercised 3 successful continuations in 80 attempts on the optimized path.
- All nine timed responses and every checked answer matched the preceding build. Scores stayed at [5/6](default.json) and [19/24](extended.json). Five extended answers still failed strict matching. The suite is small and does not establish accuracy on general coding work. Streaming and function-call checks passed, and [OpenCode 1.18.33](opencode.json) returned `42` for the arithmetic smoke test.

See the [design](../../docs/design.md) and [reproduction commands](../../README.md#reproduce-measurements). Raw API JSON files include responses. The adjacent log files contain cumulative counters and, where enabled, per-step traces.
