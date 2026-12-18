# Qwen4 on the M1 Pro after dense fusion and GPU scheduling changes

This is the baseline for the [quantized projection benchmarks](../projections/REPORT.md). A later audit found that build preparation overwrote the host selector for the narrow mixer. The server timings here reflect the original execution path even when `quad_mixer` was requested. The newer build checks the number of executed mixer projections.

**The matched 128-token test reached 9.54 generated tokens/s, up from 9.51.** Prompt processing fell from 32.07 to 29.24 tokens/s. The five original workloads peaked at 5.98 GB of process footprint. Every timed output and short answer matched the [preceding build](../optimized/REPORT.md). **20 tokens/s remains unmet.** That would require reducing the measured 104.84 ms step by another 54.84 ms.

These tests ran on 16 December 2026 on the 16 GB M1 Pro with the internal SSD and the complete 23.40 GB UD-IQ2_XXS checkpoint. All 256 candidates per layer, the router, top eight selections, shared expert and Engram tables remain in use. The Metal path uses the original quantized weights. The [design](../../docs/design.md) covers the storage plan, decoder and fallback paths.

## Matched API workloads

Prompt and generation rates show the previous measurement followed by the new one in tokens/s. Peaks are for the new process. [Automated comparison](comparison.json) checks equivalent settings, matching outputs and lengths, complete routing, logit parity, API behavior and peak memory. Each link below includes the actual returned text, timings and counters.

| Workload | Target MiB | Prompt | Generation | Generation change | Peak footprint GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU reference](cpu-6144.json) | 6144 | 6.52 → 5.07 | 5.16 → 3.79 | −26.7% | 4.73 | 4.32 |
| [Metal without prefetch](demand-6144.json) | 6144 | 23.72 → 21.10 | 9.46 → 8.02 | −15.3% | 5.60 | 5.34 |
| [Metal with extended checks](extended.json) | 6144 | 32.51 → 29.85 | 9.65 → 10.20 | +5.6% | 5.98 | 5.86 |
| [Metal defaults](default.json) | 6656 | 31.72 → 29.85 | 9.81 → 9.74 | −0.7% | 5.70 | 5.57 |
| [Metal, 128 output tokens](longer.json) | 6656 | 32.07 → 29.24 | 9.51 → 9.54 | +0.3% | 5.82 | 5.48 |

Each run started a local single-sequence server with a 4,096-token context, microbatch 32, six readers, up to 4,096 MiB for experts and prefetch eight except in the demand-only control. Profiling was off. The same 54-token Python task ran twice at 32 output tokens or once at 128 with temperature zero, seed 42 and no prompt reuse. The prompt provides the first output token, leaving 62 or 127 timed decode steps. Startup, correctness and client checks are outside speed timing. The expert cache can persist between requests. GB and MB are decimal. Process footprint and RSS overlap.

These small samples show mixed performance on the active Mac. The prior CPU run had 95.53% ready hits and issued 8.28 GB of expert reads. This time it had 87.47% ready hits and issued 16.17 GB. The control without prefetch also had lower reader throughput. All five matched prompt rates fell. Compact slots affect both backends, and the fused dense and paired paths apply to single-token Metal work. These historical differences cannot isolate the effects of individual code changes.

## Fewer graph waits and fewer dispatches

Two separate series repeated the long request with profiling enabled. The controls use this binary with `--no-compact --no-fuse-dense --no-pair`. The middle setting uses compact buffers and dense fusion with `--no-pair`. Each row summarizes 127 decode steps. Sets are shown in execution order. Both sets had zero observed task swap-ins and zero new system swap-out pages. All six outputs matched the unprofiled long run.

| Trace | Generation tokens/s | Step ms | Graph waits/step | GPU graph ms | Host sync ms | Route and embedding wait ms | Dense dispatches/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [A, control](../fusion/control-d.profile.json) | 8.11 | 123.25 | 41.00 | 74.02 | 91.47 | 24.16 | 2,009 |
| [A, all changes](../fusion/conv-d.profile.json) | 9.43 | 106.02 | 33.52 | 66.98 | 77.91 | 21.15 | 1,539 |
| [A, pairing off](../fusion/no-pair-d.profile.json) | 8.89 | 112.48 | 41.00 | 69.05 | 84.75 | 20.69 | 1,539 |
| [B, all changes](profile.profile.json) | 10.12 | 98.78 | 30.93 | 65.73 | 76.17 | 15.97 | 1,539 |
| [B, pairing off](no-pair.profile.json) | 8.69 | 115.02 | 41.00 | 70.72 | 86.14 | 21.39 | 1,539 |
| [B, control](control.profile.json) | 8.37 | 119.43 | 41.00 | 73.22 | 91.05 | 20.77 | 2,009 |

- **Scheduling.** The [GPU check](../../kernels/continuation.metal) examines the real router output. When all eight IDs are ready, one command buffer executes two adjacent graphs and the exact intervening MoE operation. On a miss, every dependent dispatch gets a zero-sized grid and the host fetches the full required route. The [scheduler](../../src/chain.inc) limits pairing to two graphs. Each successful pair removes one wait. The [trace validator](../../tools/profile_report.py) checks all 40 routed calls and the wait count on every step.
- **Savings.** Set A saved 950 of 5,207 waits over 2,398 attempts. Set B saved 1,279 of 5,207 waits over 2,680 attempts, a 24.6% reduction. The remaining 1,401 attempts in B took the ordinary route. Individual steps still needed 23 to 41 waits. The unprofiled [long run](longer.json) recorded 1,119 successful pairs and 1,478 fallbacks. That implies 32.19 waits/step, a 21.5% reduction. Only the instrumented traces directly count waits.
- **Dense graph.** The [kernels](../../kernels/dense.metal) fuse mixer scaling and activation, gated residual updates across four streams, shared and recurrent gates, beta and decay transforms and four-tap recurrent convolution with SiLU and history update. Each decode step uses 290 fused instances. The number of useful GGML dispatches fell by 470 (23.4%) and graph nodes fell from 4,590 to 4,030. This dispatch count excludes the routed expert kernels, cache tests and indirect commands with zero work. A failed pairing still incurs CPU encoding and GPU control overhead.
- **Timing boundaries.** GPU time sums command buffer timestamps. These buffers include both routed and dense work. The host synchronization interval includes time executing on the GPU. Adding both durations would double count it. A paired buffer's label refers to the first graph, so per-type labels cannot isolate a single recurrent or attention kernel.

### Fixed cache comparison

The automatic cache varied between profiles. A second, unprofiled check kept compact slots enabled in all four runs and capped the pool at 2,048 MiB. Each process actually reached the same 2,146,467,840 cache bytes. Both controls disabled pairing and dense fusion. The order was [control 7.96](cap-plain.json), [enabled 9.17](cap-first.json), [enabled 8.34](cap-second.json), [control 8.24](cap-last.json), in generated tokens/s. Each ran the same 128-token request with a fresh server.

Aggregating 254 steps per setting by elapsed time gave **8.10 → 8.73 tokens/s (+7.8%)**. Route and embedding waits were 25.49 → 25.52 ms per step. Decode ready hits were about 82.7% in all four runs. The two enabled runs removed 1,624 waits, leaving an estimated 34.61 per step. All outputs matched. Peak process footprint was 4.27 GB with zero observed task swap-ins or new system swap-outs. This comparison tests the two changes together on this workload. It does not establish a general speedup.

### Distance to the target

The [previous unprofiled long run](../optimized/longer.json) spent 15.82 ms of 105.20 ms waiting for routes and embeddings. The current one spent 20.42 ms of 104.84 ms there. The remainder fell from 89.38 to **84.42 ms**. Expert reads increased from 37.91 to 40.27 MB per decode step. Decode ready hits changed from 87.95% to 87.10%.

Even the faster paired trace had **65.73 ms of GPU work** against a 50 ms total target. It also spent 15.97 ms in route and embedding waits. Simply removing CPU wakeups would leave too much GPU work. The [expert replay](replay-final.jsonl) measured 32.93 ms for 40 warm routed layers in isolation. Profiling quantized projections and the remaining dense matrix operations separately is the next way to locate savings. The isolated replay cannot be subtracted directly from the full trace. These results describe the current implementation and workload. They do not establish a hardware limit.

## Storage and memory

| Timed prompts and generation | Ready hits | Joined in flight | Expert GB issued | Requested GB/s while busy | Process disk GB/s over wall time | Peak expert GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU reference | 87.47% | 0.82% | 16.17 | 1.59 | 0.45 | 2.29 |
| Metal without prefetch | 80.33% | 0.00% | 9.57 | 2.07 | 0.79 | 3.48 |
| Metal with extended checks | 91.54% | 3.64% | 8.60 | 2.55 | 0.94 | 3.85 |
| Metal defaults | 88.45% | 4.47% | 11.65 | 3.06 | 1.23 | 3.59 |
| Metal, 128 output tokens | 87.48% | 2.70% | 9.64 | 2.51 | 0.67 | 3.71 |

Ready hits count fully loaded buffers. Joined hits reuse an outstanding read. Requested throughput divides bytes requested from the GGUF by the union of worker busy intervals. Process throughput uses macOS disk bytes read across the timed wall interval, including rounded and unrelated process reads. Cache peaks cover the entire server run. The engine charges each slot at the page-rounded packed size of its three matrices and reserves enough space for a complete worst-case route.

All **574** counter snapshots in the five matched workloads recorded zero task ledger swap-ins. macOS reported **12,620** system swap-out pages during the default process, **10,296** during the long process and **8,520** during the extended process. The counts apply to the whole machine. Cache trimming was visible in the logs. The long run's first observed increase was at the final snapshot. CPU and demand-only controls recorded no increase. Compressed task memory reached 1.94 GB on CPU and at most 0.46 GB in these Metal runs. Peak footprint across the six additional profiles was 6.03 GB. Memory is sampled, and these observations cannot guarantee no paging between samples. The engine reads both shards directly without a swap-backed model cache or changes to macOS settings.

For context, an earlier pair of development runs under concurrent host load measured [3.96](../fusion/control-c.json) and [4.31](../fusion/conv-c.json) tokens/s with system swap-out activity. Those captures remain separate from the matched suite.

## Accuracy and integration

- All nine timed outputs, all six default answers and all 24 extended answers were unchanged. Exact scores remained **5/6** and **19/24**, respectively. The 16-token answer cap and the small local suite limit what can be inferred about broader model quality.
- The [extended run](extended.json) processed 1,559 positions, 24,944 Engram rows and 61,000 routed FFN rows with 488,000 expert selections. Layers 0–38 evaluated every position. The final FFN evaluated 199 requested outputs. Each decode step used 320 expert selections across all 40 layers.
- [Small-cache](logits.json) and [larger-cache](logits-warm.json) checks independently compared 12 teacher-forced positions × 248,320 vocabulary entries. Both found **zero bitwise changes in 2,979,840 FP32 Metal logits** relative to the previous path. The larger cache exercised eight successful pairs and 100 fallbacks. With FP32 CPU expert evaluation, top-1 agreed 12/12, maximum logit RMSE was 5.115e-5 and maximum KL divergence was 6.405e-10. This comparison covers the sampled positions for the same quantization.
- All [four native tests](ctest.log) passed. The [continuation test](../../tests/continuation.mm) checks complete routes against direct execution in three formats and every single missing slot against an untouched output sentinel. [Gated DeltaNet](delta.jsonl) maximum output or state error was 2.98e-8. Real-weight [expert replay](replay-final.jsonl) had maximum relative L2 error 3.33e-7 or less and took 130.12 ms cold and 32.93 ms warm.
- Both API suites streamed `OK` and produced the requested `lookup` call for `main.cpp`. The [isolated OpenCode check](opencode.json) returned `42` with tools disabled.

See [reproduction commands](../../README.md#reproduce-measurements). To repeat the four-run cache comparison, use the long speed command with `--cache-mib 2048` and profiling off. Add `--no-pair --no-fuse-dense` on the first and last runs. Use a separate output path for each run.
