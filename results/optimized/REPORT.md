# M1 Pro profiling and benchmark rerun

This is the first optimization pass. The [dense fusion and GPU scheduling rerun](../fused/REPORT.md) uses this benchmark as its baseline. See also the [quantized projection benchmarks](../projections/REPORT.md).

**The 128-token test improved from 6.88 to 9.51 generated tokens/s (+38.1%).** Prompt processing rose from 18.83 to 32.07 tokens/s. The highest process footprint in the five reruns was 6.41 GB. All nine timed continuations, the 24 accuracy responses and all 2,979,840 sampled Metal logits matched their respective controls. **Generation remains below 20 tokens/s.**

The results are for this 16 GiB Apple M1 Pro, the internal SSD and the same 23.40 GB UD-IQ2_XXS GGUF pair as the [original benchmark](../REPORT.md). Runs took place on 16 December 2026. The server retains all 256 candidates per layer, the original top-eight selections and the complete Engram data. The [Neural Engine experiments](../../docs/neural-engine.md) ran separately. The API benchmarks used the native CPU or Metal backend as indicated.

## Matched API runs

Each speed cell gives the original and new tokens/s. The remaining columns show the rerun. The [machine-readable comparison](comparison.json) checks the workload settings, token counts, output equality, routing coverage, logit parity and memory. The linked JSON includes individual timings, output text and counters.

| Run | Budget MiB | Prompt | Generation | Gain in generation | Peak footprint GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU reference](cpu-6144.json) | 6144 | 6.07 → 6.52 | 4.63 → 5.16 | 11.4% | 6.13 | 5.68 |
| [Metal without prefetch](demand-6144.json) | 6144 | 11.97 → 23.72 | 6.68 → 9.46 | 41.6% | 5.85 | 5.38 |
| [Metal with extended checks](extended.json) | 6144 | 18.87 → 32.51 | 7.27 → 9.65 | 32.8% | 5.97 | 5.87 |
| [Metal defaults](default.json) | 6656 | 18.71 → 31.72 | 6.49 → 9.81 | 51.2% | 6.41 | 6.04 |
| [Metal, 128 output tokens](longer.json) | 6656 | 18.83 → 32.07 | 6.88 → 9.51 | 38.1% | 5.71 | 5.20 |

Each server ran separately with a 4,096-token context, microbatch 32, six readers and a 4,096 MiB maximum expert pool. Prefetch was eight except in the control. The same 54-token templated Python task ran twice for 32 output tokens or once for 128. Temperature was zero, seed 42 and prompt cache reuse was zero. The first token comes from the prompt pass, giving 62 or 127 timed generation steps. The expert cache could persist across requests. Startup, answer checks and API checks were outside speed timing. Profiling was off. The peak measurements cover the process through its final recorded graph. RSS and physical footprint overlap. GB and MB use decimal units.

The runs are small samples on an active machine. Cache size, compression, I/O contention and power state can change. The largest speedup coincided with a higher peak footprint on the short default run (5.53 → 6.41 GB). The 128-token run increased from 5.61 to 5.71 GB. The CPU run reached 1.42 GB of compressed task memory and the Metal runs reached at most 0.47 GB. The 574 rerun counter snapshots recorded zero task ledger swap-ins and zero change in global swap-out pages. This describes the test intervals. macOS still controls paging and compression.

## Storage and cache

| Timed prompts and continuations | Ready hits | Joined in flight | Expert GB issued | Requested GB/s while readers busy | Process disk GB/s over wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU reference | 95.53% | 0.04% | 8.28 | 1.90 | 0.31 |
| Metal without prefetch | 81.60% | 0.00% | 8.97 | 2.85 | 0.86 |
| Metal with extended checks | 91.89% | 3.58% | 8.67 | 2.86 | 0.94 |
| Metal defaults | 88.09% | 6.13% | 11.23 | 3.20 | 1.22 |
| Metal, 128 output tokens | 88.88% | 2.18% | 8.25 | 2.66 | 0.58 |

Ready hits count buffers complete at lookup. Joining an outstanding prediction is counted separately. Busy throughput divides requested bytes by the union of worker busy intervals. Process throughput uses the change in macOS disk bytes read over request wall time, including transfer rounding and other reads. Neither is a raw SSD speed rating.

Across the **127 decode steps alone**, mean latency changed from 145.29 to 105.20 ms. The route and embedding wait fell from 33.79 to 15.82 ms, and the remaining work fell from **111.50 to 89.38 ms**. Expert bytes issued per step fell from 89.06 to 37.91 MB, and ready hits rose from 76.48% to 87.95%. Of 358 speculative reads, 151 were consumed during decode. The [original](../longer.json) and [rerun](longer.json) report all phase counters.

## Where the time went

Separate instrumented passes used the same long workload. The [before trace](../optimization/before.profile.json) and [final trace](../optimization/encoder.profile.json) include individual graph records, including startup and prompt processing. The means below use only the 127 one-token graphs. The instrumented baseline differs slightly from the historical 111.50 ms remainder.

| Mean milliseconds per decode step | Before optimization | Final |
| --- | ---: | ---: |
| Total including sampling | 151.25 | 104.87 |
| Route and embedding wait, lookup and row expansion | 36.66 | 17.74 |
| Remaining time after that wait | 114.58 | 87.13 |
| Metal graph command buffers | 59.13 | 61.77 including routed work |
| Separate routed command buffers | 24.39 | 0.00 |
| Residual after subtracting wait and both GPU durations | 31.06 | 25.36 |

The residual includes scheduling, submission, wakeups and other CPU work. GPU times come from command buffer timestamps observed at existing fences. Host intervals include device time and can overlap other work. The residual is an estimate by subtraction. The rows above include subtotals and must not all be added.

- Previously, routed calls took **38.38 ms** of wall time, including 24.39 ms of measured GPU time. This left about 14 ms inside those calls for queueing, host work and waiting beyond the device interval. The new direct path encodes all 40 routed rows inside the following graph encoders and writes into their destination. It removes 40 separate submit-and-wait cycles per step. The 41 main Metal graph synchronization points remain.
- The original 30 graph segments containing Gated DeltaNet took 36.00 ms, the 10 attention segments took 13.73 ms and the remaining segment took 9.40 ms. After combining work these groups took 39.67, 14.73 and 7.37 ms respectively. These durations cover all operations in each segment. They cannot isolate a single Gated DeltaNet or attention kernel.
- Host time waiting in the main Metal synchronization calls grew from 69.65 to 79.34 ms as the routed kernels moved into those commands. These waits include GPU execution. The graph wall time's median and 95th percentile fell from 148.46 and 188.26 ms to 101.33 and 136.95 ms.
- The original `moe_compute_s` counter measures elapsed host time in the expert compute call. On the direct path it counts preparation only. Use `--profile` for GPU timing. The near-zero host counter after the change cannot be interpreted as zero expert computation.

**20 generated tokens/s requires 50 ms per step.** The final instrumented GPU commands alone totaled 61.77 ms per step. Eliminating storage waits alone would still leave 89.38 ms in the uninstrumented long run. A further 55.20 ms must come out of the measured 105.20 ms step to reach the target. Both device work and the synchronization between the CPU router and GPU graph remain significant. These measurements describe the implementation and workload. They do not establish a hardware ceiling.

## Changes and controls

1. The [scheduler integration](../../tools/profile_hooks.py) and [Metal backend](../../src/metal.mm) combine eligible routed work with the next Metal encoder. A checked command completion protects reused cache storage. The original path is available with `--no-handoff`.
2. [Expert I/O](../../src/engine.cpp) queues the three disjoint ranges of a demand miss independently. Speculative reads stay at lower priority. A mild rise in compression now returns a proportional number of slots. Low host headroom during a compression event or new swap-outs still trigger aggressive trimming.
3. The [256-column mixer](../../kernels/mixer.metal) packs four independent sets of eight active lanes into each SIMD group. It restores the original reduction order. In the [dense matrix test](dense.jsonl), the 8,192-row projection took 0.0137 ms versus 0.0345 ms at the two-group setting. All sampled matrices had bitwise-equal outputs. Tiling larger matrices gave no consistent win.
4. Prompt processing submits up to four rows while holding all referenced slots, with up to four known upcoming prompt routes prefetched. In staged long runs the [queue alone](../optimization/pipeline.json) measured 18.99 prompt tokens/s and [adding lookahead](../optimization/lookahead.json) measured 30.64. The [final encoder](../optimization/encoder.json) measured 32.41. The [parallel down-projection trials](../optimization/down.jsonl) varied by layer and trial, so that variant remains off.
5. For context, the profiled long decode runs measured [6.61 initially](../optimization/before.json), [7.33 after combining commands](../optimization/combined.json), [8.23 with split reads](../optimization/split.json), [9.25 with proportional trimming](../optimization/stable.json), [9.34 with the mixer](../optimization/quad-mixer.json) and [9.54 in the final trace](../optimization/encoder.json). These are development snapshots with changing host load. They cannot isolate a causal speedup for each change.

## Correctness and integration

- The [extended suite](extended.json) scored **19/24** again, including the same five misses. All 24 raw answers and the six default answers matched their respective earlier captures. These are short local cases with a 16-token cap. The coding continuations were deliberately truncated for timing.
- The same run covered 1,559 positions, 24,944 Engram rows and 488,000 expert requests. The original graph evaluated 61,000 FFN rows, eight experts each. The first 39 FFNs ran on every position. The last FFN ran on 199 requested output positions. All 40 layers ran on each decode step.
- [Logit parity](logits.json) compared the original and optimized Metal paths at 12 teacher-forced positions for all 248,320 vocabulary entries. Zero FP32 values changed bitwise. With FP32 CPU expert evaluation and the same dense Metal graph, top-1 agreed 12/12, maximum logit RMSE was 5.115e-5 and maximum KL divergence was 6.405e-10. This checks the selected quantization and sampled positions.
- All three CTest tests passed, including added queue reuse, small-cache fallback and failed-read checks. [Gated DeltaNet](delta.jsonl) had a maximum absolute output/state error of 2.98e-8 over 1, 17 and 64 tokens. [Real-weight expert replay](replay-final.jsonl) had maximum relative L2 error 3.33e-7 or less. Its 40-layer cold pass took 136.38 ms and the warm pass 36.27 ms. Those isolated passes omit the dense graph.
- Both API suites streamed `OK` and returned the requested `lookup` call for `main.cpp`. [OpenCode 1.18.33](opencode.json) returned `42` through the localhost provider with tools disabled.

See [the reproduction commands](../../README.md#reproduce-measurements) and [cache and scheduling design](../../docs/design.md).
