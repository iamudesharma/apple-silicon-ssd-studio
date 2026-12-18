# M1 Pro full-model verification

**The final build measured 9.97 generated tokens/s, 32.69 prompt tokens/s and a 6.22 GB peak footprint on the 128-token request.** The previous build measured 9.54 generated tokens/s. All five workloads stayed below 8 GB and matched the previous text exactly. **The target of 20 tokens/s is still open.** The measured step takes 100.27 ms. It needs to fall to 50 ms.

These tests ran on 16 December 2026 on the 16 GB M1 Pro with the internal SSD and both complete, unmodified UD-IQ2_XXS shards including Engram. The final [binaries](binaries.sha256) enable the new IQ expert kernels, selected dense row sizes, narrow mixer and shared Q8 gate/up/SwiGLU fusion. The [three-graph experiment](../chains/REPORT.md) remains off by default. The [design notes](../../docs/design.md) cover exact fallback, memory accounting and the Metal kernels.

## Matched workloads

[Automatic verification](comparison.json) compares the [previous execution path](../fused/REPORT.md) with the final build. The rates below exclude profiling, startup and separate accuracy checks. Each server had a 4,096-token context, one sequence, prompt batch 32, six readers and a 4,096 MiB expert ceiling. Prefetch was eight except for the demand-only control. The same 54-token Python request used temperature zero and seed 42 with no prompt reuse. Short tests generated two responses of 32 tokens each and the long test one response of 128. The prompt supplies the first output token, leaving 62 or 127 timed decode steps.

| Workload | Target MiB | Prompt tokens/s | Generated tokens/s | Change | Peak footprint GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](cpu-6144.json) | 6144 | 5.07 → 5.47 | 3.79 → 4.49 | +18.6% | 5.27 | 4.88 |
| [Metal without prefetch](demand-6144.json) | 6144 | 21.10 → 21.23 | 8.02 → 8.93 | +11.5% | 5.02 | 4.97 |
| [Metal extended](extended.json) | 6144 | 29.85 → 35.89 | 10.20 → 10.97 | +7.6% | 5.99 | 5.86 |
| [Metal defaults](default.json) | 6656 | 29.85 → 30.13 | 9.74 → 10.41 | +6.8% | 6.33 | 6.15 |
| [Metal long](longer.json) | 6656 | 29.24 → 32.69 | 9.54 → 9.97 | +4.6% | 6.22 | 5.79 |

The [first projection suite](../projections/REPORT.md), before adding optional three-graph scheduling, reached 10.77 generated tokens/s on the long test. The [repeat comparison](repeat-comparison.json) shows both suites. Route and lookup waits increased from 15.63 to 21.34 ms, accounting for 5.71 ms of the 7.41 ms difference in step time. The CPU control uses none of the changed Metal kernels. Its variation also cautions against attributing historical gains entirely to code changes.

The five final workloads reported zero observed task swap-ins and zero new system swap-out pages across 574 counter snapshots. Earlier development runs recorded system-wide swap-outs and a refused startup under pressure. The OS controls paging. The engine uses a bounded, adaptive expert pool and uncached SSD reads and leaves OS settings alone. Peak RSS and physical footprint overlap. All GB figures are decimal.

## Cache and SSD

These figures include the prompt and generation parts of the timed requests. A ready hit needs no outstanding read. A joined hit waits for a previously issued request. The requested rate is total logical expert, token and Engram bytes per second of aggregate worker busy time, counting overlapping intervals once. The process rate uses the macOS process read counter over the request wall time. Neither is a maximum device bandwidth measurement.

| Workload | Ready hit | Joined | Experts read GB | Requested GB/busy s | Process GB/wall s | Peak expert pool GB | Decode wait ms/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 91.70% | 0.25% | 13.628 | 2.000 | 0.429 | 2.604 | 22.24 |
| Demand only | 81.10% | 0.00% | 9.208 | 2.244 | 0.811 | 2.904 | 25.10 |
| Extended | 91.64% | 3.95% | 7.944 | 2.695 | 0.972 | 3.855 | 15.07 |
| Default | 90.27% | 4.89% | 9.336 | 2.480 | 1.035 | 4.212 | 20.52 |
| Long | 89.16% | 2.36% | 8.026 | 2.150 | 0.592 | 4.099 | 21.34 |

Decode alone in the long run used 40,640 selections. Of those, 36,002 were ready (88.59%). The engine issued 4.64 GB of expert reads in 127 steps. Of 2,620 conditional submissions, 1,244 avoided a graph wait and 1,376 took the full fallback. That implies 31.20 waits/step from a starting 41. Only profiled runs count waits directly.

## Measured GPU time and synchronization

[Four additional profiles](trace-comparison.json) used the same final binary. The controls turned off `--project`, `--tile-dense`, `--quad-mixer` and `--fuse-shared`, retaining pairing and the older dense fusions. Disabling the mixer reproduces the earlier effective behavior because the prior build had inadvertently overwritten its selector. [Build preparation](../../tools/prepare.py) now composes and checks the patches. Each trace covers 127 decode steps. The order was reversed for the second comparison.

| Profile in execution order | Tokens/s | Step ms | GPU ms | Host sync ms | Route wait ms | Graph waits/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Optimized](trace.profile.json) | 9.52 | 105.00 | 61.82 | 75.34 | 21.40 | 31.98 |
| [Control](control.profile.json) | 10.21 | 97.91 | 63.57 | 73.71 | 17.45 | 31.47 |
| [Control repeat](control-repeat.profile.json) | 9.61 | 104.11 | 67.57 | 78.75 | 17.86 | 31.17 |
| [Optimized repeat](trace-repeat.profile.json) | 10.15 | 98.55 | 61.59 | 72.83 | 18.72 | 31.79 |

**GPU time improved, but end-to-end generation did not improve consistently.** For 254 steps per setting, mean GPU time fell from 65.57 to 61.71 ms (5.9%). This is also 6.1% below the [original 65.73 ms profile](../fused/profile.profile.json). Aggregate generation by elapsed time was 9.90 → 9.83 tokens/s. Mean route waits increased from 17.65 to 20.06 ms. Remaining elapsed time increased from 17.79 to 20.01 ms. Both the cache hit rate and host load varied. The earlier [equal-ceiling experiment](../projections/REPORT.md#equal-cache-ceiling-and-reversed-order) showed a positive aggregate throughput change. The evidence supports a kernel improvement and leaves the sustained generation gain uncertain.

GPU time sums command buffer timestamps covering dense and routed work. Host sync includes GPU execution, so it must not be added to GPU time. The remaining elapsed time above is the step duration less GPU and route wait intervals. It includes submission, scheduler stalls and sampling. At the observed averages, even eliminating the full route wait would leave roughly 81.7 ms/step. Achieving 50 ms requires substantial reductions in GPU work and gaps between submissions.

All four traces produced the same output, stayed below 5.90 GB peak footprint and reported zero new system swap-out pages and task swap-ins. The optimized traces completed 2,315 conditional routes in 254 steps. That removed 22.2% of the original 10,414 waits, leaving 31.89 waits/step. The control already had two-graph scheduling. The [optional third graph](../chains/REPORT.md) reduced waits by a further 1.46 per step in separate 2 GiB cache tests but gave inconsistent throughput. It stays off.

### Kernel coverage

Each optimized decode step executed 40 tiled expert calls, 111 tiled dense projections, 80 narrow mixers and 330 fused dense operations. Useful dense dispatches fell from 1,539 to 1,459 per step, down from 2,009 before dense fusion. Dispatch counts exclude expert kernels, residency tests and skipped grids. The [profile validator](../../tools/profile_report.py) checks that successful continuations and waits sum to 41, that each layer executes exactly once, and that kernel coverage matches the settings.

- The [real expert test](projections.jsonl) measured a 24.9%, 22.2% and 13.0% reduction in median GPU time for layers 0, 28 and 36. All 417,792 FP32 outputs matched bitwise across the three packed layouts. Packed sign decoding and two-row activation reuse preserve the previous FP32 evaluation order.
- The [row comparison](rows.jsonl) measured reductions of 9.8% on recurrent QKV/gate, 6.0% on recurrent output, 16.3% on the vocabulary matrix and 44.0% on shared down. The [mixer](dense.jsonl) and [shared SwiGLU](shared.json) improved by 59.7% and 41.2% respectively. These isolated medians share a warm GPU. They cannot be added to estimate single-token latency.
- The [40-layer replay](replay-final.jsonl) used 132.76 ms cold with 290.98 MB of expert reads and 29.78 ms warm with 320 ready hits and zero expert reads. Maximum relative L2 error was 3.3222 × 10⁻⁷. This test omits the dense graph, router and output sampling.

## Accuracy and integration

[All six native tests](ctest.log) passed. The [Gated DeltaNet comparison](delta.jsonl) checked 1, 17 and 64 tokens with maximum absolute error below 3 × 10⁻⁸. The [logit comparison](logits.json) found zero bit changes relative to the previous Metal path across 2,979,840 values at 12 teacher-forced positions. All 12 top choices matched the CPU expert reference, with maximum KL divergence 6.41 × 10⁻¹⁰ or less. A [separate repeated-prompt test](../chains/warm.json) exercised three-graph execution and preserved all 5,959,680 checked Metal logits.

The full checkpoint retains 256 possible experts per layer, the shared expert, Engram and all eight selected experts per evaluated FFN. The extended run covered 1,559 token positions including startup, 24,944 Engram rows, 61,000 evaluated FFN rows and 488,000 expert requests. The last layer runs only for the 199 positions requesting logits. A single decode step still uses 40 × 8 selections.

All nine timed texts and all checked short answers matched the previous build. Exact answers stayed at **5/6 and 19/24**. The same five extended failures remain visible in the [response capture](extended.json). These checks do not establish general coding accuracy. Streaming and function-call tests passed. [OpenCode 1.18.33](opencode.json) returned `42` on the local smoke test. Metal remains the default after the previous [Neural Engine tests](../../docs/neural-engine.md).

## Reproduction

Use the [matched suite commands](../../README.md#reproduce-measurements) with a fresh destination. For the complete final profiling order, run the following after the suite.

```sh
python3 tools/bench.py --profile --speed-only --tokens 128 --repeat 1 --out results/retest/trace.json
python3 tools/bench.py --profile --speed-only --tokens 128 --repeat 1 --no-project --no-tile-dense --no-quad-mixer --no-fuse-shared --out results/retest/control.json
python3 tools/bench.py --profile --speed-only --tokens 128 --repeat 1 --no-project --no-tile-dense --no-quad-mixer --no-fuse-shared --out results/retest/control-repeat.json
python3 tools/bench.py --profile --speed-only --tokens 128 --repeat 1 --out results/retest/trace-repeat.json
python3 tools/profile_report.py results/retest/{trace,control,control-repeat,trace-repeat}.json
python3 tools/trace_compare.py results/fused/longer.json results/retest/{trace,control,control-repeat,trace-repeat}.json
```
