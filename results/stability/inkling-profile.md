# Inkling and Qwen4 phase profile on M1 Pro

For the same short prompt and two 128-token responses each, **Inkling took 52.43 ms per emitted decode token vs 32.63 ms for Qwen4**. Inkling had a higher expert hit rate (65.0% vs 61.9%) but read 218.0 vs 123.0 MB of expert data per token. Its expert host work measured 21.71 vs 11.27 ms per token. These timings overlap. They do not identify how much faster either model would run with a faster SSD.

## Saved inputs

- **R1** [qwen4-16k.json](../dual/qwen4-16k.json) · qwen4 release · balanced, 16384 context, 6144 MiB Metal limit · bf16 KV, 675840 B/page · 1771 initial expert slots · 559.4 MB planned shared prefill · Complete
- **R2** [inkling-bf16.json](../dual/inkling-bf16.json) · inkling release · balanced, 16384 context, 8192 MiB Metal limit · bf16 KV, 1048576 B/page · 896 initial expert slots · 1056.0 MB planned shared prefill · Complete
- **R3** [inkling-chunk-check.json](../dual/inkling-chunk-check.json) · inkling one-chunk trial · performance, 135168 context, 8704 MiB Metal limit · int8 KV, 540672 B/page · 896 initial expert slots · 596.8 MB planned shared prefill · Complete
- **R4** [inkling-chunk-131k.json](../dual/inkling-chunk-131k.json) · inkling one-chunk trial · performance, 135168 context, 8704 MiB Metal limit · int8 KV, 540672 B/page · 896 initial expert slots · 596.8 MB planned shared prefill · Complete

The first two labels in each short run use separate prompt salts. Warm means the process remained loaded. Longer outputs can end at different lengths. Rates use uncached input rows or emitted output tokens after the first. The first token belongs to prefill. All deltas come from the snapshots immediately bracketing one request. A dash marks unavailable data.

Each time is in **ms per token**. API covers the reported phase. Model wall covers model commands. The [GPU span](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/metal/MetalBackend.hpp#L302-L310) includes time between command buffers, including CPU and storage waits. Expert [pickup, work and resume](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/metal/MetalBackend.mm#L828-L842) are sums over measured host steps divided by tokens. These are overlapping views, so adding them or subtracting them to estimate kernel time would be misleading.

Expert hits use [distinct routes per load](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/ExpertStore.cpp#L557-L588). The ahead column counts misses fully covered by read-ahead. Expert bytes already include [speculative reads](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/ExpertStore.cpp#L817-L835). Table hits use unique lookup rows. MB and GB are decimal.

## Prefill

| Request | Tokens | t/s | API | Model wall | GPU span | Pickup / work / resume | Experts GB | MB/token | Hit | Ahead | Table hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 cold | 54 | 69.53 | 14.38 | 14.18 | 14.06 | 0.06 / 4.87 / 0.26 | 3.62 | 67.00 | 17.5% | 52.0% | 0.0% |
| R1 warm | 54 | 70.31 | 14.22 | 14.18 | 13.98 | 0.07 / 5.11 / 0.27 | 3.69 | 68.33 | 15.1% | 50.9% | 100.0% |
| R1 sustained | 54 | 70.69 | 14.15 | 14.10 | 13.92 | 0.07 / 5.10 / 0.29 | 3.70 | 68.57 | 14.5% | 50.8% | 100.0% |
| R2 cold | 46 | 28.66 | 34.89 | 34.82 | 34.70 | 0.17 / 18.40 / 1.06 | 5.87 | 127.71 | 26.7% | 8.8% | — |
| R2 warm | 46 | 30.37 | 32.93 | 32.88 | 32.58 | 0.18 / 17.25 / 1.03 | 5.80 | 125.98 | 27.5% | 8.4% | — |
| R2 sustained | 46 | 30.92 | 32.34 | 32.30 | 32.12 | 0.17 / 16.90 / 0.96 | 5.83 | 126.79 | 27.1% | 8.4% | — |
| R3 cold | 46 | 29.57 | 33.82 | 33.75 | 33.60 | 0.17 / 17.75 / 1.19 | 5.86 | 127.33 | 26.6% | 8.5% | — |
| R3 warm | 46 | 31.36 | 31.89 | 31.84 | 31.60 | 0.17 / 16.79 / 0.96 | 5.81 | 126.24 | 27.1% | 8.7% | — |
| R3 sustained | 46 | 31.35 | 31.90 | 31.86 | 31.68 | 0.17 / 16.84 / 0.95 | 5.82 | 126.55 | 27.1% | 8.3% | — |
| R3 context-32768 | 32768 | 228.53 | 4.38 | 4.37 | 4.33 | 0.01 / 0.05 / 0.39 | 211.07 | 6.44 | 16.8% | 94.4% | — |
| R4 context-131072 | 131072 | 160.39 | 6.23 | 6.23 | 6.11 | 0.01 / 0.04 / 0.45 | 835.47 | 6.37 | 18.0% | 93.7% | — |

## Decode

| Request | Tokens | t/s | API | Model wall | GPU span | Pickup / work / resume | Experts GB | MB/token | Hit | Ahead | Table hit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 cold | 127 | 30.46 | 32.83 | 32.75 | 32.66 | 0.35 / 11.36 / 2.02 | 15.88 | 125.07 | 61.2% | 41.2% | 38.5% |
| R1 warm | 127 | 30.83 | 32.44 | 32.35 | 32.26 | 0.36 / 11.19 / 2.06 | 15.36 | 120.91 | 62.6% | 40.4% | 93.3% |
| R1 sustained | 511 | 29.72 | 33.65 | 33.56 | 33.46 | 0.38 / 10.99 / 2.22 | 61.27 | 119.91 | 62.3% | 41.1% | 62.6% |
| R2 cold | 127 | 19.14 | 52.24 | 52.16 | 52.05 | 0.48 / 21.65 / 4.34 | 27.49 | 216.43 | 64.6% | 39.5% | — |
| R2 warm | 127 | 19.01 | 52.61 | 52.54 | 52.42 | 0.50 / 21.77 / 4.46 | 27.88 | 219.56 | 65.3% | 38.5% | — |
| R2 sustained | 229 | 20.34 | 49.16 | 49.08 | 48.98 | 0.49 / 19.77 / 4.34 | 45.97 | 200.73 | 65.9% | 38.5% | — |
| R3 cold | 127 | 20.20 | 49.51 | 49.43 | 49.31 | 0.46 / 20.94 / 4.12 | 27.29 | 214.92 | 64.3% | 39.9% | — |
| R3 warm | 127 | 19.90 | 50.26 | 50.17 | 50.05 | 0.49 / 20.96 / 4.29 | 27.49 | 216.49 | 65.1% | 39.2% | — |
| R3 sustained | 246 | 20.13 | 49.67 | 49.58 | 49.48 | 0.47 / 20.57 / 4.24 | 51.18 | 208.03 | 65.6% | 38.3% | — |
| R3 context-32768 | 112 | 13.30 | 75.17 | 74.57 | 74.34 | 0.86 / 25.26 / 7.55 | 30.31 | 270.61 | 70.2% | 43.5% | — |
| R4 context-131072 | 89 | 11.31 | 88.42 | 88.31 | 88.11 | 0.74 / 32.43 / 5.86 | 29.35 | 329.74 | 64.6% | 41.4% | — |

## Speculation, process activity and KV

| Request | Verify | Spec cycles | Batches | Accepted/drafted | Accept | Wall s | CPU s | Process GB | GB/s | Weight GB | Table MB | KV MB | KV spill read MB | Demotions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 cold | auto | 31 | — | 96/129 | 74.4% | 4.95 | 5.30 | 19.51 | 3.94 | 19.50 | 0.207 | 129.8 | 0.00 | 0 |
| R1 warm | auto | 32 | — | 94/118 | 79.7% | 4.89 | 5.13 | 19.05 | 3.89 | 19.05 | 0.012 | 129.8 | 0.00 | 0 |
| R1 sustained | auto | 123 | — | 361/413 | 87.4% | 17.96 | 19.71 | 65.00 | 3.62 | 64.98 | 0.359 | 129.8 | 0.00 | 0 |
| R2 cold | auto | 26 | — | 99/124 | 79.8% | 8.24 | 9.28 | 31.73 | 3.85 | 33.36 | 0.000 | 146.8 | 0.00 | 0 |
| R2 warm | auto | 27 | — | 98/121 | 81.0% | 8.20 | 9.32 | 31.41 | 3.83 | 33.68 | 0.000 | 146.8 | 0.00 | 0 |
| R2 sustained | auto | 43 | — | 175/191 | 91.6% | 12.75 | 14.77 | 48.20 | 3.78 | 51.80 | 0.000 | 146.8 | 0.00 | 0 |
| R3 cold | auto | 28 | — | 100/122 | 82.0% | 7.85 | 9.44 | 29.50 | 3.76 | 33.15 | 0.000 | 103.8 | 0.00 | 0 |
| R3 warm | auto | 25 | — | 98/119 | 82.4% | 7.85 | 9.50 | 29.37 | 3.74 | 33.30 | 0.000 | 103.8 | 0.00 | 0 |
| R3 sustained | auto | 46 | — | 189/217 | 87.1% | 13.69 | 16.31 | 52.10 | 3.81 | 57.00 | 0.000 | 103.8 | 0.00 | 0 |
| R3 context-32768 | auto | 33 | — | 64/101 | 63.4% | 151.84 | 47.88 | 216.02 | 1.42 | 241.38 | 0.000 | 830.5 | 0.00 | 0 |
| R4 context-131072 | auto | 27 | — | 62/135 | 45.9% | 825.20 | 179.73 | 843.72 | 1.02 | 864.81 | 0.000 | 2491.4 | 0.00 | 0 |

Spec cycles count [only cycles that proposed eligible tokens](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/engine/Engine.cpp#L2013-L2019). The [eligible draft count](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/Runtime.cpp#L3446-L3467) excludes some verified rows. Auto is a policy. Exact verification widths and per-request scheduler batches were absent from the original snapshots. Neither token proposals nor acceptance count as additional emitted tokens.

CPU seconds sum user and system time across the same [process family](../../tools/peer_bench.py#L26-L37). Process reads divided by client wall time give whole-request GB/s. Physical NVMe throughput, queue waits and per-phase CPU utilization were not recorded. KV is allocated pool size after each request, including free pages. The spill and demotion columns count KV tier activity only.

Expert reads for both phases plus lookup bytes reconcile exactly to weight reads in 11/11 requests (0 mismatches, 0 missing comparisons). Process reads and weight traffic overlap. Count each view separately.

## Architecture and missing attribution

- [Inkling](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/Inkling2Loop.hpp#L3-L32) repeats blocks 6–17 three times, so 24 weight blocks produce 48 attention applications, each with KV state. It selects eight of 128 experts of width 1,152. Twenty physical attention layers have a 1,024-token sliding window.
- [Qwen4](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/Qwen4Exp.hpp#L170-L215) has 40 layers with full attention every fourth layer and Gated DeltaNet elsewhere. It selects eight of 256 experts of width 512 and streams a separate per-layer lookup table. Both base captures used BF16 KV. The longer Inkling runs changed KV format, prefill grouping and memory settings together. Their differences cannot isolate a single change.
- For exact batch counts, capture [scheduler.decode_batches](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/engine/Status.cpp#L662-L666) at each boundary. To separate [draft and target verification](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/Runtime.cpp#L4366-L4414), mark the [existing command split](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/metal/MetalBackend.mm#L2271-L2282) and record completed buffer timestamps, the intervening gap and actual verify rows. Target time includes commit. The [upstream per-dispatch profiler](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/dev/benchmarks/decode_profile.mm#L1-L59) changes execution order and synchronization. Its isolated replay times cannot establish live kernel shares.

Regenerate with `python3 -B tools/inkling_profile.py`. Append further saved runs with `--add PATH.json` and select a new report with `--out PATH.md`.
