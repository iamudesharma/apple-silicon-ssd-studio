# Native DFlash2 decode

| Run | Emitted | Decode s | tok/s | ms/tok | Target | Draft | Experts | GPU sum | Route wait | Accepted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 127 | 7.759 | 16.37 | 61.09 | 23.39 | 7.03 | 9.60 | 40.02 | 10.50 | 98/144 (68.1%) |
| all | 127 | 7.061 | 17.99 | 55.60 | 29.58 | 6.73 | 0.30 | 36.60 | 10.22 | 98/144 (68.1%) |
| base | 127 | 8.544 | 14.86 | 67.27 | 24.76 | 6.55 | 9.38 | 40.70 | 14.37 | 98/144 (68.1%) |
| batch | 127 | 7.665 | 16.57 | 60.36 | 23.85 | 6.37 | 8.69 | 38.91 | 10.51 | 98/144 (68.1%) |
| batched | 127 | 7.123 | 17.83 | 56.08 | 20.10 | 5.37 | 9.44 | 34.90 | 10.72 | 98/144 (68.1%) |
| combined | 127 | 6.762 | 18.78 | 53.25 | 28.09 | 5.19 | 0.37 | 33.64 | 11.33 | 98/144 (68.1%) |
| handoff | 127 | 7.581 | 16.75 | 59.69 | 32.27 | 6.91 | 0.30 | 39.47 | 11.52 | 98/144 (68.1%) |
| head | 127 | 7.511 | 16.91 | 59.14 | 22.95 | 5.89 | 9.33 | 38.17 | 11.20 | 98/144 (68.1%) |
| mixer | 127 | 7.286 | 17.43 | 57.37 | 20.96 | 6.57 | 8.83 | 36.37 | 10.54 | 98/144 (68.1%) |
| paired | 127 | 7.353 | 17.27 | 57.90 | 20.68 | 6.88 | 9.23 | 36.79 | 10.75 | 98/144 (68.1%) |
| planned | 127 | 6.029 | 21.06 | 47.47 | 17.59 | 5.30 | 8.53 | 31.43 | 11.01 | 98/144 (68.1%) |
| q4 | 127 | 7.803 | 16.28 | 61.44 | 22.46 | 6.85 | 9.79 | 39.10 | 11.71 | 98/144 (68.1%) |
| q5 | 127 | 8.035 | 15.81 | 63.27 | 24.23 | 7.54 | 9.41 | 41.18 | 11.56 | 98/144 (68.1%) |
| q6 | 127 | 8.265 | 15.37 | 65.08 | 24.10 | 7.21 | 10.35 | 41.67 | 12.10 | 98/144 (68.1%) |
| q8 | 127 | 7.798 | 16.29 | 61.40 | 23.47 | 6.19 | 9.59 | 39.24 | 11.77 | 98/144 (68.1%) |
| qkv | 127 | 7.522 | 16.88 | 59.23 | 22.86 | 6.58 | 9.01 | 38.45 | 10.85 | 98/144 (68.1%) |
| queue | 127 | 7.114 | 17.85 | 56.02 | 22.32 | 6.33 | 8.45 | 37.10 | 12.54 | 98/144 (68.1%) |
| queued | 127 | 6.843 | 18.56 | 53.88 | 19.04 | 5.36 | 9.46 | 33.86 | 14.07 | 98/144 (68.1%) |
| repeat | 127 | 7.419 | 17.12 | 58.42 | 22.92 | 6.60 | 8.83 | 38.36 | 10.28 | 98/144 (68.1%) |
| routes | 127 | 6.580 | 19.30 | 51.81 | 21.50 | 6.33 | 8.12 | 35.95 | 10.78 | 98/144 (68.1%) |
| selective | 127 | 7.083 | 17.93 | 55.77 | 19.03 | 5.15 | 9.05 | 33.22 | 12.59 | 98/144 (68.1%) |
| validate | 127 | 9.039 | 14.05 | 71.18 | 21.54 | 6.81 | 17.99 | 46.35 | 10.22 | 98/144 (68.1%) |

GPU and route times are milliseconds per emitted token. Decode excludes the first output token. Rejected rows count toward work only. Target includes expert work encoded in its graph. The Experts column covers separate commands. GPU sum excludes blits and can include overlapping or queued work. Route wait includes reads and slot acquisition. Throughput uses elapsed decode time.

| Run | Cycles | Target rows | Fences T/D | Flushes (per token) | Plans L/R | Handoffs L/R | Depth | Batch mode | Dense mask |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| control | 29 | 173 | 9.59/0.46 | ≈2320 (18.27) | — | — | 4 | off | 0 |
| all | 29 | 173 | 9.59/0.46 | 29 (0.23) | 1160/6920 | 1131/6747 | 8 | handoff | 15 |
| base | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 0 |
| batch | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 1160/6920 | 0/0 | 8 | on | 0 |
| batched | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 1160/6920 | 0/0 | 8 | on | 124 |
| combined | 29 | 173 | 9.59/0.46 | 29 (0.23) | 1160/6920 | 1131/6747 | 8 | handoff | 124 |
| handoff | 29 | 173 | 9.59/0.46 | 29 (0.23) | 1160/6920 | 1131/6747 | 8 | handoff | 0 |
| head | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 32 |
| mixer | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 16 |
| paired | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 15 |
| planned | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 1160/6920 | 0/0 | 8 | off | 124 |
| q4 | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 2 |
| q5 | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 1 |
| q6 | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 4 |
| q8 | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 8 |
| qkv | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 64 |
| queue | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 0/0 | 0/0 | 8 | off | 0 |
| queued | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 0/0 | 0/0 | 8 | off | 124 |
| repeat | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 0 |
| routes | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 1160/6920 | 0/0 | 8 | off | 0 |
| selective | 29 | 173 | 9.59/0.46 | 2320 (18.27) | 0/0 | 0/0 | 4 | off | 124 |
| validate | 29 | 173 | 9.59/0.46 | 1160 (9.13) | 1160/6920 | 0/0 | 8 | verify | 15 |

Fences are target/draft graph synchronizations per emitted token. Queue flushes are separate and can wait on multiple commands. L/R counts layer calls and rows. ≈ marks inferred four-row flushes. A dash means unavailable.

| Run | Peak footprint/RSS/Metal GB | Read GB | Read GB/s | Ready hits | Swap in/out | Swap Δ MiB |
| --- | --- | --- | --- | --- | --- | --- |
| control | 6.475/6.328/6.262 | 4.80 | 0.62 | 94.7% | 0/0 | +0.0 |
| all | 6.290/6.222/6.076 | 4.73 | 0.67 | 89.2% | 0/0 | +0.0 |
| base | 5.746/5.547/5.533 | 6.95 | 0.81 | 92.5% | 0/0 | +0.0 |
| batch | 6.502/6.376/6.288 | 4.37 | 0.57 | 90.0% | 0/0 | +0.0 |
| batched | 6.448/6.353/6.233 | 4.45 | 0.62 | 89.8% | 0/0 | +0.0 |
| combined | 6.292/6.130/6.077 | 5.59 | 0.83 | 87.3% | 0/0 | +0.0 |
| handoff | 6.301/6.128/6.087 | 5.28 | 0.70 | 88.0% | 0/0 | +0.0 |
| head | 6.234/6.104/6.020 | 5.05 | 0.67 | 94.4% | 0/0 | +0.0 |
| mixer | 6.385/6.252/6.171 | 4.76 | 0.65 | 94.5% | 0/0 | +0.0 |
| paired | 6.201/6.061/5.987 | 5.02 | 0.68 | 94.4% | 0/0 | +0.0 |
| planned | 6.392/6.240/6.175 | 4.58 | 0.76 | 89.5% | 0/0 | +0.0 |
| q4 | 6.000/5.860/5.786 | 5.35 | 0.69 | 94.1% | 0/0 | +0.0 |
| q5 | 6.251/6.095/6.034 | 5.25 | 0.65 | 94.2% | 0/0 | +0.0 |
| q6 | 6.202/6.091/5.989 | 5.22 | 0.63 | 94.5% | 0/0 | +0.0 |
| q8 | 6.198/6.035/5.986 | 5.13 | 0.66 | 94.3% | 0/0 | +0.0 |
| qkv | 6.210/6.075/5.996 | 4.95 | 0.66 | 94.5% | 0/0 | +0.0 |
| queue | 6.349/6.216/6.135 | 4.82 | 0.68 | 93.3% | 0/0 | +0.0 |
| queued | 6.348/6.207/6.134 | 4.75 | 0.69 | 93.4% | 0/0 | +0.0 |
| repeat | 6.316/6.293/6.100 | 4.70 | 0.63 | 94.7% | 0/0 | +0.0 |
| routes | 6.311/6.219/6.094 | 4.66 | 0.71 | 89.3% | 0/0 | +0.0 |
| selective | 6.165/6.006/5.951 | 5.65 | 0.80 | 93.7% | 0/0 | +0.0 |
| validate | 7.085/6.933/6.869 | 4.16 | 0.46 | 90.4% | 0/0 | +0.0 |

Peaks cover the run and share memory. Reads are process disk counters during decode. Swap shows task ledger swap-ins and host swap-out pages. The change in usage is host-wide.

| Run | Rows | Serial order/set | Prompt/text | Control order/set | Prompt/text |
| --- | --- | --- | --- | --- | --- |
| control | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| all | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| base | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| batch | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| batched | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| combined | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| handoff | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| head | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| mixer | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| paired | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| planned | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| q4 | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| q5 | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| q6 | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| q8 | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| qkv | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| queue | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| queued | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| repeat | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| routes | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| selective | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |
| validate | 5080 | 1/0 | yes/yes | 0/0 | yes/yes |

Route differences compare all eight IDs per committed decode row, first in rank order and then as sets. Prompt/text reports exact matches for prompt routes and generated text. These checks cover the timed prompt only.

- validate includes the reference projection for bitwise validation
