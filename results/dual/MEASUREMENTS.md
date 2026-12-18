# Offline model measurements

Each run is one server process group. Partial runs retain only captured requests. A dash means unavailable or inapplicable. GB and MB are decimal. MiB and GiB are binary.

## Configurations

| Run | Capture | Model | KV | Thinking budget | Profile | Requested context | Server context | Process cap GB | Metal cap MiB | Disk cap GiB | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | qwen4-16k.json | qwen4-35b-a3b | bf16 | default | balanced | 16384 | 16384 | 10.00 | 6144 | 0.00 | Complete |
| 2 | inkling-bf16.json | inkling-2-mini | bf16 | 0 | balanced | 16384 | 16384 | 10.00 | 8192 | 0.00 | Complete |
| 3 | qwen4-context.json | qwen4-35b-a3b | bf16 | default | balanced | 204800 | 204800 | 10.00 | 7680 | 8.00 | Complete |
| 4 | inkling-context.json | inkling-2-mini | int8 | 0 | performance | 204800 | 204800 | 12.00 | 10368 | 0.00 | Partial · sustained host swap-outs · HTTP Error 503: Service Unavailable {"error":{"message":"server is shutting down","type":"server_error","code":"server_shutdown"}} · missing context-131072, context-200000 |
| 5 | inkling-8g.json | inkling-2-mini | bf16 | default | balanced | 16384 | 16384 | 10.00 | 8192 | 0.00 | Partial · empty SSE · coding incomplete |
| 6 | inkling-16k.json | inkling-2-mini | bf16 | — | balanced | 16384 | — | 10.00 | 6144 | — | Partial · external server exited at startup or timed out · Metal needs 6743621136 bytes, limit 6442450944 bytes · missing cold, warm, sustained · coding incomplete |
| 7 | inkling-short.json | inkling-2-mini | bf16 | — | balanced | 16384 | — | 10.00 | 6912 | — | Partial · external server exited at startup or timed out · 16384 tokens requested, 4593 available · missing cold, warm, sustained · coding incomplete |
| 8 | qwen4-long.json | qwen4-35b-a3b | bf16 | — | balanced | 204800 | — | 10.00 | 6656 | — | Partial · external server exited at startup or timed out · 204800 tokens requested, 127249 available · missing context-16384, context-32768, context-65536, context-131072, context-200000 |
| 9 | qwen4-ssd.json | qwen4-35b-a3b | bf16 | — | balanced | 204800 | 204800 | 10.00 | 7680 | 8.00 | Partial · padding does not match the loaded tokenizer · missing context-16384, context-32768, context-65536, context-131072, context-200000 |
| 10 | inkling-200k.json | inkling-2-mini | int8 | — | performance | 204800 | 204800 | 12.00 | 10368 | 0.00 | Partial · cumulative host swap-out limit · HTTP Error 503: Service Unavailable {"error":{"message":"server is shutting down","type":"server_error","code":"server_shutdown"}} · missing context-200000 |
| 11 | inkling-chunk-check.json | inkling-2-mini | int8 | 0 | performance | 135168 | 135168 | 12.00 | 8704 | 0.00 | Complete |
| 12 | inkling-chunk-131k.json | inkling-2-mini | int8 | 0 | performance | 135168 | 135168 | 12.00 | 8704 | 0.00 | Complete |
| 13 | inkling-chunk-200k.json | inkling-2-mini | int8 | — | performance | 204800 | 204800 | 12.00 | 9600 | 0.00 | Partial · cumulative host swap-out limit · HTTP Error 503: Service Unavailable {"error":{"message":"server is shutting down","type":"server_error","code":"server_shutdown"}} · missing context-200000 |

## Memory and host conditions

| Run | Footprint GB | RSS GB | Lifetime sum GB | Metal GB | Min headroom MiB | Swap in MiB | Swap out MiB | Pressure | Thermal |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.709 | 1.839 | 6.729 | 5.511 | 2364 | 0.19 | 79.81 | normal | nominal |
| 2 | 7.021 | 1.781 | 7.202 | 5.987 | 2027 | 0.56 | 0.69 | warning | nominal |
| 3 | 8.056 | 3.355 | 8.468 | 7.150 | 1398 | 2.25 | 0.00 | normal, warning | nominal |
| 4 | 8.620 | 1.845 | 9.168 | 7.306 | 1162 | 221.41 | 1869.56 | warning | nominal |
| 5 | 7.124 | 1.811 | 7.263 | 5.987 | 1851 | 0.50 | 0.00 | warning | nominal |
| 6 | 0.692 | 1.073 | 0.855 | — | 8501 | 0.06 | 4.88 | — | — |
| 7 | 5.001 | 1.484 | 5.506 | — | 3886 | 0.12 | 0.00 | — | — |
| 8 | 4.223 | 1.349 | 4.283 | — | 7614 | 0.06 | 2.62 | — | — |
| 9 | 5.462 | 1.678 | 5.669 | 4.617 | 2933 | 0.69 | 0.00 | normal | nominal |
| 10 | 8.632 | 2.027 | 9.178 | 5.754 | 1436 | 88.47 | 451.75 | normal | nominal |
| 11 | 7.205 | 1.891 | 7.501 | 6.320 | 2116 | 7.89 | 0.00 | normal | nominal |
| 12 | 8.407 | 1.819 | 8.805 | 7.578 | 1393 | 14.00 | 0.62 | normal, warning | nominal |
| 13 | 8.942 | 2.070 | 9.510 | 5.364 | 1330 | 182.89 | 396.19 | normal | nominal |

The first two peaks are sampled across the process group. Lifetime sum adds process high-water marks that may occur at different times. Metal is the highest reported allocation peak. Memory measures overlap. Swap deltas cover the whole Mac. Pressure and thermal readings are snapshots.

## System-wide peaks

| Run | Wired GB | Compressor GB |
|---|---|---|
| 1 | 9.405 | 2.068 |
| 2 | 9.875 | 2.391 |
| 3 | 11.052 | 4.262 |
| 4 | 10.921 | 5.815 |
| 5 | 9.634 | 2.426 |
| 6 | 2.676 | 1.591 |
| 7 | 6.781 | 1.566 |
| 8 | 3.854 | 1.584 |
| 9 | 8.359 | 1.899 |
| 10 | 9.556 | 5.347 |
| 11 | 10.053 | 2.888 |
| 12 | 11.462 | 4.224 |
| 13 | 9.426 | 4.975 |

## Per-request throughput

| Run | Request | Input | Prefill | Output | Steps | Prompt t/s | TTFT s | Decode t/s | Wall s | Wall t/s | Accepted / drafted | Finish |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cold | 54 | 54 | 128 | 127 | 69.53 | 0.779 | 30.46 | 4.95 | 25.85 | 96/129 (74.4%) | length |
| 1 | warm | 54 | 54 | 128 | 127 | 70.31 | 0.768 | 30.83 | 4.89 | 26.17 | 94/118 (79.7%) | length |
| 1 | sustained | 54 | 54 | 512 | 511 | 70.69 | 0.764 | 29.72 | 17.96 | 28.51 | 361/413 (87.4%) | length |
| 1 | pagination_bug | 158 | 158 | 34 | 33 | 106.01 | 1.491 | 28.47 | 2.65 | 12.82 | 25/31 (80.6%) | stop |
| 1 | ledger | 135 | 135 | 50 | 49 | 97.08 | 1.391 | 43.33 | 2.52 | 19.81 | 40/40 (100.0%) | stop |
| 1 | lru_trace | 113 | 113 | 50 | 49 | 85.71 | 1.319 | 29.60 | 2.98 | 16.80 | 32/36 (88.9%) | stop |
| 1 | tariff_revision 1 | 117 | 117 | 59 | 58 | 89.01 | 1.315 | 38.40 | 2.83 | 20.87 | 47/50 (94.0%) | stop |
| 1 | tariff_revision 2 | 288 | 160 | 98 | 97 | 90.49 | 1.770 | 36.68 | 4.42 | 22.19 | 80/85 (94.1%) | stop |
| 2 | cold | 46 | 46 | 128 | 127 | 28.66 | 1.606 | 19.14 | 8.24 | 15.53 | 99/124 (79.8%) | length |
| 2 | warm | 46 | 46 | 128 | 127 | 30.37 | 1.515 | 19.01 | 8.20 | 15.61 | 98/121 (81.0%) | length |
| 2 | sustained | 46 | 46 | 230 | 229 | 30.92 | 1.488 | 20.34 | 12.75 | 18.04 | 175/191 (91.6%) | stop |
| 2 | pagination_bug | 159 | 159 | 72 | 71 | 73.24 | 2.171 | 18.79 | 5.95 | 12.10 | 54/66 (81.8%) | stop |
| 2 | ledger | 130 | 130 | 56 | 55 | 64.62 | 2.012 | 23.09 | 4.40 | 12.74 | 44/49 (89.8%) | stop |
| 2 | lru_trace | 110 | 110 | 69 | 68 | 57.32 | 1.919 | 19.27 | 5.45 | 12.66 | 50/60 (83.3%) | stop |
| 2 | tariff_revision 1 | 110 | 110 | 85 | 84 | 59.27 | 1.856 | 21.74 | 5.72 | 14.86 | 63/74 (85.1%) | stop |
| 2 | tariff_revision 2 | 299 | 203 | 113 | 112 | 92.97 | 2.185 | 24.60 | 6.74 | 16.76 | 93/94 (98.9%) | stop |
| 3 | context-16384 | 16384 | 16384 | 192 | 191 | 334.04 | 49.049 | 15.63 | 61.29 | 3.13 | 129/166 (77.7%) | length |
| 3 | context-32768 | 32768 | 32768 | 192 | 191 | 315.68 | 103.802 | 16.05 | 115.74 | 1.66 | 123/151 (81.5%) | length |
| 3 | context-65536 | 65536 | 65536 | 192 | 191 | 287.84 | 227.683 | 16.68 | 239.19 | 0.80 | 123/141 (87.2%) | length |
| 3 | context-131072 | 131072 | 131072 | 192 | 191 | 276.61 | 473.854 | 13.95 | 487.67 | 0.39 | 120/172 (69.8%) | length |
| 3 | context-200000 | 200000 | 200000 | 154 | 153 | 273.39 | 731.553 | 14.63 | 742.20 | 0.21 | 104/122 (85.2%) | stop |
| 4 | cold | 46 | 46 | 128 | 127 | 28.91 | 1.593 | 19.40 | 8.15 | 15.71 | 100/123 (81.3%) | length |
| 4 | warm | 46 | 46 | 128 | 127 | 30.12 | 1.528 | 19.15 | 8.16 | 15.68 | 97/119 (81.5%) | length |
| 4 | sustained | 46 | 46 | 234 | 233 | 31.11 | 1.479 | 20.31 | 12.96 | 18.06 | 180/208 (86.5%) | stop |
| 4 | context-16384 | 16384 | 16384 | 192 | 191 | 250.27 | 65.465 | 15.60 | 77.72 | 2.47 | 163/168 (97.0%) | length |
| 4 | context-32768 | 32768 | 32768 | 113 | 112 | 236.96 | 138.287 | 12.68 | 147.16 | 0.77 | 61/83 (73.5%) | stop |
| 4 | context-65536 | 65536 | 65536 | 112 | 111 | 210.17 | 311.828 | 12.25 | 320.96 | 0.35 | 68/95 (71.6%) | stop |
| 4 | pagination_bug | 159 | 159 | 72 | 71 | 73.16 | 2.174 | 19.27 | 5.86 | 12.28 | 55/64 (85.9%) | stop |
| 4 | ledger | 130 | 130 | 56 | 55 | 65.04 | 1.999 | 23.13 | 4.38 | 12.79 | 44/50 (88.0%) | stop |
| 4 | lru_trace | 110 | 110 | 65 | 64 | 57.86 | 1.901 | 18.56 | 5.35 | 12.14 | 46/57 (80.7%) | stop |
| 4 | tariff_revision 1 | 110 | 110 | 89 | 88 | 59.75 | 1.841 | 24.28 | 5.47 | 16.27 | 72/73 (98.6%) | stop |
| 4 | tariff_revision 2 | 303 | 207 | 126 | 125 | 93.58 | 2.213 | 22.33 | 7.81 | 16.13 | 106/113 (93.8%) | stop |
| 5 | cold | 46 | 46 | 128 | 127 | 28.96 | 1.590 | 20.73 | 7.72 | 16.58 | 96/110 (87.3%) | length |
| 5 | warm | 46 | 46 | 128 | 127 | 30.50 | 1.509 | 20.28 | 7.77 | 16.47 | 93/104 (89.4%) | length |
| 5 | sustained | 46 | 46 | 512 | 511 | 31.15 | 1.477 | 17.97 | 29.92 | 17.11 | 335/409 (81.9%) | length |
| 11 | cold | 46 | 46 | 128 | 127 | 29.57 | 1.557 | 20.20 | 7.85 | 16.31 | 100/122 (82.0%) | length |
| 11 | warm | 46 | 46 | 128 | 127 | 31.36 | 1.467 | 19.90 | 7.85 | 16.30 | 98/119 (82.4%) | length |
| 11 | sustained | 46 | 46 | 247 | 246 | 31.35 | 1.468 | 20.13 | 13.69 | 18.04 | 189/217 (87.1%) | stop |
| 11 | context-32768 | 32768 | 32768 | 113 | 112 | 228.53 | 143.385 | 13.30 | 151.84 | 0.74 | 64/101 (63.4%) | stop |
| 11 | pagination_bug | 159 | 159 | 72 | 71 | 73.11 | 2.175 | 18.81 | 5.95 | 12.10 | 55/63 (87.3%) | stop |
| 11 | ledger | 130 | 130 | 56 | 55 | 60.79 | 2.139 | 22.16 | 4.62 | 12.11 | 44/50 (88.0%) | stop |
| 11 | lru_trace | 110 | 110 | 65 | 64 | 57.18 | 1.924 | 19.30 | 5.24 | 12.39 | 47/55 (85.5%) | stop |
| 11 | tariff_revision 1 | 110 | 110 | 89 | 88 | 59.35 | 1.853 | 23.58 | 5.59 | 15.93 | 71/72 (98.6%) | stop |
| 11 | tariff_revision 2 | 303 | 111 | 126 | 125 | 60.51 | 1.835 | 22.22 | 7.46 | 16.88 | 105/108 (97.2%) | stop |
| 12 | context-131072 | 131072 | 131072 | 90 | 89 | 160.39 | 817.195 | 11.31 | 825.20 | 0.11 | 62/135 (45.9%) | stop |

Input includes template and cached tokens. Prompt rate uses processed prefill tokens. TTFT is server time to first token. Decode counts only emitted steps after that token. Reported tokens include reasoning when present. Different tokenizers produce different counts. Wall rate uses all output tokens over client elapsed time. Length means the token limit was reached. Cold and warm use distinct prompt salts. Only the tariff follow-up shares its conversation salt.

## Model timing and resources

| Run | Request | CPU % | GPU prefill s | GPU decode ms/step | Cycles | Steps/cycle | ms/cycle | KV after GB | Metal peak so far GB |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cold | 107.1 | 0.759 | 32.66 | 31 | 4.10 | 134.48 | 0.130 | 5.511 |
| 1 | warm | 105.0 | 0.755 | 32.26 | 32 | 3.97 | 128.74 | 0.130 | 5.511 |
| 1 | sustained | 109.7 | 0.751 | 33.46 | 123 | 4.15 | 139.79 | 0.130 | 5.511 |
| 2 | cold | 112.6 | 1.596 | 52.05 | 26 | 4.88 | 255.18 | 0.147 | 5.987 |
| 2 | warm | 113.7 | 1.499 | 52.42 | 27 | 4.70 | 247.47 | 0.147 | 5.987 |
| 2 | sustained | 115.8 | 1.478 | 48.98 | 43 | 5.33 | 261.79 | 0.147 | 5.987 |
| 3 | context-16384 | 36.7 | 48.691 | 63.67 | 52 | 3.67 | 234.98 | 0.524 | 5.164 |
| 3 | context-32768 | 26.4 | 102.780 | 61.65 | 55 | 3.47 | 216.44 | 1.216 | 5.923 |
| 3 | context-65536 | 22.5 | 221.786 | 59.61 | 50 | 3.82 | 228.99 | 1.562 | 6.587 |
| 3 | context-131072 | 19.9 | 462.444 | 71.07 | 63 | 3.03 | 217.34 | 1.772 | 7.150 |
| 3 | context-200000 | 20.7 | 722.307 | 67.90 | 42 | 3.64 | 248.98 | 1.143 | 7.150 |
| 4 | cold | 112.1 | 1.581 | 51.33 | 28 | 4.54 | 233.82 | 0.104 | 5.754 |
| 4 | warm | 113.1 | 1.473 | 52.02 | 26 | 4.88 | 255.12 | 0.104 | 5.754 |
| 4 | sustained | 115.3 | 1.460 | 49.07 | 43 | 5.42 | 266.84 | 0.104 | 5.754 |
| 4 | context-16384 | 32.0 | 63.402 | 63.96 | 29 | 6.59 | 422.07 | 0.519 | 6.480 |
| 4 | context-32768 | 19.6 | 135.685 | 77.44 | 33 | 3.39 | 267.71 | 0.830 | 6.787 |
| 4 | context-65536 | 13.7 | 307.229 | 80.10 | 34 | 3.26 | 266.50 | 1.350 | 7.306 |
| 5 | cold | 112.6 | 1.581 | 48.03 | 28 | 4.54 | 218.82 | 0.147 | 5.987 |
| 5 | warm | 114.4 | 1.492 | 49.08 | 28 | 4.54 | 223.64 | 0.147 | 5.987 |
| 5 | sustained | 116.5 | 1.463 | 55.41 | 139 | 3.68 | 204.58 | 0.147 | 5.987 |
| 11 | cold | 120.3 | 1.545 | 49.31 | 28 | 4.54 | 224.55 | 0.104 | 5.295 |
| 11 | warm | 121.0 | 1.454 | 50.05 | 25 | 5.08 | 255.31 | 0.104 | 5.295 |
| 11 | sustained | 119.2 | 1.457 | 49.48 | 46 | 5.35 | 265.62 | 0.104 | 5.295 |
| 11 | context-32768 | 31.5 | 141.783 | 74.34 | 33 | 3.39 | 255.11 | 0.830 | 6.320 |
| 12 | context-131072 | 21.8 | 801.174 | 88.11 | 27 | 3.30 | 291.44 | 2.491 | 7.578 |

CPU covers the measured server family with 100% per core. GPU durations use the runtime’s model counters, which can include stalls. Each cycle rate uses emitted steps. KV and Metal overlap.

## Requests with reasoning

| Run | Request | Reasoning tokens | Total output tokens | Answer characters |
|---|---|---|---|---|
| 5 | cold | 126 | 128 | 0 |
| 5 | warm | 126 | 128 | 0 |
| 5 | sustained | 503 | 512 | 13 |

A high decode rate can coincide with an empty visible answer. The thinking budget is the request setting. Default means the field was omitted.

## Request reads and cache hits

| Run | Request | Process GB | Process GB/s | Weights GB | Expert hits / routed | Table hits / unique | KV spill MB | KV restore MB | Demotions | Restores |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | cold | 19.51 | 3.94 | 19.50 | 17478/28537 (61.2%) | 976/2536 (38.5%) | 0.00 | 0.00 | 0 | 0 |
| 1 | warm | 19.05 | 3.89 | 19.05 | 17552/28050 (62.6%) | 2232/2392 (93.3%) | 0.00 | 0.00 | 0 | 0 |
| 1 | sustained | 65.00 | 3.62 | 64.98 | 68908/110689 (62.3%) | 5568/8888 (62.6%) | 0.00 | 0.00 | 0 | 0 |
| 2 | cold | 31.73 | 3.85 | 33.36 | 19347/29936 (64.6%) | — | 0.00 | 0.00 | 0 | 0 |
| 2 | warm | 31.41 | 3.83 | 33.68 | 19979/30609 (65.3%) | — | 0.00 | 0.00 | 0 | 0 |
| 2 | sustained | 48.20 | 3.78 | 51.80 | 33288/50546 (65.9%) | — | 0.00 | 0.00 | 0 | 0 |
| 3 | context-16384 | 124.61 | 2.03 | 124.56 | 10955/48129 (22.8%) | 2112/3632 (58.1%) | 0.00 | 0.00 | 0 | 0 |
| 3 | context-32768 | 195.17 | 1.69 | 195.16 | 15190/47544 (31.9%) | 2744/3504 (78.3%) | 0.00 | 0.00 | 0 | 0 |
| 3 | context-65536 | 350.34 | 1.46 | 350.32 | 13360/45920 (29.1%) | 3104/3352 (92.6%) | 264.24 | 0.00 | 384 | 0 |
| 3 | context-131072 | 660.22 | 1.35 | 659.86 | 15884/52600 (30.2%) | 3384/3896 (86.9%) | 1408.60 | 277.50 | 2047 | 0 |
| 3 | context-200000 | 1033.42 | 1.39 | 965.41 | 10091/36996 (27.3%) | 2576/2720 (94.7%) | 352.32 | 67928.75 | 512 | 0 |
| 4 | cold | 31.52 | 3.87 | 33.16 | 18982/29501 (64.3%) | — | 0.00 | 0.00 | 0 | 0 |
| 4 | warm | 31.16 | 3.82 | 33.44 | 19992/30558 (65.4%) | — | 0.00 | 0.00 | 0 | 0 |
| 4 | sustained | 50.10 | 3.87 | 53.86 | 34437/52649 (65.4%) | — | 0.00 | 0.00 | 0 | 0 |
| 4 | context-16384 | 90.10 | 1.16 | 99.89 | 21978/42657 (51.5%) | — | 0.00 | 0.00 | 0 | 0 |
| 4 | context-32768 | 90.45 | 0.61 | 95.96 | 24305/34556 (70.3%) | — | 0.00 | 0.00 | 0 | 0 |
| 4 | context-65536 | 141.15 | 0.44 | 150.89 | 23254/34064 (68.3%) | — | 0.00 | 0.00 | 0 | 0 |
| 5 | cold | 28.39 | 3.68 | 29.77 | 19084/28206 (67.7%) | — | 0.00 | 0.00 | 0 | 0 |
| 5 | warm | 28.07 | 3.61 | 30.05 | 19840/28946 (68.5%) | — | 0.00 | 0.00 | 0 | 0 |
| 5 | sustained | 100.95 | 3.37 | 108.37 | 95291/132966 (71.7%) | — | 0.00 | 0.00 | 0 | 0 |
| 11 | cold | 29.50 | 3.76 | 33.15 | 18888/29383 (64.3%) | — | 0.00 | 0.00 | 0 | 0 |
| 11 | warm | 29.37 | 3.74 | 33.30 | 19609/30100 (65.1%) | — | 0.00 | 0.00 | 0 | 0 |
| 11 | sustained | 52.10 | 3.81 | 57.00 | 36841/56175 (65.6%) | — | 0.00 | 0.00 | 0 | 0 |
| 11 | context-32768 | 216.02 | 1.42 | 241.38 | 25731/36645 (70.2%) | — | 0.00 | 0.00 | 0 | 0 |
| 12 | context-131072 | 843.72 | 1.02 | 864.81 | 20270/31363 (64.6%) | — | 0.00 | 0.00 | 0 | 0 |

Process reads use matching process IDs before and after a request, divided by wall time for GB/s. Weight and KV byte counts come from engine counters. KV spill counts page demotion writes. Expert and lookup-table hit ratios cover decode only. Counters can overlap.

## Build transcript checks

| Run | Request | Actual input | Exact length | Ticket and values | Return statement |
|---|---|---|---|---|---|
| 3 | context-16384 | 16384 | yes | pass | pass |
| 3 | context-32768 | 32768 | yes | pass | pass |
| 3 | context-65536 | 65536 | yes | pass | pass |
| 3 | context-131072 | 131072 | yes | pass | pass |
| 3 | context-200000 | 200000 | yes | pass | pass |
| 4 | context-16384 | 16384 | yes | fail | fail |
| 4 | context-32768 | 32768 | yes | pass | pass |
| 4 | context-65536 | 65536 | yes | pass | pass |
| 11 | context-32768 | 32768 | yes | pass | pass |
| 12 | context-131072 | 131072 | yes | pass | pass |

Checks require 641783, 20, 91 on line one and multiplication of price and qty on line two. Explanations and proposed tests were not scored.

## Coding and API checks

| Run | Cases passed / captured | Pages | Reserve | LRU | Tariff turns 1 / 2 | SSE | Tool |
|---|---|---|---|---|---|---|---|
| 1 | 2/4 | incorrect | pass | incorrect | pass / pass | pass | pass |
| 2 | 2/4 | pass | pass | incorrect | incorrect / incorrect | pass | pass |
| 4 | 3/4 | pass | pass | incorrect | pass / pass | pass | pass |
| 5 | — | — | — | — | — | fail | — |
| 11 | 3/4 | pass | pass | incorrect | pass / pass | pass | pass |

The report regrades captured answers with coding-v3 and leaves the raw captures unchanged. The checker permits a literal ValueError guard and fails the answer if a test reaches it. The tariff case allows bounded iteration over the supplied unit count, through 12,345. Run 2 changed from 1/4 to 2/4. Run 4 changed from 2/4 to 3/4.

The four coding cases use a bounded Python subset or an exact cache trace. Zero entries require zero pages. Both tariff turns must pass. Unsupported responses remain unverified. The API checks are separate.

## First failure per coding turn

| Run | Task | Status | Evidence |
|---|---|---|---|
| 1 | pagination_bug | incorrect | input &#91;0,7], expected 0, got 1 |
| 1 | lru_trace | incorrect | expected {"hits":3,"misses":7,"evicted":&#91;"B","C","A","B"],"oldest_first":&#91;"D","E","A"]}, got {"hits":4,"misses":6,"evicted":&#91;"B","C","D","E","B","C"],"oldest_first":&#91;"A","D","A"]} |
| 2 | lru_trace | incorrect | expected {"hits":3,"misses":7,"evicted":&#91;"B","C","A","B"],"oldest_first":&#91;"D","E","A"]}, got {"hits":4,"misses":6,"evicted":&#91;"C","A","B","D","E"],"oldest_first":&#91;"D","E","A"]} |
| 2 | tariff_revision 1 | incorrect | input &#91;1], expected 0, got 2 |
| 2 | tariff_revision 2 | incorrect | input &#91;1], expected 0, got 2 |
| 4 | lru_trace | incorrect | expected {"hits":3,"misses":7,"evicted":&#91;"B","C","A","B"],"oldest_first":&#91;"D","E","A"]}, got {"hits":4,"misses":6,"evicted":&#91;"C","A","B","D"],"oldest_first":&#91;"E","A","A"]} |
| 11 | lru_trace | incorrect | expected {"hits":3,"misses":7,"evicted":&#91;"B","C","A","B"],"oldest_first":&#91;"D","E","A"]}, got {"hits":4,"misses":6,"evicted":&#91;"C","A","B","D"],"oldest_first":&#91;"E","A","A"]} |
