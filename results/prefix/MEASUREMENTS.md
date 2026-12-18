# Same-worker prefix measurements

All rates are measured. The server excludes the first emission from decode. Elapsed times start at client submission. OpenCode includes launching the CLI. Each addition keeps the entire prior user message and appends new text. The input count includes the template. Replayed tokens are fresh minus the addition.

## Input reuse and latency

| Trial | Input | Cached | Fresh | Replay | Out | Server TTFT s | First SSE text s | CLI text s | Complete s | Decode t/s | Ticket, values and fix | Only two lines |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| API 131,072 +0 | 131072 | 0 | 131072 | — | 152 | 465.477 | — | — | 476.313 | 13.95 | pass | — |
| API 131,072 +100 | 131172 | 131040 | 132 | 32 | 140 | 1.798 | — | — | 10.623 | 15.77 | pass | no |
| API 131,072 +250 | 131422 | 131136 | 286 | 36 | 141 | 2.161 | — | — | 10.783 | 16.25 | pass | no |
| API 131,072 +500 | 131922 | 131392 | 530 | 30 | 145 | 2.752 | — | — | 11.815 | 15.90 | pass | no |
| API 200,000 +0 | 200000 | 0 | 200000 | — | 154 | 738.854 | — | — | 749.554 | 14.32 | pass | — |
| API 200,000 +100 | 200100 | 199968 | 132 | 32 | 134 | 1.869 | — | — | 10.850 | 14.83 | pass | no |
| API 200,000 +250 | 200350 | 200064 | 286 | 36 | 150 | 2.285 | — | — | 12.211 | 15.03 | pass | no |
| API 200,000 +500 | 200850 | 200320 | 530 | 30 | 153 | 2.898 | — | — | 13.266 | 14.68 | pass | no |
| CLI 131,072 +0 | 131072 | 0 | 131072 | — | 151 | 472.871 | 475.140 | 485.903 | 485.956 | 13.96 | pass | — |
| CLI 131,072 +100 | 131172 | 131040 | 132 | 32 | 161 | 1.774 | 4.322 | 15.746 | 15.771 | 14.03 | pass | no |
| CLI 131,072 +250 | 131422 | 131136 | 286 | 36 | 118 | 2.236 | 4.296 | 12.860 | 12.883 | 13.69 | pass | no |
| CLI 131,072 +500 | 131922 | 131392 | 530 | 30 | 108 | 2.829 | 5.182 | 12.089 | 12.112 | 15.53 | pass | no |
| CLI 200,000 +0 | 200000 | 0 | 200000 | — | 151 | 755.788 | 758.154 | 769.178 | 769.233 | 13.66 | pass | — |
| CLI 200,000 +100 | 200100 | 199968 | 132 | 32 | 21 | 2.046 | 4.699 | 6.469 | 6.506 | 11.43 | pass | yes |
| CLI 200,000 +250 | 200350 | 200064 | 286 | 36 | 163 | 2.408 | 4.746 | 15.589 | 15.621 | 14.96 | pass | no |
| CLI 200,000 +500 | 200850 | 200320 | 530 | 30 | 134 | 3.084 | 5.382 | 14.046 | 14.070 | 15.38 | pass | no |

## CLI delay

| Trial | Launch to forward s | Server TTFT to SSE text s | SSE text to CLI text s | SSE done to exit s | Same text |
|---|---|---|---|---|---|
| CLI 131,072 +0 | 2.125 | 0.144 | 10.763 | 0.084 | True |
| CLI 131,072 +100 | 2.423 | 0.125 | 11.424 | 0.040 | True |
| CLI 131,072 +250 | 1.939 | 0.122 | 8.564 | 0.039 | True |
| CLI 131,072 +500 | 2.228 | 0.125 | 6.907 | 0.038 | True |
| CLI 200,000 +0 | 2.167 | 0.198 | 11.024 | 0.090 | True |
| CLI 200,000 +100 | 2.454 | 0.199 | 1.770 | 0.057 | True |
| CLI 200,000 +250 | 2.140 | 0.197 | 10.844 | 0.049 | True |
| CLI 200,000 +500 | 2.103 | 0.195 | 8.664 | 0.040 | True |

## SSD, experts and host swap

| Trial | State | Match end | Disk reuse tokens | KV read GB | Weight read GB | Expert hit % | Fresh t/s | Used before MiB | Used after MiB |
|---|---|---|---|---|---|---|---|---|---|
| API 131,072 +0 | — | nothing_matched | 0 | 0.266 | 652.841 | 16.3 | 281.59 | 2677.81 | 2581.81 |
| API 131,072 +100 | disk | prefix_end | 98272 | 3.030 | 37.482 | 23.8 | 75.01 | 2581.81 | 2581.81 |
| API 131,072 +250 | memory | prefix_end | 128992 | 2.805 | 38.309 | 26.7 | 132.73 | 2581.81 | 2573.81 |
| API 131,072 +500 | memory | prefix_end | 128992 | 2.753 | 42.300 | 25.3 | 192.97 | 2573.81 | 2573.81 |
| API 200,000 +0 | — | nothing_matched | 0 | 68.102 | 966.831 | 27.0 | 270.69 | 2573.81 | 2485.81 |
| API 200,000 +100 | memory | prefix_end | 151040 | 3.605 | 37.804 | 25.7 | 70.92 | 2485.81 | 2461.81 |
| API 200,000 +250 | memory | prefix_end | 151104 | 3.601 | 42.334 | 26.2 | 125.56 | 2461.81 | 2461.81 |
| API 200,000 +500 | memory | prefix_end | 151360 | 3.538 | 47.027 | 21.0 | 183.35 | 2461.81 | 2461.81 |
| CLI 131,072 +0 | — | nothing_matched | 0 | 57.583 | 648.066 | 18.6 | 277.19 | 2494.75 | 1841.06 |
| CLI 131,072 +100 | memory | prefix_end | 120832 | 3.026 | 45.322 | 29.5 | 74.96 | 1841.06 | 1841.06 |
| CLI 131,072 +250 | memory | prefix_end | 120832 | 2.901 | 37.539 | 25.5 | 128.62 | 1841.06 | 1841.06 |
| CLI 131,072 +500 | memory | prefix_end | 120832 | 2.775 | 32.961 | 27.5 | 188.27 | 1841.06 | 1841.06 |
| CLI 200,000 +0 | — | nothing_matched | 0 | 128.451 | 967.861 | 25.1 | 264.62 | 1841.06 | 1825.06 |
| CLI 200,000 +100 | memory | prefix_end | 190464 | 4.133 | 10.665 | 22.5 | 65.38 | 1825.06 | 1825.06 |
| CLI 200,000 +250 | memory | prefix_end | 190464 | 4.446 | 43.256 | 25.3 | 119.42 | 1825.06 | 1825.06 |
| CLI 200,000 +500 | memory | prefix_end | 190464 | 4.307 | 38.771 | 26.4 | 172.46 | 1825.06 | 1825.06 |

## Server process family and host

| Capture | Run | Footprint GB | RSS GB | Metal GB | Min headroom MiB | System swap-outs MiB |
|---|---|---|---|---|---|---|
| direct.json | complete | 7.980 | 3.314 | 7.150 | 1551 | 1.00 |
| opencode.json | complete | 7.389 | 2.490 | 6.520 | 1426 | 32.94 |

Host swap use is sampled at each request boundary. The last table includes startup and counts cumulative host swap-outs. The process peaks exclude the CLI. RSS, Metal and physical footprint overlap. KV and weight reads are backend counters.
