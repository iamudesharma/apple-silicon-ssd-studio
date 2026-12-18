# Superseded compact staging experiments

**These captures use the historical 128-place staging preset.** The production launcher now selects 256 places. See the [current comparison](REPORT.md#comparison-with-qwen4m1) for the reason and the reruns. The older 7,168 MiB numbers describe the previous release settings. Their original raw captures and logs remain available.

The [4K intermediate run](peer-mid.json) at 6,144 MiB generated 33.28 tokens/s at 6.73 GB sampled footprint. The [corresponding 16K log](peer-daily.log) recorded an expert staging failure on request 20 and an automatic retry. That run is disqualified. The old JSON was written before the comparison script checked for engine restarts. The current report script rejects that log.

The tables and rate files use one anchor plus accepted proposals per draft cycle, as described in the [current report](REPORT.md#cache-and-repeatability). The invalid peer-daily capture and its old rate file remain for diagnosis only.

## Larger expert cache

The [first 7,168 MiB run](peer-large.json) and [independent repeat](peer-repeat.json) use the same seven prompts, BF16 activations and KV, FP32 recurrent state, adaptive verification and 4K context as the [5,400 MiB comparison](#comparison-with-qwen4m1). Both started new servers with the same draft and target. The larger Metal limit allowed 2,904 active expert slots, up from 1,218. This changes how many packed weights can be reused. All 10,240 target experts stay available. Peak memory stayed below the Balanced ceiling. macOS headroom varied between runs, so the measured gain includes changes in host conditions.

| Test | Timed decode steps | Decode tokens/s | Output tokens/s including prompts | Footprint GB | Summed lifetime peaks GB | RSS GB | Metal GB | Exact | System swap-out pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| [Large cache](peer-large-rates.json) | 2,041 | 38.53 | 35.42 | 7.44 | 7.51 | 1.68 | 6.31 | 4/6, 18/24 | 0 |
| [Large cache repeat](peer-repeat-rates.json) | 2,020 | 36.53 | 33.42 | 7.38 | 7.46 | 1.63 | 6.31 | 5/6, 19/24 | 4 |

| Case | Decode tokens/s first / repeat | First prompt tokens/s | First TTFT ms | First accepted | First tokens/draft cycle | First GPU ms/step | First decode expert hits | First process GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python 128 | 31.62 / 40.49 | 74.22 | 730 | 61.2% | 4.74 | 31.48 | 73.1% | 3.11 |
| Python 128 repeated | 42.93 / 31.87 | 72.54 | 745 | 61.7% | 5.12 | 23.17 | 74.1% | 3.88 |
| Python up to 512 | 38.85 / 38.38 | 75.01 | 720 | 69.4% | 4.64 | 25.60 | 75.4% | 3.38 |
| Debugging 512 | 36.45 / 33.75 | 64.46 | 729 | 58.7% | 3.59 | 27.26 | 79.7% | 3.31 |
| Conversation 256 | 32.16 / 31.84 | 63.54 | 630 | 30.2% | 2.72 | 30.87 | 86.3% | 2.97 |
| Reasoning 256 | 45.94 / 38.20 | 86.35 | 637 | 58.7% | 4.83 | 21.64 | 80.2% | 3.70 |
| Mathematics 256 | 47.77 / 45.66 | 83.74 | 633 | 66.9% | 5.20 | 20.81 | 78.1% | 3.67 |

The repeat Python answer stopped at 491 output tokens. All other replies exhausted their caps. Both Python answers contained the expected loop and four correct literal examples. Both short-answer suites passed SSE and the tool check. One correct JavaScript count included extra prose on the first pass and failed exact matching. The template, floating-point behavior and adaptive verification differ from serial. These runs do not establish unaltered quantized accuracy on arbitrary inputs. The larger setting stays opt-in.

Both runs reported memory pressure at warning after each timed request, even though minimum estimated reclaimable headroom was 1,871 and 1,843 MiB and sampled thermal state was nominal. Process CPU was 100–113% on the first pass. System wired peaks were 10.17 and 10.21 GB. The displayed rates are pooled across approximately a minute of generation per pass. They are not continuous long-context agent rates. The current launcher no longer selects this preset. The smaller adaptive results below use 5,400 MiB.

## Comparison with qwen4m1

The [adaptive run](peer-suite.json) and [fixed-width run](peer-fixed.json) used the guarded launcher, original target weights and Engram, one sequence, no disk cache and the same alias as OpenCode. The launcher verifies the release and draft before each start. The upstream engine performs its own startup warmup. Each timed request used a different cache salt. The first two requests repeated the coding prompt with zero cached or deduplicated input tokens. Server-reported decode time excludes the first token. Wall rates include request and prompt time but exclude model launch and the separate accuracy tests.

| Runtime | Decode tokens/s pooled | Output tokens/s including prompt | Sampled footprint GB | Sum of peak footprints GB | RSS GB | Metal GB | Exact answers | SSE / tool |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Adaptive verification](peer-suite-rates.json) | 23.21 | 21.75 | 5.71 | 5.89 | 1.74 | 4.78 | 5/6, 19/24 | Pass / pass |
| [All verification rows](peer-fixed-rates.json) | 20.46 | 19.31 | 5.76 | 6.05 | 1.68 | 4.79 | 4/6, 18/24 | Pass / pass |

| Request | Input / output | Adaptive prompt tokens/s | TTFT ms | Adaptive decode tokens/s | Fixed decode tokens/s | Adaptive accepted | Tokens/draft cycle | Expert hits | Process read GB/s | GPU ms/step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First Python | 54 / 128 | 55.43 | 976 | 22.89 | 23.76 | 63.1% | 4.74 | 41.6% | 4.06 | 43.51 |
| Repeat Python | 54 / 128 | 59.79 | 903 | 24.72 | 24.30 | 77.5% | 4.57 | 43.7% | 4.03 | 40.31 |
| Sustained Python | 54 / 512 | 58.74 | 919 | 23.47 | 20.47 | 74.1% | 4.31 | 44.7% | 3.97 | 42.44 |
| Debugging guide | 47 / 512 | 54.80 | 858 | 21.20 | 18.81 | 64.5% | 3.26 | 48.8% | 3.91 | 46.96 |
| Conversation | 40 / 256 | 53.62 | 746 | 22.77 | 18.96 | 51.6% | 2.32 | 65.0% | 3.44 | 43.63 |
| Reasoning | 55 / 256 | 61.83 | 890 | 24.90 | 20.35 | 75.2% | 4.03 | 49.4% | 3.95 | 39.99 |
| Mathematics | 53 / 256 | 58.56 | 905 | 25.63 | 22.99 | 82.6% | 5.00 | 46.9% | 3.65 | 38.88 |

The seven adaptive responses delivered 2,048 tokens in 94.16 s. Decode alone accounted for 87.95 s. All seven hit the output cap. In particular the reasoning and math explanations stopped before their conclusions. The Python function in both 512-token responses matched the reference loop structure, and all four literal examples had correct expected values. The [static check](../../tools/workload_report.py) executes no generated code. The adaptive run preserved which short answers passed, with two changed strings on failed examples. Fixed width lost an exact match by explaining a correct number. Adaptive width can change results with the same seed. The fixed mode repeated the 128-token prefix in the 512-token output, still differing from serial.

The process samples cover four processes, including the Python launcher. Memory pressure was often at warning and the sampled thermal state was nominal. Adaptive recorded 46,318 new global swap-out pages during startup, all before the first timed request, with no further increase during generation. Fixed recorded zero throughout. Peak system wired memory in the adaptive run was 8.85 GB. Peak Metal memory overlaps with process footprint. The launcher samples pressure and can stop a server that exceeds its budget. It cannot prevent transient peaks. Per-process swap-ins, non-overlapped I/O wait and CPU utilization were unavailable for this external comparison. Expert hit rate uses the peer's per-request decode counters, one minus reads divided by routed experts. Its counter semantics differ from the native ready-hit ratio. Disk throughput includes process reads during both prompt and decode. GPU time uses the change in upstream decode GPU counters per emitted step. The host work overlaps and cannot be inferred by subtracting that duration.

## Longer contexts and client tests

The [qwen4m1 retrieval sweep](peer-contexts.json) used the same five input messages, a 32,768-token context, 6,040 MiB Metal limit and a unique cache salt per request. All five returned the right value with zero reused or deduplicated tokens. [Side-by-side measurements](context-comparison.json) use internal TTFT on qwen4m1 and first SSE content on the native server. The external process group peaked at 6.43 GB sampled footprint, 6.54 GB summed lifetime peaks, 2.05 GB RSS and 5.46 GB of Metal allocation. The system recorded 100 additional swap-out pages. Per-process swap-ins are unavailable in this backend.

| Actual input tokens | Prompt tokens/s | TTFT s | Wall s | Prefill GPU s | Process CPU | Process read GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 363.41 | 5.64 | 6.15 | 5.59 | 33% | 1.61 |
| 4,096 | 354.44 | 11.56 | 11.94 | 11.49 | 27% | 1.43 |
| 8,192 | 343.95 | 23.82 | 24.17 | 23.69 | 24% | 1.31 |
| 16,384 | 325.84 | 50.28 | 50.60 | 50.00 | 23% | 1.27 |
| 32,752 | 316.03 | 103.64 | 104.02 | 103.03 | 21% | 1.16 |

Process CPU sums the launcher and descendants across a request using Mach timebase conversion. The log generator repeats a small vocabulary, which favors expert and table reuse. Warm prefix caching and smaller tool outputs matter for interactive work at these context sizes.

- The [qwen4m1 OpenCode run](peer-opencode.json) with a 16K window successfully used the read tool on both fixture files, repeated those reads and returned all three correct items. The [server log](peer-opencode.log) shows three turns with 800, 1,152 and 1,504 input tokens and 0, 768 and 1,120 cached. The 193.69 s CLI time included a 163 s pause between read calls. This small fixture does not establish repository-scale performance.

- With the [offline client settings](peer-offline.json), the 16K fixture used two turns and took 16.73 seconds. A [second client test](peer-daily-code.json) with 6,144 MiB for Metal took 14.11 seconds. These runs did not experience the retry seen in the separate short-answer test.
