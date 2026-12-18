# M1 Pro inference results

This is the original baseline. See the [first optimization pass](optimized/REPORT.md), [dense fusion and scheduling](fused/REPORT.md) and [quantized projection benchmarks](projections/REPORT.md).

Measured locally on 16 December 2026 with the full, SHA-256 verified [Unsloth UD-IQ2_XXS pair](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS). The test host was an Apple M1 Pro with 10 CPU cores, 16 GPU cores, 16 GiB unified memory, an internal Apple AP1024R SSD and macOS 27.2.1. The text engine used the [pinned Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/b13098/src/models/qwen4exp.cpp) with the integration in [tools/prepare.py](../tools/prepare.py). The first shard is 11,876,524,128 bytes and the second is 11,520,258,240 bytes.

**Generation reached 6.88 tokens/s in a 128-token coding response.** The process stayed under the configured memory target in the measured workloads. The 20 generated tokens/s goal remains open.

## End-to-end measurements

Each row links to the raw JSON with the exact settings, prompts, outputs, times, and cumulative counters. Peak memory covers the whole process through the last recorded graph, including the answer and API checks where present. Throughput, hits and I/O cover only the timed coding prompts and their continuations. GB uses decimal units. The configured budget uses binary MiB. RSS and physical footprint overlap and must not be added together.

| Run | Limit MiB | Prompt tok/s | Decode tok/s | Ready hits | Joined in flight | Requested GB/s during I/O | Process disk GB/s elapsed | Peak footprint GB | Peak RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU reference, prefetch 8](cpu-6144.json) | 6144 | 6.07 | 4.63 | 89.27% | 0.07% | 2.10 | 0.55 | 5.66 | 5.68 |
| [Metal, prefetch off](demand-6144.json) | 6144 | 11.97 | 6.68 | 67.92% | 0.00% | 2.40 | 0.91 | 4.48 | 4.32 |
| [Metal, prefetch 8, extended suite](extended.json) | 6144 | 18.87 | 7.27 | 78.03% | 12.46% | 2.43 | 1.12 | 5.97 | 5.80 |
| [Metal, launcher defaults](default.json) | 6656 | 18.71 | 6.49 | 71.95% | 13.67% | 2.56 | 1.39 | 5.53 | 5.14 |
| [Metal, 128-token output](longer.json) | 6656 | 18.83 | 6.88 | 76.61% | 6.02% | 2.28 | 0.80 | 5.61 | 5.23 |

The first four runs each used two requests with a 54-token templated coding prompt and 32 output tokens. The longer run used that prompt once with 128 output tokens. All used temperature zero, a 4,096-token context setting, a microbatch of 32, six storage workers and a maximum 4,096 MiB of expert buffers. The prompt cache was off and the expert cache could persist between requests. Each server started separately. It evaluated two startup tokens before becoming ready. Those counters are recorded separately. Generation throughput divides the number of subsequent decode steps by their total duration. The prompt pass produces the first output token. The timed requests therefore measured 62 or 127 decode steps. The output limits truncate the programming task. Its continuations measure speed only. All eight short continuations were identical, and each matched the prefix of the longer output.

The 6 GiB Metal run with prefetch used 10,839 of 11,493 speculative or known-ahead reads during the two timed requests. Its decode-only ready-hit rate was 79.06%. Each cache hit counts a request where the buffer was ready at lookup. Joining an unfinished read is recorded separately. Slower compute gives outstanding reads more time to finish. Ready-hit rates alone cannot establish which backend is faster. The cache changed size in response to host pressure. The runs are a small sample on an active Mac. Prefetch consistently helped prompt processing in these tests. Generation results varied with the active cache size and host load.

Worker bandwidth divides requested packed bytes by the union of time intervals with at least one active reader. The elapsed figure uses the change in macOS `ri_diskio_bytesread` divided by end-to-end request wall time. The latter includes transfer rounding and other reads charged to the server. These are different measurements. In the 6 GiB extended run the timed requests issued 15.14 GB of expert reads, and macOS charged 16.00 GB of disk reads. Each evaluated token also requested 16 IQ4_NL Engram rows of 72 bytes and a 1,152-byte token row.

In all five runs the task's `ledger_swapins` and change in system swapout pages were zero at the final snapshot. macOS did compress memory. The extended run peaked at 395 MB of compressed task memory and 3.85 GB of expert buffers. The Mac had existing swap usage. These counters provide evidence for the captured runs only. The engine cannot prohibit system paging, and the recorded peaks exclude the operating system, other applications and the client. The planner and its safeguards are described in the [design notes](../docs/design.md).

## Why the 20 tokens/s target was missed

A 20 tokens/s decode step has 50 ms available. In the [longer run](longer.json), 127 decode steps took 18.45144 s, or **145.29 ms per step**. The following figures use the decode-phase counters.

| Work | Mean ms per decode step |
| --- | ---: |
| Waiting for routed experts and embedding reads, including slot acquisition and lookup expansion | 33.79 |
| Routed MoE execution, including Metal dispatch and completion | 37.54 |
| Remaining graph, scheduling, speculation, synchronization and sampling, by subtraction | 73.96 |

The decoder issued 89.06 MB of expert reads per step on average. Eliminating just the measured wait would still leave about 111.5 ms. The remainder is an aggregate, so there is no basis to attribute all of it to any one kernel. Reducing graph hand-offs and profiling dense attention and other graph work are important alongside better storage overlap. These numbers establish the limitation of this implementation and workload. The hardware ceiling is unknown.

An [isolated replay](replay-final.jsonl) on real packed weights used fixed random routes and activations across 40 layers. A cold route read 290,979,840 bytes for 320 experts and took 146.89 ms. Reusing all 320 slots took 34.87 ms. Neither pass tokenizes, runs attention or generates text. Three alternating Metal trials ([one](ab.jsonl), [two](ab-2.jsonl), [three](ab-3.jsonl)) took 24 warmed samples per path per layer. The direct sign and scale implementation consistently improved the sampled layer with IQ2_XXS gates. The other gate formats retained the generic block-decoding path.

## Accuracy and API checks

- [Extended suite](extended.json) scored **19/24 (79.2%)**. This includes the [six original cases](../tests/cases.json), which scored 5/6, and [18 additional questions](../tests/extended.json). Outputs were capped at 16 tokens. Scoring trims surrounding whitespace and ignores case, preserving punctuation and extra text. The model reversed a string incorrectly, miscounted a Python set, returned the wrong slice, and missed a sum of squares. Its list-aliasing answer started with the correct number but added an explanation. This small local suite cannot establish general coding ability.
- The extended run recorded 1,559 evaluated positions including startup, 24,944 Engram rows and 488,000 routed expert requests. The first 39 FFNs each evaluated all 1,559 positions. The final FFN evaluated 199 requested logit positions. This gives exactly eight expert requests for each of 61,000 evaluated FFN rows. The graph's original top-eight selection remains intact.
- [Full logit comparison](logits.json) covered 12 teacher-forced positions from three prompts and all 248,320 logits per position. Top-1 agreed 12/12, maximum logit RMSE was 0.00005115, and maximum KL divergence was 6.405e-10. Both runs shared the dense Metal graph, Engram path and tokenizer. The comparison isolates FP32 reference expert evaluation versus the fused Metal path on the same quantized bytes. It does not establish equivalent quality to BF16, another quantization, or an independent stock runtime.
- All three CTest checks passed. [Metal operators](metal-final.json) agreed with the [CPU reference](reference.json) at a maximum relative L2 error of 3.26e-7 or lower on the synthetic cases. The real-weight replay had maximum relative L2 error 3.33e-7 or lower. [Gated DeltaNet](delta.jsonl) compared output and final recurrent state for 1, 17 and 64 tokens over 32 value heads. Maximum absolute error was 2.99e-8 or lower.
- The API returned the expected model ID, streamed `OK` through a complete SSE response, and returned a required `lookup` call with `{"filename":"main.cpp"}`. [OpenCode 1.18.33](opencode.json) returned `42` through an isolated, tool-denied local provider. The OpenCode test covered connectivity and text generation only.

The [README](../README.md) has the reproduction commands. The matched controls used `--speed-only --memory-mib 6144` with either `--backend cpu` or `--prefetch 0`. Older captures in this directory include the initial cache-pressure experiment in `qwen4.json`, exploratory prefetch settings and development kernel trials. The five linked rows above identify the final API comparisons.
