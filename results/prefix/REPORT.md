# Qwen4 prefix caching on M1 Pro

A warm worker saves most of the prompt delay, even with most of its KV on SSD. **Keep the same model loaded and append changes after the stable text.** A restart, different template or model switch can turn the next request into a full prefill. This matters much more than a small difference in generation speed on these long requests.

See [measured counts and timing breakdowns](MEASUREMENTS.md), the [direct capture](direct.json), the [worker log](direct.log), [original long-context tests](../dual/REPORT.md) and the [OpenCode setup](../../docs/switching.md). The offline qwen4m1 worker uses the original Qwen4 shards. The native llama.cpp verifier has a separate 32K limit.

## Direct API

All times are seconds. Each follow-up **extends the previous user input** by 100, then 250, then 500 tokens. Thus the fourth request carries 850 additional tokens. Times exclude model startup and the separate token counter calls. The fresh rows begin with zero reused tokens.

| Total input | Reused | Processed | Server first token | Full reply | Generated t/s |
|---:|---:|---:|---:|---:|---:|
| 131,072 | 0 | 131,072 | 465.48 | 476.31 | 13.95 |
| 131,172 | 131,040 | 132 | 1.80 | 10.62 | 15.77 |
| 131,422 | 131,136 | 286 | 2.16 | 10.78 | 16.25 |
| 131,922 | 131,392 | 530 | 2.75 | 11.81 | 15.90 |
| 200,000 | 0 | 200,000 | 738.85 | 749.55 | 14.32 |
| 200,100 | 199,968 | 132 | 1.87 | 10.85 | 14.83 |
| 200,350 | 200,064 | 286 | 2.29 | 12.21 | 15.03 |
| 200,850 | 200,320 | 530 | 2.90 | 13.27 | 14.68 |

The new cold 200K TTFT was 7.30 s longer than the [earlier 731.55 s result](../dual/qwen4-context.json). At 131,072, the earlier TTFT was 473.85 s. Reusing context reduced the new 200K first-token delay by over 99% on each of these three calls. It still took 10.85–13.27 s to finish them.

The engine restored a recurrent state and its corresponding KV. It resumes on 32-token boundaries before the generation suffix. At both lengths it replayed 32, 36 and 30 extra input tokens. The first 131K follow-up restored recurrent state from disk, the other five from memory. All six also used disk KV. Each 200K follow-up recorded 3.54–3.61 GB of spilled KV reads. The [pinned upstream cache design](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/docs/internals.md#L2978) describes the checkpoint boundaries.

The direct session peaked at 7.980 GB sampled physical footprint, 3.314 GB RSS and 7.150 GB Metal, which overlap. The sum of individual process lifetime peaks was 8.458 GB. Those peaks can occur at different times. Minimum host headroom was 1,551 MiB. Host swap-outs totaled 1.00 MiB, and system swap in use fell by 216 MiB between the first and last request samples. A stable prompt saves prefill work but leaves ongoing expert and KV I/O.

## OpenCode CLI 1.18.33

[The real client](opencode.json) submitted every requested token. The [worker log](opencode.log) confirms exactly the same counts of cached and processed tokens as the direct API. Each response on stdout matched the stream after stripping surrounding whitespace. All eight passed the ticket, values and fix checks. Only the 200K +100 follow-up respected the two-line limit, finishing in 21 output tokens. The remaining follow-ups produced 108–163 tokens.

| Input | Cached | Processed | Server first token s | First streamed text s | First CLI text s | CLI exit s | Generated t/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 131,072 | 0 | 131,072 | 472.87 | 475.14 | 485.90 | 485.96 | 13.96 |
| 131,172 | 131,040 | 132 | 1.77 | 4.32 | 15.75 | 15.77 | 14.03 |
| 131,422 | 131,136 | 286 | 2.24 | 4.30 | 12.86 | 12.88 | 13.69 |
| 131,922 | 131,392 | 530 | 2.83 | 5.18 | 12.09 | 12.11 | 15.53 |
| 200,000 | 0 | 200,000 | 755.79 | 758.15 | 769.18 | 769.23 | 13.66 |
| 200,100 | 199,968 | 132 | 2.05 | 4.70 | 6.47 | 6.51 | 11.43 |
| 200,350 | 200,064 | 286 | 2.41 | 4.75 | 15.59 | 15.62 | 14.96 |
| 200,850 | 200,320 | 530 | 3.08 | 5.38 | 14.05 | 14.07 | 15.38 |

Launching the client and reaching the local worker took 1.94–2.45 s. First answer text reached the observer 0.12–0.20 s beyond server TTFT after forwarding. The CLI printed the text **after stream completion** on every request, another 1.77–11.42 s after first text reached the observer. Much of that wait is ongoing generation. The server sampled 7.389 GB peak footprint, 2.490 GB RSS and 6.520 GB Metal with 1,426 MiB minimum host headroom. System swap in use fell from 2,461.81 to 1,825.06 MiB over the session, with 32.94 MiB cumulative swap-outs. The client itself is outside the server process counters.

## Correctness and timing method

The base prompt embeds a Python error, failing assertion and release ticket in the middle of a synthetic build log. The updated quantity changes on every request. The expected first lines are `641783, 20, 91`, `641783, 21, 104`, `641783, 22, 117` and `641783, 24, 143`. The second line must return the product of price and quantity. The checker parses the expression without executing model code. All eight API responses passed both checks. All six follow-ups included more than the requested two lines. The original request also asks for explanations and tests, but the appended instruction asks for only the two lines. Extra text counts toward completion time. This is a retrieval and code-fix test, not an assessment of every generated test or explanation.

The two clients exercise the same task. Each series uses cumulative updates to an unchanged user transcript, without injecting the previous generated answer. Each request has a 192-token output allowance. The [driver](../../tools/prefix_bench.py) verifies the exact chat-template input count, preserves the suffix and hashes the entire text. The [audit](../../tools/prefix_report.py) reconstructs each request, checks worker identity and validates API usage against the actual prefill and reuse counters. The two base lengths use distinct cache salts, with one fixed salt for each chain. Fresh means no prompt reuse. Model files can still be in the macOS file cache.

The [OpenCode observer](../../tools/prefix_opencode.py) starts a separate `opencode run --pure` for each prompt in an isolated temporary home, with plugins, tools, updates, compaction and pruning disabled. A local calibration request obtains the CLI template and receives a deliberate HTTP 400 without contacting the model. The template consumes part of the fixed input budget. The benchmark fits the log to that remaining space. The relay checks the decoded messages for exact equality and rejects changed tools. It sets temperature zero, seed 42, a fixed salt, the output limit and usage reporting. It passes the server's original event stream through to the client. The timer starts before launching the CLI with the prompt on stdin. First visible text is the first non-whitespace stdout content, excluding banners on stderr, reasoning, keepalives and empty events. CLI completion includes process exit. These times apply to a fresh command on a warm inference service. Interactive TUI timing and model reloads are outside this test.

## Reproduce locally

Run one job at a time, in a new result directory. A pressure stop leaves the raw partial capture. The command permits a maximum of 384 MiB of cumulative host swap-outs in addition to the existing sustained-pressure and process guards.

```sh
mkdir -p results/retest-prefix
python3 -B tools/dual_bench.py --model qwen4 --ctx 204800 --metal-mib 7680 --start-mib 8400 --min-host-mib 768 --max-swapout-mib 384 --prefix --lengths 131072 200000 --out results/retest-prefix/direct.json
python3 -B tools/dual_bench.py --model qwen4 --ctx 204800 --metal-mib 7680 --start-mib 8900 --min-host-mib 768 --max-swapout-mib 384 --prefix-opencode --lengths 131072 200000 --out results/retest-prefix/opencode.json
python3 -B tools/prefix_report.py results/retest-prefix/direct.json results/retest-prefix/opencode.json --out results/retest-prefix/MEASUREMENTS.md
```
