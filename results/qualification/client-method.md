# OpenCode release checks

These checks use the installed OpenCode 1.x event client in an isolated temporary home. OpenCode runs on authenticated loopback with only the local provider enabled. Model downloads, automatic compaction, snapshots, formatters and language servers are disabled. The output boundary is flushed terminal text from the event client. This does not measure TUI rendering or the separate stock `opencode run` command.

## Client and fixture checks

```sh
Q4_TEST_OPENCODE_MOCK=1 python3 -B -Werror::ResourceWarning tests/test_release_stream.py -v
Q4_TEST_OPENCODE_MOCK=1 python3 -B -Werror::ResourceWarning tests/test_opencode_stream.py -v
```

The [new tests](../../tests/test_release_stream.py) use a scripted loopback provider with the real client and real temporary read/edit operations. The provider withholds the end of each prefix answer until it sees the first stdout flush or reaches a timeout. The large synthetic inputs use a whitespace counter to exercise request size, preservation of earlier text, reasoning separation and counter validation. The two aliases exercise client configuration only. Token counts, model behavior, actual cache hits and model latency require the guarded runs below.

## Guarded model runs

Use a new results directory and fresh private cache paths. Launch one command at a time on an idle Mac with the lid open. Stop if admission fails or pressure rises. The prefix harness keeps the existing context, swap and host headroom checks. The client phases exercise opt-in persistence only with disposable test data. See the [existing setup and trial checks](../stability/REPRODUCE.md).

```sh
D="$PWD/results/retest-client"
mkdir "$D"
python3 -B tools/reliability.py --model qwen4 --phase native-session --out "$D/native-session"
python3 -B tools/reliability.py --model qwen4 --phase client --cache .deps/research/retest-client-qwen --out "$D/qwen-client"
python3 -B tools/reliability.py --model inkling --phase client --cache .deps/research/retest-client-ink --out "$D/ink-client"
python3 -B tools/dual_bench.py --model qwen4 --ctx 204800 --metal-mib 7680 --start-mib 8960 --min-host-mib 768 --max-swapout-mib 384 --lengths 131072 200000 --prefix-stream --out "$D/qwen-events.json"
TRIAL=98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62
python3 -B tools/prepare_inkling_trial.py --check-only --expected-sha256 "$TRIAL"
python3 -B tools/dual_bench.py --model inkling --inkling-trial-sha256 "$TRIAL" --ctx 135168 --metal-mib 8704 --memory-profile performance --kv-format int8 --start-mib 9400 --min-host-mib 768 --max-swapout-mib 384 --lengths 131072 --prefix-stream --out "$D/ink-events.json"
```

The 131,072 input trial requires the separately pinned Inkling prefill build and INT8 KV. The standard INT8 total limit of 66,560 positions leaves at most 174 answer tokens after a 65,536 input and 850 additional positions. Keep the Inkling 200,000 input stretch test separate until the direct guarded run is reliable.

## Three-turn coding workflow

The [coding session](../../tools/release_stream.py) uses one OpenCode session for diagnosis, repair and a follow-up requiring the original ticket and an unseen invoice calculation. Inspect `coding-session.json` and the parent `session.json`.

* The first turn must read both files, preserve both files and report the original and expected totals in the requested order and format.
* The second must edit the implementation, preserve the test and pass the original test. The independent verifier allows only the exact two-operand multiplication fix and the unchanged test before starting isolated Python with a timeout. OpenCode cannot run shell commands.
* The last turn must recall the ticket, compute the corrected total and leave the workspace unchanged without tools. Automated checks cover these facts and the requested numeric formatting. Review the explanation and summary manually.

`startup_s` includes client setup and session creation. Each turn measures `first_stdout_s` and `wall_s` from submission, including the event subscription. A tool's `seconds` measures elapsed time to its result. Its `duration_ms` comes from OpenCode's start and end timestamps. Parallel calls may overlap. `verification_s` covers independent file and test checks. `total_s` covers setup through the last verified turn, excluding shutdown. Missing tool timings or an incorrect result fail qualification. Partial sessions retain completed turns.

## Exact cumulative prefixes

For each base length the harness starts one OpenCode process, opens an untimed throwaway session and captures the actual request template. The local observer rejects that calibration request before it reaches the engine. The engine counts the full template, system messages and user text using its own tokenizer. Each trial gets a new OpenCode session in the same process to prevent previous assistant answers from entering the measured prefix. The same worker and cache salt serve one cold request and cumulative additions of 100, 250 and 500 tokens. The validator requires identical earlier user bytes, exactly one model completion per trial and matching status, SSE and client usage. It rejects a cold hit, a follow-up miss, changed workers, unexplained deduplication, incomplete SSE, missing output or text drift. Template changes and page alignment may require replaying extra tokens. The observer sets temperature zero, seed 42, usage reporting and the existing Inkling answer budget. It preserves the client messages and output limit.

* Top-level `startup_s` is worker startup. `stream_sessions` records OpenCode startup, version, calibration, template and salt. Input fitting and calibration are outside request latency. The same worker can serve multiple base lengths with distinct salts. Cold refers to prefix reuse only.
* In `runs`, times share an origin just before session creation. `session_s` measures creation, `request_s` marks provider entry and `forward_s` starts forwarding to the engine. Worker `ttft_s` is a separate server duration. `stream_visible_s` marks the first nonblank content at the observer and `stdout_s` marks its first visible client flush. `delivery_s` is their difference. Check `visible_before_done` against the flushed terminal SSE event and `wall_s` through OpenCode idle and persisted-message reconciliation. Exclude reasoning and tool payloads from visible text.
* Compare `prompt_tokens`, `cached`, `fresh` and `fresh - append` for replay on follow-ups. `prefill_tps` uses fresh tokens. `generation_tps` excludes the first emission and uses the measured worker decode interval. Process family peaks cover the model server separately from OpenCode. System counters include both.
* Inspect `correctness` for ticket, current values and the corrected Python expression. `two_lines` tracks the extra follow-up instruction. A length cutoff or formatting failure makes that row's `passed` false even when the transcript is captured successfully. A completed capture alone cannot certify accuracy or incremental delivery. Review each row and the guard and shutdown evidence.

The [previous CLI measurements](../prefix/MEASUREMENTS.md) included launching a new CLI per request. Report startup and follow-up latencies separately for the event client.
