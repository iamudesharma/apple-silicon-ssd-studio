# Stability review · 17 December 2026

**Release decision — hold full dual-model qualification.** The rebuilt native Qwen server passed device parity, rollback, streaming and the isolated OpenCode edit. The dual-model launcher has passed host and socket regression tests. Insufficient host memory prevented a fresh full two-model run, persistent restart and live damaged-cache replay. Keep persistence opt-in. Use the verified Qwen path for tasks above 131K. Do not select Inkling for 200K.

This report separates new M1 Pro measurements, earlier captures from this Mac and tests using fixture workers. No replacement weights, new quantizations, dropped experts or modified chat templates were used. The native engine is the C++/Metal Qwen server. The dual endpoint uses the pinned qwen4m1/Splash workers with separate drafts. They have different verification paths.

## 1. Changes and fallback

- **Native SSD and Metal.** Corrected descriptor ownership, extent and shape checks, stale route pins, pending command completion, invalid tensor strides and stale outputs after cancellation. The new tests truncate a private tensor fixture, force a read failure, restore the byte and compare recovery with a clean engine. They also exercise queued prefill interruption and padded DeltaNet views. See [engine](../../src/engine.cpp), [Metal](../../src/metal.mm), [operator tests](../../tests/operators.cpp) and [continuation tests](../../tests/continuation.mm).
- **Worker lifetime.** Drain old process groups before replacement, including a longer deadline for persistent writes. Refuse a second load if cleanup fails. Detect a large change in the elapsed wall and monotonic clocks, abort the old request and recycle the worker. This is a wake heuristic. Blocked or failed submissions are never automatically replayed by the switch. The upstream frontend has its own restart policy. The harness checks its logs for hidden retries.
- **Streaming.** Flush chunks immediately, propagate disconnects to the pinned upstream socket, check final SSE event boundaries and Content-Length, and send 503 when interrupted before headers. Partial replies stay incomplete. One request runs at a time. Excess requests receive 429. Validate model, full expert staging and the Qwen lookup table on reuse.
- **Reasoning.** Fixed a native [HTTP 500](qwen-spec/fidelity.json) when the server defaulted to reasoning off and a request selected low. The [pinned-source patch](../../tools/prepare.py) resolves the explicit effort and accepts the peer spelling `thinking_token_budget`. The unchanged template returned `39` and a separate reasoning field in the [rerun](qwen-recheck/fidelity.json). No postprocessing removes explanations.
- **Startup and caches.** Changed the peer launcher to retain a private checked assembly of links and metadata, verify target hashes and file generations and avoid keeping large integrity scans in the file cache. The [first](manifest.log) and [second](manifest-recheck.log) preparations resolved to the same model identities. Added private prefix storage, project and conversation scoping, host pressure and compression checks, and conservative context admission. See [usage](../../docs/switching.md). Model and KV contents are never shared between families.
- **Fallback.** The [verified pre-change binaries](fallback.log), sources and staged peer live in `build/before-stability` on this Mac. Stop all inference first. From that directory run `python3 -B tools/run.py --dflash2 --memory-mib 6656` or its original `python3 -B tools/switch.py`. Its peer lock is linked to the current peer lock. The independent native launcher still requires exclusive use. The older fallback lacks the new guards, so use it only for an isolated comparison with sufficient free memory.

## 2. Remaining limitations

There is no new full-worker proof of cross-model state restoration, restart hits, corrupted-checkpoint recovery, physical sleep and wake or multi-hour stability on the busy host. No new 16K through 200K sweep or Inkling generation completed. The [prior dual report](../dual/REPORT.md) and [prior long-prefix runs](../prefix/REPORT.md) remain the measured reference. There is no claim of a new 20 t/s result, an across-the-board performance improvement or bitwise equivalence between Splash, native serial and DFlash2. System memory usage is sampled. A paging burst can occur between samples. Neither system swap nor system wired memory is process-private.

## 3. Performance and Inkling profile

New runs used the 54-token Python prompt, 128 output tokens, seed 42, temperature zero and zero prompt reuse. Generation counts the 127 steps after the first token. The paired runs used a 4,096 MiB cap and a 768 MiB expert cache because the host was busy. Their 24 additional answers, tool call and SSE check are included in the peak. These captures preceded the request-specific reasoning fix. It changes explicit reasoning requests, absent in this benchmark.

| Run | Prompt t/s | Decode t/s | Peak footprint / RSS / Metal GB | Ready expert hits in decode | Decode process reads GB/s | Exposed route wait s |
|---|---:|---:|---|---:|---:|---:|
| [Frozen build](control.json) | 30.40 | 11.44 | 3.491 / 3.364 / 3.237 | 31.26% | 2.93 | 5.00 |
| [Rebuilt](candidate.json) | 25.76 | 11.27 | 3.480 / 3.366 / 3.237 | 31.02% | 2.89 | 5.23 |
| [Rebuilt, prior 6,656 MiB ceiling](longer.json) | 30.36 | 15.25 | 5.232 / 5.005 / 5.020 | 58.02% | 2.34 | 3.33 |

The small-cache pair read identical expert byte counts, accepted 98 of 144 proposals, emitted 4.38 tokens per cycle and returned identical answers. Decode fell 1.5% and prefill fell 15.2% in this single pair. This is insufficient to separate run variation, host contention and a code-level regression. The matched-cap run also returned the reference answer. It had substantially fewer hot experts than the [earlier full run](../verify-opt/REPORT.md) at 21.36 t/s, 6.21 GB and 88.1% ready hits. The earlier seven-task native result was 19.43 t/s. The prior 16K dual worker generated roughly 30 t/s on short Python prompts. These are separate tests.

[Reanalysis of 11 measured requests](inkling-profile.md) shows Inkling needed 52.43 ms per generated step compared with 32.63 ms for Qwen on matched short runs. Inkling repeated its middle layers three times. It read 218 vs 123 MB of expert data per step despite 65.0% vs 61.9% expert hits. Its expert host work took 21.71 vs 11.27 ms. Its cold draft acceptance was 99/124 vs 96/129. Lower draft acceptance does not explain the short-case slowdown. GPU spans include host and storage waits. Separate pure kernel, draft and verification durations are unavailable from these counters.

The original [one-chunk build](trial-check.log) reduces shared prefill allocation from 1,056 to 597 MB with all 128 experts eligible. A further isolated shared-buffer [build](shared-build.log) compiled, but host admission failed [twice](inkling-test.log) during [verification](inkling-scan.log). Its source patch and executable were discarded. No unverified aliasing path ships. The runtime remains based on [pinned qwen4m1](https://github.com/semsturgut/qwen4m1/tree/c21e1663c9a51c0ae3fc770c61645f47c4341eeb). The [Splash family documentation](https://github.com/incoai/splash/blob/main/docs/models.md), [erisinky](https://github.com/Eriskii/erisinky) and [inksplash-m1](https://github.com/wtfsayo/inksplash-m1) were reviewed. Different hardware, formats or working sets prevent direct substitution of their speed claims.

## 4. Accuracy and fidelity

- [Tokenizer checks](templates.json) matched all 248,320 Qwen and 200,058 Inkling token IDs, both derived template files, and eight fixtures against a byte-BPE replay using GGUF merge ranks and the pinned split profiles. They cover system instructions, Unicode, CRLF code, JSON, reasoning, tools and literal stop strings. Qwen stop IDs were 248044 and 248046. Inkling used 200006. These checks cover preparation, not live Inkling stopping.
- [Full vocabulary comparison](logits.json) agreed with reference top-1 on 12/12 positions, with zero changed logits between Metal paths. The [target rollback](rollback.json) tested 0, 2 and 5 accepted drafts. Top-1 matched serial on 19/19 rows and a clean prefix on 20/20. Changing rejected tails at fixed width changed zero logits or features. Different batch widths had small floating-point differences. [Target and drafter](draft-rollback.json) passed all 12 follow-up comparisons with shared Metal scratch.
- Both paired builds scored **19/24**. All answers including failures matched [saved serial answers](../verified/extended.json). Four returned wrong values. One returned the right number followed by an explanation. The 128-token Python text matched the [saved serial text](../verified/longer.json).
- The [first](qwen-serial/session.json) and [second](qwen-reference/session.json) serial attempts for the new 21-request protocol and coding battery timed out waiting for 4,608 MiB of headroom. Thus the new 21-request battery has no fresh serial comparison. The rollback and full-vocabulary tests above ran live. A successful bounded reasoning example does not establish an exact token cap on every completion. The invalid-effort and invalid-budget HTTP checks added to the replay harness remain unverified on device.
- [Native Qwen protocol](qwen-recheck/fidelity.json) passed 9/11. Strict JSON, stop and control, bounded reasoning, streamed tool arguments and branch answers passed. An adversarial system-priority case produced a refusal cut off at 24 tokens. An answer-only case added working to the correct number. The run disabled prompt reuse, so branch answers demonstrate conversation handling only.
- [Native coding regrade](qwen-grade.json) was 2/4 original and 3/4 clarified. The empty-page instruction fixed pagination. The LRU trace remained wrong. The checker now handles bounded one-based loops and immediate integer conversion of division, which the original capture marked unsupported. It never executes arbitrary generated code. [Regrading saved dual runs](rescored-v4.json) preserved Qwen BF16 2/4, Inkling BF16 2/4 and Inkling INT8 3/4. The Inkling BF16 tariff logic used wrong tier boundaries. See [methods](fidelity-method.md). The INT8 run used another memory plan. No quantization change follows from these small samples.

## 5. Memory and long contexts

Both new matched native runs and the live OpenCode and protocol probes recorded zero host swap-outs. The 6,656 MiB run saw 1 MiB of system swap growth and zero task swap-ins. The [earlier peer warmup](qwen4-smoke.json) began with 4,613 MiB available, peaked at 5.77 GB and stopped with a 720.50 MiB increase in system swap in use. This motivated startup checks before and after file validation. The default peer launch now needs normal pressure and 6,656 MiB reclaimable for Qwen or 7,424 MiB for stock Inkling at 16K. Longer windows have higher requirements. These are admission safeguards, not reserved memory. Metal overlaps physical footprint. Do not add the columns.

Previous [uncached local tests](../dual/REPORT.md) used Qwen BF16 and Inkling INT8 KV. Rates below are generated tokens/s. A pass requires retrieval and the code fix.

| Actual input | Qwen4 | Inkling 2 Mini |
|---:|---|---|
| 16,384 | 15.63 pass | 15.60 failed, repeated log |
| 32,768 | 16.05 pass | 12.68 pass |
| 65,536 | 16.68 pass | 12.25 pass |
| 131,072 | 13.95 pass | 11.31 pass with one chunk, 8.407 GB |
| 200,000 | 14.63 pass | No output, swap guard |

The prior Inkling attempts stopped at 451.75 MiB and 396.19 MiB host swap-outs against the 384 MiB limit. The second saw repeated lid sleep and peaked at 8.942 GB. The [new admission check](inkling-200k.preflight.json) saw 3,541 of the requested 9,800 MiB and refused to load. There is no uninterrupted successful 200K Inkling run. Its active KV must remain resident. The standard switch caps BF16 at 16,384 total positions, stock INT8 at 66,560 and the hash-pinned one-chunk INT8 variant at 135,168. These include output space. Qwen's previous 200K prefix test reached 200,850 total input tokens with 200,320 reused on the last request.

## 6. Daily configuration

Use Balanced, 16,384 context and BF16 KV for either dual-server model. Keep Qwen loaded for interactive coding. Choose Inkling explicitly for its own tokenizer and draft, and use a zero thinking budget for short answer-only work. Select the optional larger Inkling window only when needed on an idle machine. The available profiles are Low 8 GB, Balanced 10 GB, Performance 12 GB, Maximum 13 GB and Automatic. Set `--memory-profile`, `Q4_MEMORY_PROFILE` or [TOML](../../examples/profiles.toml). Automatic selects at worker startup. The expert store adjusts within the ceiling. If a guard refuses startup, free resources or use the smaller native Qwen configuration. A larger profile does not supply more free RAM.

## 7. Start and use

From the workspace root start one server. For the dual endpoint use the first command. The second command is the smaller native Qwen alternative used for the streaming checks.

```sh
python3 -B tools/switch.py --memory-profile balanced --inkling-thinking-budget 0
python3 -B tools/run.py --dflash2 --ctx 8192 --memory-mib 4096 --cache-mib 640
```

With the dual endpoint, use `OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/qwen4-35b-a3b`. Select `q4m1/inkling-2-mini` to change models. To stream from the smaller native server run `python3 -B tools/opencode_stream.py --model qwen4 --ctx 8192 'Explain this error.' 'Give an example.'`. See [switching and cache setup](../../docs/switching.md) for the opt-in `--persistent-cache --disk-gib 8 --project NAME` flags. Stop with Control-C. Allow the worker to drain.

## 8. Regression, streaming and endurance

[Host and integration](release-host.log) passed 134/134, [native CTest](final-ctest.log) passed 7/7, and all four [pinned cache suites](cache-engine.log) passed. These include mocked wake and process loss, real loopback sockets for cancellation, partial SSE, queue overflow and prefill shutdown, and upstream C++ fixtures for ownership, checkpoint adoption, crashes, CRC damage and quotas. A real OpenCode client with a gated mock provider also proved stdout was flushed before the last chunk.

The [real OpenCode 1.18.33 run](native-client/stream.json) used the low-cache native Qwen server, a private local client and three ordinary turns. Client startup was 0.95 s separately. Server prompt time is a first-token proxy. Times start at submission.

| Turn | Cached / new | Prompt time | First stdout | Completion | Text deltas |
|---|---|---:|---:|---:|---:|
| First | 0 / 210 | 5.35 s | 6.42 s | 13.84 s | 64 |
| Follow-up | 275 / 26 | 0.81 s | 0.84 s | 7.41 s | 57 |
| Follow-up | 359 / 28 | 0.81 s | 0.83 s | 7.99 s | 58 |

All streams reconciled to saved assistant messages. The numeric answers were 42, 84 and 42, though the first explanation incorrectly summed the tens. The [two-file edit](native-client/fixture.json) completed both reads and the edit, changed addition to multiplication, preserved the original test and passed that test in a constrained Python process. First visible text followed the tools at 70.51 s and the turn finished at 88.81 s. The [server](native-client/session.json) peaked at 3.435 GB physical footprint over 122 seconds and left no worker. This is the event-stream helper, not a change to stock `opencode run`. No new 131K or 200K visible-latency claim follows.

The [21-request native probe](qwen-recheck/session.json) ran for 195 seconds, peaked at 3.483 GB and left no worker. The earlier dual switch test verified Qwen → Inkling → Qwen, but its launchers predate these changes. The new full-worker queue, crash, durable replay, repeated switching and prolonged mixed usage remain release gates. [Reproduction commands](REPRODUCE.md) identify the tests still needed.
