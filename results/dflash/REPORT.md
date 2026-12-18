# Qwen4-35B-A3B on the 16 GB M1 Pro

**Balanced with qwen4m1 and a 16K limit delivered 29.63 and 29.31 generated tokens/s across two seven-request runs**, with 6.35 and 6.73 GB sampled peak footprint. Both scored 19/24 exact short answers. The native DFlash2 verifier reached 14.33 tokens/s on the matched 128-token coding request, 43.7% faster than the 9.97 reference. All nine native benchmark strings matched serial. The external runtime changes some output text. On [source reviews](#source-review-at-2k-through-32k) the default Metal budget produced 18.51 tokens/s. A larger cache reached 23.57 with memory warnings. Sustained 20 tokens/s with serial-identical output remains unproven.

Tests used the internal SSD on 16 December 2026. The same two Unsloth UD-IQ2_XXS shards include the full original IQ4_NL Engram table. All 256 routed experts remain eligible in each of 40 target layers. Each evaluated FFN uses the original top eight and shared expert. There is no per-token expert budget or target weight conversion. See the [design](../../docs/design.md), [build manifest](binaries.sha256) and [external research](../../docs/alternatives.md).

## Matched coding request

One sequence, 4,096-token context, 54 input tokens, 128 output tokens, temperature zero, seed 42 and no reused prompt tokens. The rate divides the 127 decode steps after the first token by server-reported generation time. Draft proposals never count as emitted tokens. Native runs used a 32-token microbatch, six readers and up to eight prefetch candidates. GB denotes decimal gigabytes.

| Engine | Prompt tokens/s | Decode tokens/s | Peak footprint GB | Returned text vs reference |
| --- | ---: | ---: | ---: | --- |
| [Earlier serial](../verified/REPORT.md) | 32.69 | 9.97 | 6.22 | Reference |
| [Current serial](../overlap/REPORT.md) | 23.59 | 9.79 | 5.55 | Same |
| [Native DFlash2](longer.json) | 26.96 | 14.33 | 5.73 | Same |
| [qwen4m1, 6,144 MiB Metal](window4/balanced.json) | 73.39 | 31.22 | 6.36 sampled, entire suite | Same |
| [qwen4m1, 7,168 MiB Metal](full-large.json) | 80.14 | 39.83 | 7.51 sampled, entire suite | Different |

The external runtime used automatic batching, BF16 activations and KV, FP32 recurrent state and a separate draft. The default Metal budget accepted 98 of 142 proposals, with 737 ms to first token. The larger budget accepted 97 of 130, with 675 ms to first token. This is a whole-server comparison. Both the numerical behavior and timing boundaries differ. The larger cache run reported pressure warnings after each timed request and changed the initial Python output. The 6,144 MiB run matched this particular 128-token reference. There is no proof of logit, route or answer parity for this runtime.

## Comparison with qwen4m1

Use `python3 tools/run_peer.py --memory-profile balanced --ctx 16384` for this offline alternative. It loads the same GGUF shards and the [RadixArk BF16 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), uses BF16 activations and KV, retains FP32 recurrent state and automatically adjusts verification width. The Metal allocation ceiling is 6,144 MiB within the 10 GB combined process cap. The [launcher](../../tools/run_peer.py) uses one sequence, a temporary home and no on-disk KV cache. Metal and process measurements overlap.

### Why the launcher uses full staging

One [earlier run](peer-daily.log) failed during a 54-token accuracy request. Pending read-aheads were still using space needed for mandatory reads in the upstream 128-place staging buffer. The frontend restarted the worker and retried. See the [upstream discussion](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/m1/EXPERIMENTS.md) and [allocation code](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/model/ExpertStore.cpp#L650-L742).

The launcher uses an explicit local model ID and the standard runtime settings, avoiding the automatic single-lane preset. Staging now has one place per possible expert in a layer, 293,601,280 bytes instead of 146,800,640. This is separate from the persistent expert cache. Startup checks verify staging and all 10,240 routed experts. The model files are unchanged. Switching presets also changes prompt retention and the draft cost heuristic. Benchmarks now reject engine restarts. The [earlier experiments](TRIALS.md), including the 38.53 tokens/s compact result, are kept separate. No claim is made that the prebuilt external runtime contains the later source fix.

### Daily workload at 16K

The [first full-staging run](full-daily.json) completed all 33 requests. There were no engine restarts, pressure warnings after timed requests or new system swap-outs. It served 2,029 output tokens in 73.29 seconds, including prompts. Generation took 68.24 seconds for 2,022 timed decode steps after the first token of each request. This is 29.63 generated tokens/s and 27.69 tokens/s end to end. The seven speed prompts were short, with 40–55 input tokens each. The context ceiling is 16K. The long-input tests below measure real prompt lengths separately.

| Case | Prompt tokens/s | TTFT ms | Decode tokens/s | Accepted | Tokens/draft cycle | GPU ms/step | Expert hits | Process read GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First Python, 128 | 71.10 | 761 | 30.95 | 77.6% | 4.23 | 32.14 | 60.2% | 3.96 |
| Repeated Python, 128 | 72.33 | 747 | 31.71 | 86.2% | 4.24 | 31.36 | 62.2% | 3.87 |
| Python, 493 | 71.78 | 752 | 28.83 | 84.1% | 3.88 | 34.48 | 61.6% | 3.65 |
| Debugging, 512 | 69.37 | 678 | 27.55 | 80.2% | 3.27 | 36.07 | 65.4% | 3.48 |
| Conversation, 256 | 63.81 | 627 | 26.97 | 47.3% | 2.25 | 36.78 | 79.6% | 2.90 |
| Reasoning, 256 | 75.63 | 727 | 33.95 | 86.7% | 4.42 | 29.29 | 63.6% | 3.84 |
| Mathematics, 256 | 72.32 | 733 | 33.74 | 85.4% | 4.51 | 29.47 | 62.8% | 3.73 |

The [per-case rates](full-daily-rates.json) use upstream timing boundaries with zero reused or deduplicated prompt tokens. Startup warmup precedes the timed requests. Each uses a separate cache salt. The first response follows fresh startup. Repetition can benefit from resident experts. GPU time uses the change in upstream decode GPU counters per emitted step. The [Metal timer](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/metal/MetalBackend.mm#L1035-L1052) spans the first command buffer start through the last completion. It can include time between buffers and cannot be compared directly with a sum of kernel durations. Expert hit rate is one minus reads divided by routed experts during decode. The native ready-hit counter has different semantics. External process disk throughput includes both prompt and generation. Per-process swap-ins and non-overlapped I/O waits were unavailable in this backend.

One hundred millisecond samples cover launcher, frontend and workers. Peak footprint was 6.35 GB. The sum of the individual lifetime peaks was 6.48 GB. Peak RSS was 1.73 GB and Metal allocation 5.51 GB. These counters overlap. The runtime reported nominal thermal state. Output text and timings may vary with automatic verification. Temperature zero, seed 42 and a matching exact-answer score do not guarantee the same logits or token sequence. The longer Python answer contained the expected loop and four correct examples. Six other responses exhausted their output caps. They are speed measurements, including two unfinished explanations.

### Cache and repeatability

The [repeat](full-repeat.json) used a fresh server with the same 6,144 MiB Metal ceiling and 16K window. The [4K run](full-large.json) used 7,168 MiB for Metal. The [pooled measurements](release.json) exclude startup and the 26 accuracy and API checks. The end-to-end column includes prompts and client request time. A separate [rate file](full-repeat-rates.json) includes the repeat's TTFT and GPU counters for each request.

| Run | Decode tokens/s | End to end | Accepted | Tokens/draft cycle | Slots at end | Footprint / RSS / Metal GB | Host wired peak GB | Pressure after requests |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16K first | 29.63 | 27.69 | 77.6% | 3.55 | 1,771 | 6.35 / 1.73 / 5.51 | 9.35 | Normal |
| 16K repeat | 29.31 | 27.40 | 80.4% | 3.60 | 1,771 | 6.73 / 2.07 / 5.51 | 9.42 | Normal |
| [4K default](window4/balanced-rates.json) | 30.61 | 28.55 | 79.0% | 3.58 | 1,766 | 6.36 / 1.90 / 5.57 | 9.50 | Normal |
| [4K larger cache](full-large-rates.json) | 38.15 | 35.25 | 72.3% | 3.52 | 2,772 | 7.51 / 1.73 / 6.33 | 10.22 | Warning |

All four runs showed nominal sampled thermal state, 5/6 and 19/24 short answers, correct SSE and a valid lookup call. The default 4K run recorded 3,396 system swap-out pages in one interval during startup. The other three recorded zero new swap-outs. Process CPU across the two 16K runs ranged from 101% to 112% of one core. Each run used a complete target and the full staging allocation. The [larger-cache log](full-large.log) records optional state buffer requests that could not be met. Use 16K Balanced for interactive work. The higher 4K rate is a single measurement under memory pressure.

With the 4K window held fixed, the 7,168 MiB run processed 24.6% more generated tokens per second. The 512-token Python answer ran at 30.90 vs 37.91 tokens/s. The fraction of routed experts served without a new read rose from 64.8% to 76.0%. The [4K log](window4/balanced.log) shows that expert capacity shrank as state buffers were allocated. The final slot counts in the table can differ from the capacity during generation. Changes to verification width and generated text prevent attributing the entire difference to cache size.

[Upstream](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/server/diagnostics.py#L418-L422) counts one anchor plus accepted proposals per draft cycle. Serial fallback steps still count toward throughput and their time stays in the denominator. Thermal and memory pressure are sampled states. These counters cannot rule out brief throttling or application stalls between samples.

The two 16K passes returned the same 24 short answers. Three had incorrect values and two failed exact formatting. Six of seven timed responses differed between the passes. Six first-pass replies and all seven repeats reached the length limit, including math responses that stopped before giving the answer. Each long Python reply contained the expected loop and four correct literal examples. The checker parses these without executing model-generated code. The tests establish observed throughput and a small set of behaviors. They cannot establish equal long-form accuracy.

### Scheduling cost on the peer

In the first 16K run, the decode command span averaged **33.54 ms per emitted step**. There were 12.56 [expert host steps](https://github.com/semsturgut/qwen4m1/blob/c21e1663c9a51c0ae3fc770c61645f47c4341eeb/runtime/metal/MetalBackend.mm#L826-L842) per emitted step. Pickup accounted for 0.44 ms, work for 10.70 ms and resuming GPU work for 2.42 ms. The repeat measured 0.45, 10.96 and 2.39 ms respectively. The work counter covers expert management including storage, with no split between CPU computation and blocking reads. It falls from 10.42 to 7.40 ms per step in the 4K cache comparison. These intervals fall within the command span and should not be added to it. The controller's acceptance and the number of verification cycles also affect these rates.

### qwen4m1 memory profiles at 16K

Each [profile](../../tools/peer_profiles.py) used a fresh server, the same seven timing requests, 24 short answers, SSE and a lookup call. The Balanced row uses the first of the two completed 16K runs above. The [pooled counters](release.json) include the repeat, acceptance, GPU, thermal, wired and compressed memory samples. Each profile passed 5/6 and 19/24 with identical failed cases and passed both API checks. None recorded a worker restart.

| Profile | Metal ceiling MiB | Prompt tokens/s | Decode tokens/s | End to end | Decode hits | Process read GB/s | GPU ms/step | Footprint / RSS / Metal GB | Host swap-out pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Low](window16/low.json) | 5,632 | 64.36 | 22.88 | 21.61 | 51.4% | 3.61 | 43.47 | 6.17 / 1.82 / 4.97 | 44 |
| [Balanced](full-daily.json) | 6,144 | 71.07 | 29.63 | 27.69 | 65.8% | 3.57 | 33.54 | 6.35 / 1.73 / 5.51 | 0 |
| [Performance](window16/performance.json) | 6,144 | 69.85 | 28.87 | 27.01 | 65.9% | 3.52 | 34.42 | 6.33 / 1.65 / 5.51 | 0 |
| [Maximum](window16/maximum.json) | 6,144 | 68.39 | 28.36 | 26.53 | 66.0% | 3.43 | 35.04 | 6.34 / 1.73 / 5.51 | 0 |
| [Automatic, selected Low](window16/automatic.json) | 5,632 | 62.04 | 23.25 | 21.89 | 50.9% | 3.66 | 42.77 | 5.80 / 1.70 / 4.97 | 0 |

Profiles set process ceilings. The peer reserves 1,024 MiB outside the Metal ceiling, so Low limits the default 6,144 MiB to 5,632. Balanced, Performance and Maximum all used the same default Metal limit. None needed the full process limit. In addition to the launcher, benchmark runs stop at 10 GB combined usage. The Automatic run started with about 9.2 GiB reclaimable, resolving to Low. One Maximum request ended in a pressure warning. All other post-request pressure samples were normal, and sampled thermal state was nominal. These are separate runs on a shared Mac. For more expert slots, the 4K comparison above tests an explicit Metal increase.

### Native verifier on the same seven prompts

A [second native comparison](generation.json) used Balanced with the same prompts and output caps as the external trials. The [matched report](full-workloads.json) checks that input lengths match. Six of seven text responses differed from the first full-staging 16K run. All seven ran with zero prompt reuse. The native server averaged **13.97 decode tokens/s** and 13.07 tokens/s including prompts. The first coding request coincided with host pressure. The later math request reached 18.55 tokens/s. The 512-token Python response matched the reference loop and four test expectations.

| Request | Prompt tokens/s | TTFT ms | Decode tokens/s | Accepted / proposed | Decode ready hits | Process CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First Python | 27.45 | 1970 | 10.07 | 98 / 144 | 76.3% | 261% |
| Repeat Python | 31.32 | 1726 | 17.35 | 98 / 144 | 96.3% | 239% |
| Sustained Python | 38.24 | 1413 | 14.84 | 378 / 656 | 96.3% | 232% |
| Debugging guide | 40.65 | 1158 | 13.81 | 367 / 715 | 96.7% | 232% |
| Conversation | 24.06 | 1664 | 10.17 | 143 / 555 | 98.9% | 213% |
| Reasoning | 43.39 | 1269 | 16.05 | 189 / 321 | 97.6% | 230% |
| Mathematics | 37.27 | 1423 | 18.55 | 199 / 278 | 97.1% | 231% |

TTFT here measures time to the first nonempty SSE content at the client. The external server reports TTFT internally and delivers the timed response as nonstreaming JSON. The native run peaked at 7.79 GB footprint, 7.54 GB RSS, 7.57 GB Metal and 9.78 GB wired system-wide. Host swap usage fell by 1.51 GB overall, although 15,128 swap-out pages were recorded by the end of the first request. No further increase was observed during the remaining six. Task swap-ins stayed at zero and sampled thermal conditions remained nominal.

## Same five workloads

The [comparison](comparison.json) validates prompts, settings, text, answers, counters and memory against the earlier reference. The [serial comparison](serial-comparison.json) repeats that check against the newer serial build. Four workloads have two 32-token outputs apiece. Long has one 128-token output. The CPU control runs without speculation. Each Metal run uses five proposals, narrow matrix-vector verification and shared Metal scratch. The original memory limits are explicit to keep comparisons consistent. The current server defaults to Balanced.

| Workload | Limit MiB | Prompt tokens/s | Decode tokens/s | Decode change | Peak footprint GB | Peak RSS GB | Peak Metal GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [CPU](cpu-6144.json) | 6144 | 5.45 | 3.79 | −15.6% | 4.97 | 4.65 | 0 |
| [Demand only](demand-6144.json) | 6144 | 21.63 | 11.41 | +27.7% | 5.61 | 5.46 | 5.40 |
| [Extended](extended.json) | 6144 | 28.66 | 11.93 | +8.7% | 5.95 | 5.75 | 5.72 |
| [Default](default.json) | 6656 | 29.71 | 13.26 | +27.4% | 6.07 | 5.85 | 5.85 |
| [Long](longer.json) | 6656 | 26.96 | 14.33 | +43.7% | 5.73 | 5.50 | 5.52 |

The [resource records](measurements.json) show zero task swap-ins. Default saw 5,932 system swap-out pages and 88,801,280 bytes of global swap growth. Other runs recorded zero new swap-out pages. Memory pressure varies across runs, including the unchanged CPU control. A global counter does not identify which process was paged out. The long run used 252% aggregate process CPU, with 7.94 GB of system wired memory at peak and 326 MB peak process compression. RSS, physical footprint, Metal allocation and wired memory overlap. Do not add them. The thermal state was nominal at samples. Clock throttling was not measured directly.

| Workload | Ready hits | Already loading | Expert GB requested | Requested GB/busy s | Process read GB/wall s | Decode wait ms/step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU | 89.7% | 0.2% | 15.16 | 1.99 | 0.44 | 29.05 |
| Demand only | 78.5% | 0% | 11.83 | 2.67 | 1.20 | 31.48 |
| Extended | 90.9% | 6.8% | 10.61 | 2.69 | 1.25 | 19.87 |
| Default | 87.2% | 9.6% | 13.83 | 3.30 | 1.76 | 19.94 |
| Long | 89.8% | 7.9% | 12.10 | 2.86 | 1.18 | 16.69 |

Hits and bytes cover prompt plus generation for the timed requests. Wait counts exposed route waits per emitted decode step. Process reads and logical requests have different accounting. Neither measures raw peak NVMe bandwidth. Cold means no prior request in the process. macOS file caches were never forcibly cleared.

## Memory profiles on the 54 / 128 workload

Each [profile capture](profiles.json) is a separate fresh server run at the same context, batch, model and draft width. The limits are ceilings. Available memory changed substantially during the sweep, so these numbers cannot rank the profiles by performance. Automatic selected Low on this host. All five outputs matched the reference. All five accepted 98 of 144 proposals and had zero task swap-ins.

| Profile | Prompt tokens/s | Decode tokens/s | Ready hits | Decode wait ms/step | Peak slots GB | Peak footprint GB | Peak RSS GB | Peak Metal GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Low](profile-low.json) | 20.81 | 10.09 | 89.2% | 31.80 | 2.79 | 5.43 | 5.21 | 5.22 |
| [Balanced](profile-balanced.json) | 11.91 | 8.84 | 61.5% | 42.39 | 1.58 | 4.22 | 3.96 | 4.01 |
| [Performance](profile-performance.json) | 26.20 | 15.11 | 90.3% | 15.09 | 3.58 | 6.22 | 5.99 | 6.01 |
| [Maximum](profile-maximum.json) | 27.20 | 13.84 | 89.2% | 18.16 | 2.57 | 5.22 | 5.05 | 5.01 |
| [Automatic](profile-automatic.json) | 29.87 | 16.06 | 92.4% | 12.51 | 3.70 | 6.35 | 6.16 | 6.13 |

Balanced recorded 25,104 new host swap-out pages and 344,195,072 bytes of global swap growth. Other profile runs recorded no new swap-out pages. The [instrumented Balanced run](balanced.json) earlier in the session retained 3.32 GB of experts, hit 90.4% and generated 14.15 tokens/s. None of these observations tests full residency at 10–13 GB. Leave Balanced as the default and use Automatic alongside a busy editor. There is no demonstrated gain from forcing Maximum here.

### 128-token repeat with more host headroom

[Repeating the same speed sweep](repeat/profile-summary.json) preserved the generated text, with zero task swap-ins and zero new host swap-outs in every run. The difference between sweeps is large enough to make a single profile ranking unreliable. Increasing a budget cannot guarantee either free host RAM or a larger hot set.

| Profile | Prompt tokens/s | Decode tokens/s | Ready hits | Peak footprint GB | Peak RSS GB | Peak Metal GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 33.61 | 17.68 | 93.6% | 6.47 | 6.45 | 6.25 |
| Balanced | 35.52 | 17.49 | 94.2% | 7.28 | 7.24 | 7.06 |
| Performance | 35.60 | 17.57 | 94.5% | 7.60 | 7.62 | 7.38 |
| Maximum | 35.45 | 18.54 | 94.8% | 7.66 | 7.67 | 7.44 |
| Automatic selecting Low | 22.27 | 18.21 | 93.5% | 6.47 | 6.53 | 6.25 |

### Accuracy by profile

The [accuracy sweep](accuracy-summary.json) reran the 24 exact answers, SSE, required lookup call and two 32-output Python requests per profile, on a quieter host. Every profile matched both timed strings and all 24 reference answer strings. The same five answers failed exact matching in each case. SSE and the lookup call passed on all five. Each recorded zero task swap-ins and zero new global swap-out pages. Automatic again selected Low. The two timed requests cover 62 emitted steps, significantly shorter than the 128- and 512-token comparisons.

| Profile | Exact | Prompt tokens/s | Decode tokens/s | Ready hits | Peak footprint GB | Peak RSS GB | Peak Metal GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Low](accuracy-low.json) | 19/24 | 37.22 | 16.93 | 92.7% | 6.48 | 6.38 | 6.25 |
| [Balanced](accuracy-balanced.json) | 19/24 | 39.55 | 17.46 | 93.3% | 7.90 | 7.71 | 7.69 |
| [Performance](accuracy-performance.json) | 19/24 | 43.89 | 19.16 | 95.4% | 8.30 | 8.12 | 8.07 |
| [Maximum](accuracy-maximum.json) | 19/24 | 45.23 | 19.43 | 95.7% | 8.22 | 8.06 | 8.00 |
| [Automatic](accuracy-automatic.json) | 19/24 | 39.17 | 17.65 | 93.2% | 6.48 | 6.53 | 6.25 |

## GPU and scheduling

The long request took 2.003 s to process the prompt and 8.864 s for generation. **98 of 144 proposals were accepted** in 29 cycles, with 173 verified rows, 4.38 emitted tokens per cycle and 305.66 ms per cycle. The separate [instrumented Balanced run](profile.json) ran at 14.15 tokens/s. Per emitted step it spent 26.16 ms on target graph GPU work outside routed experts, 10.39 ms on expert GPU work and 6.64 ms on the draft. GPU time totaled 43.19 ms, down from the [earlier serial profile's](../verified/REPORT.md) 61.71 ms. The measured elapsed time was still 70.68 ms, including 16.46 ms of graph wait. Reaching 20 requires saving 20.68 ms per step in this profile. Savings must include non-GPU work.

The instrumented run averaged 9.59 target synchronizations and 0.46 draft synchronizations per emitted step. Batching amortizes the boundaries across accepted tokens. It still uses roughly 42 target boundaries per verification cycle. The [serial changes](../overlap/REPORT.md) fuse normalization, shared projections, gating and residual updates and overlap encoding with SSD demand reads. Their end-to-end serial rate did not improve over the last reference.

The [experimental runs](../dflash-dev) isolate several choices. Each value comes from a single run on a shared machine.

- Ordinary narrow matrix-vector reductions reduced [583 differing routed sets](../dflash-dev/routes.json) to [zero](routes.json). The faster narrow MMA experiment reached [16.17 tokens/s](../dflash-dev/performance.json) but failed the route criterion in the instrumented comparison.
- Narrow widths [four](../dflash-dev/strict4.json), [five](../dflash-dev/strict5.json), [six](../dflash-dev/scalar.json) and [seven](../dflash-dev/strict7.json) reached 12.95, 15.31, 13.46 and 13.89 tokens/s respectively. Five remains the default.
- Reusing unpacked IQ weights for repeated experts across rows passed the [bitwise check](../dflash-dev/group-check.json). It slowed the wide verification experiment from [14.92](../dflash-dev/profile-base.json) to [13.09](../dflash-dev/profile-pairs.json) tokens/s. It stays off.
- At width three, [separate](../dflash-dev/long-own.json) and [shared](../dflash-dev/long-shared.json) scratch gave 13.71 and 13.42 tokens/s and 5.46 and 5.54 GB peak footprint. Aliasing was confirmed. This test does not demonstrate a process memory saving.
- [Adaptive backoff](../dflash-dev/adaptive.json) reached 14.65 vs [15.56](../dflash-dev/balanced.json) tokens/s with fixed width six in the early experiment. It is available via `--adaptive-draft` for low acceptance requests.

## Long-context retrieval

The [native context test](contexts.json) generated deterministic build logs with the value 641783 inserted near the middle. The server counted each templated input and verified zero prompt reuse. Balanced, Metal, DFlash2, a 32,768-token context and 128-row prompt batches were used. Each reply contained seven tokens including termination, leaving only six timed decode steps. Those short answers do not measure sustained generation.

| Actual input tokens | Correct | Prompt tokens/s | First content s | Wall s | Cumulative peak footprint GB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | Yes | 66.56 | 30.77 | 31.74 | 7.83 |
| 4,096 | Yes | 74.82 | 54.74 | 55.33 | 7.97 |
| 8,192 | Yes | 75.07 | 109.13 | 110.13 | 7.97 |
| 16,384 | Yes | 71.44 | 229.33 | 230.30 | 7.97 |
| 32,752 | Yes | 73.26 | 447.08 | 447.83 | 9.09 |

The last input reserves 16 tokens for generation. [Per-case counters](context-rates.json) include CPU and process disk rates. The run peaked at 8.87 GB RSS, 8.93 GB Metal and 9.20 GB system wired. There were zero task swap-ins. During the last case 32,286 host pages were swapped out. Host swap usage fell by 1.76 GB across the whole test. The log lines are repetitive and the requested reply is brief. Correct retrieval does not establish accuracy on large repositories. First-token latency makes repeated cold long prompts impractical for interactive edits.

### Full staging with the original Engram file

The [qwen4m1 context sweep](full-contexts.json) used the identical five messages, a 32,768-token window, the default 6,144 MiB Metal ceiling and separate salts. All five replies returned 641783 without input reuse. Peak sampled process footprint was 6.73 GB, summed lifetime peaks 6.77 GB, RSS 1.82 GB and Metal 5.57 GB. System wired memory peaked at 9.29 GB. All five post-request samples showed normal pressure and nominal thermal state. No system swap-outs were recorded.

| Actual input tokens | Prompt tokens/s | TTFT s | Wall s | CPU | Process reads GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 380.16 | 5.39 | 5.87 | 29.2% | 1.87 |
| 4,096 | 382.38 | 10.71 | 11.01 | 22.0% | 1.72 |
| 8,192 | 362.41 | 22.60 | 22.97 | 20.3% | 1.61 |
| 16,384 | 338.78 | 48.36 | 48.69 | 20.1% | 1.56 |
| 32,752 | 326.92 | 100.18 | 100.59 | 17.8% | 1.44 |

The [server log](full-contexts.log) records a 99 MiB expert-store contraction and 123 evictions during the last request to make room for state. Each response measured only six decode steps. [Full context counters](full-context-rates.json) show 19.07 and 16.08 tokens/s for the last two short replies. The 29 tokens/s measured with short inputs should not be used to predict throughput on a full repository prompt.

## Source review at 2K through 32K

The [source prompt generator](../../tools/context_bench.py) places the real `adjust()` function from [engine.cpp](../../src/engine.cpp) amid project source excerpts. Each question asks for the severe and mild growth pauses in seconds, the severe threshold in MiB, an explanation and three boundary tests. Both runs used a 32,768-token window and reserved 256 positions for each reply. The [comparison script](../../tools/source_compare.py) checks identical message content, sampling settings, cache salt, limits and input lengths across runs. The server reported zero prefix reuse or deduplication for every request.

Each pair below gives the [default 6,144 MiB Metal limit](full-source.json) first and [6,912 MiB](source-large.json) second. Each pass measured 1,275 decode steps across 1,280 emitted tokens. The timing excludes model launch.

| Actual input tokens | TTFT s | Decode tokens/s | Decode hits | Tokens/draft cycle | Pressure after request |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2,048 | 5.71 / 5.72 | 20.39 / 24.64 | 50.9% / 65.0% | 3.04 / 3.20 | Normal / normal |
| 4,096 | 12.20 / 12.99 | 18.77 / 20.58 | 50.1% / 65.0% | 3.16 / 3.19 | Normal / warning |
| 8,192 | 24.21 / 23.65 | 19.28 / 24.83 | 54.6% / 71.4% | 2.62 / 2.86 | Normal / warning |
| 16,384 | 54.22 / 51.92 | 17.35 / 24.66 | 55.5% / 70.9% | 2.41 / 2.71 | Normal / warning |
| 32,512 | 114.16 / 103.33 | 17.14 / 23.71 | 48.9% / 69.7% | 2.68 / 2.76 | Normal / warning |

The [pooled measurements](source-summary.json) show **18.51 and 23.57 generated tokens/s**. Including all input processing, the two rates were **4.58 and 5.08 output tokens/s**. Expert host work fell from 16.61 to 12.22 ms per emitted step. Sampled process footprint peaked at 6.43 and 7.07 GB, RSS at 1.62 and 1.81 GB, Metal at 5.57 and 6.37 GB and summed lifetime peaks at 6.66 and 7.57 GB. Both runs had zero new system swap-outs. The [larger run](source-large.log) had a low point of 1,522 MiB estimated host headroom. The warning states and optional allocation shortfalls are reasons to leave this configuration opt-in.

The correct first line is `5,1,1536`. Neither run met the exact first-line requirement on any request, allowing whitespace but no Markdown. Ignoring emphasis, the values were correct on 3/5 and 4/5. Both runs reversed the two pauses at 16K. The default also reversed them at 32K. All ten replies hit the 256-token limit. These measurements do not establish completion of the requested review or demonstrate a quality gain from increasing cache size. There is no serial long-review control for this task.

For an occasional long request with extra headroom, use `python3 tools/run_peer.py --memory-profile balanced --ctx 32768 --metal-mib 6912`. Keep the default limit for everyday use and reuse prefixes when possible.

## Fidelity and client behavior

- The [16K peer API checks](full-api.json) passed strict JSON, SSE, a function call, use of its simulated result, Python syntax and structure, multi-turn recall, cancellation after one token and the first recovery request. The overall practical check still reports a failure. The acknowledgment contained an extra period and the next turn reused 32 of the 41 input tokens, below the full-prefix assertion. The tool follow-up reused 160 input tokens. The [log](full-api.log) records a cancellation, with recovery in 0.55 seconds.
- The same test explicitly invoked the launcher's idle-release function without inducing host pressure. The combined process footprint sampled before, during and after release was 6.48, 2.12 and 6.24 GB. Current Metal allocation fell from 5.38 to 1.02 GB. The server reported a 1.04 second restoration. The request including restoration took 1.91 seconds, returned 42, and showed the original 10,240 experts with 256 staging places. The host recorded zero new swap-outs. This exercises release and recovery and does not simulate a simultaneous memory-intensive application.
- The [OpenCode 1.18.33 offline test](full-code.json) used a 16K window, a temporary project and read permissions for two Python files. The client called the read tool on both files, identified the observed result 20 and expected result 91, and proposed `return price * quantity`. It took 15.94 seconds including the tool calls. The second request reused 928 input tokens. The [native offline test](native-offline.json) also passed, in 34.03 seconds with 6.19 GB peak footprint. These are CLI times after server readiness. They include no installation and do not measure a large repository. Multiple client settings changed since the early slow runs. No single cause of the earlier stall has been established.
- All nine native timed requests and all short-answer strings matched the reference. Exact answers stayed at 5/6 and 19/24, including the same five extended failures. One of those included correct digits followed by extra text. SSE and the constrained lookup call passed in both answer runs. This sample cannot establish general coding or reasoning quality.
- [Route comparison](routes.json) checked the prompt and all 5,080 committed decode layer rows against serial. Every selected set matched. At step 91, layer 17 two selected IDs traded order. [Serial logit checks](logits.json) showed zero changed Metal logits across 12 positions. [Rollback](rollback.json) forced zero, two and five acceptances, tested follow-up tokens and compared clean prefixes. All 19 serial and 20 clean-prefix top choices matched. Maximum absolute logit differences were 0.000160 and 0.0000505. Changing rejected tails at identical batch width changed zero logits and zero captured features in ten comparisons. General bitwise equality to serial is unproven.
- The first rollback test uses draft metadata and host taps. The separate [paired device rollback test](draft-rollback.json) loads both models, [confirms device injection and shared scratch](draft-rollback.log), then forces two different suffixes after zero or two acceptances. Both contexts are trimmed before a real proposal and verification. All twelve follow-up rows agreed bitwise between tails, including device features, target logits, next proposal IDs and selector scores. This checks outcomes after restoration. Internal cache bytes were not directly compared. The draft lacks a feature-source key and uses the pinned attention-mixer fallback.
- [Seven native tests](ctest.log) passed. [Projection and recurrence tests](comparison.json) checked 417,792 expert outputs, ten dense matrices and 1, 17 and 64 recurrent steps. Maximum absolute DeltaNet error was 2.98e−8.
- The [native workflow checks](practical.json) passed schema-constrained JSON, SSE, a tool call and simulated result, Python syntax and structure, disconnect and recovery, follow-up recall and reuse of 43 prefix tokens. One exact check failed because the acknowledgment was `OK.` including a period. That run peaked at 4.91 GB with 40,536 system swap-out pages, 614 MB global swap growth and zero task swap-ins.
- [OpenCode 1.18.33](opencode.json) returned 42. In the [attached Python fixture](attached.json) it returned the observed 20, expected 91 and corrected multiplication. Its [server log](attached.log) recorded 547 input tokens, 55 output tokens and 29.07 s total model time. The CLI took 223.84 s. An initial [read-tool trial](debug.log) was interrupted after the server had completed and the client had yet to return. These isolated tests used temporary homes.

See [reproduction commands](../../README.md) and [the verifier](../../tools/draft_report.py). Timing is hardware- and pressure-dependent.
