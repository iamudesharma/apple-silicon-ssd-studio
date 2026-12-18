# M1 Pro native verification results

The same 54-token Python prompt with 128 output tokens reached **21.36 generated tokens/s** at a peak physical footprint of **6.21 GB**. The [original serial run](../verified/REPORT.md) measured 9.97 and the [previous native verifier](../dflash/REPORT.md) 14.33. The speedup over the original is 2.14×. All nine timed strings and all 30 short-answer strings across the five workloads match the original reference, including its mistakes. A longer 512-output test initially ran at **18.88 tokens/s**. Throughput depends on the prompt, acceptance and memory available to the cache.

## Run the optimized path

```sh
python3 tools/run.py --dflash2 --memory-profile balanced --stats
```

On the prepared 16 GB M1 Pro the optimized DFlash2 settings are eight queued rows, advance scheduling of multi-row reads and dense mask 124. The [launcher](../../tools/run.py) selects them on the standard Metal path. The prior verifier is available with `--dflash2 --verify-mode classic`. Run `python3 tools/run.py` for the original serial path. No model conversion is required.

## Matched regression suite

Same internal SSD, original split Unsloth UD-IQ2_XXS, full IQ4_NL Engram, 40 target FFNs, 256 eligible experts per layer and original top eight. Temperature zero, seed 42, no prompt reuse. The 128-output test counts 127 emitted steps after the first token. Other tests use two 32-output requests. Comparisons use lower memory ceilings to reproduce the old settings, independent of the daily Balanced default.

| Workload | Original decode t/s | New decode t/s | Prompt t/s | Peak footprint / RSS / Metal GB | Ready hits | Process read GB/s | Route wait ms/step | Exact |
|---|---:|---:|---:|---|---:|---:|---:|---|
| [Default](default.json) | 10.41 | 21.11 | 41.82 | 6.490 / 6.353 / 6.254 | 88.4% | 1.69 | 11.47 | 5/6 |
| [128 output](longer.json) | 9.97 | 21.36 | 36.63 | 6.207 / 6.209 / 6.000 | 88.1% | 1.17 | 11.08 | Same text |
| [Extended 6144 MiB](extended.json) | 10.97 | 21.49 | 43.09 | 5.952 / 6.005 / 5.717 | 88.9% | 1.70 | 10.75 | 19/24 |
| [Demand only 6144 MiB](demand-6144.json) | 8.93 | 21.10 | 28.89 | 5.937 / 5.989 / 5.716 | 83.1% | 1.37 | 11.58 | Same text |
| [CPU 6144 MiB](cpu-6144.json) | 4.49 | 4.75 | 6.20 | 6.207 / 6.287 / 0 | 73.4% | 0.71 | 40.13 | Same text |

[The comparison](comparison.json) also checks API responses, prefill counts, budget and route coverage. Hits and process reads cover timed prompts and generation. Route wait covers decode. Memory measures overlap. All five show zero host swap-outs during inference. The CPU control keeps its serial implementation. The [OpenCode arithmetic test](opencode.json) passed.

[Three fresh 128-output requests](balanced-repeat.json) on a single Balanced process reached 20.37, 21.44 and 22.44 t/s, pooled 21.38 at 7.117 GB peak footprint. Each returned the serial text. [512-output Balanced](balanced-long.json) matched the entire text of the [previous 512-token DFlash2 coding workload](../dflash/generation.json). Acceptance fell from 98/144 to 378/656, dropping average steps/cycle from 4.38 to 3.84. The new 512-output run used 7.011 GB at peak. Neither Balanced run recorded host swap-outs or task swap-ins.

## Daily profiles

The [speed sweep](profiles/profile-summary.json) used one fresh 54/128 request per profile. The [accuracy sweep](profiles/accuracy-summary.json) used two 54/32 requests, the same 24 short answers, streaming and a required tool call. The speed and accuracy peaks refer to separate processes. Each profile preserved every timed string and answer, scored 19/24 exact and passed both API checks. All ten processes reported zero system swap-out pages. The cache adapted to host availability, so small differences between profiles should not determine which one to use.

| Profile | Prompt t/s | Decode t/s | Footprint GB speed / accuracy | Ready hits | Route wait ms/step |
|---|---:|---:|---:|---:|---:|
| Low | 39.05 | 22.66 | 6.47 / 6.48 | 89.5% | 9.05 |
| Balanced | 39.12 | 22.20 | 7.25 / 8.12 | 90.7% | 8.60 |
| Performance | 38.34 | 20.91 | 6.88 / 8.37 | 88.8% | 10.48 |
| Maximum | 38.70 | 22.71 | 6.90 / 8.34 | 90.3% | 8.51 |
| Automatic, selected Low | 38.10 | 22.50 | 6.48 / 6.48 | 89.6% | 9.43 |

## Seven longer generation tasks

[One Balanced session](generation.json) processed all seven prompts with zero prompt reuse and produced identical text to [the earlier native session](../dflash/generation.json) on all seven. Pooled decode was **19.43 t/s**. The longer Python request reached 20.50 t/s here, compared with 18.88 from a fresh process. This result depends on process history and available cache. Peak physical footprint was 8.274 GB and peak Metal allocation was 8.053 GB. No host swap-outs or task swap-ins were recorded. The [external comparison](workload-comparison.json) checks the matched short inputs.

| Task | Input | Output | TTFT s | Prompt t/s | Previous native t/s | Optimized t/s | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Python, first | 54 | 128 | 1.365 | 39.60 | 10.07 | 23.01 | 98/144 |
| Python, repeated | 54 | 128 | 1.084 | 49.89 | 17.35 | 23.10 | 98/144 |
| Python, sustained | 54 | 512 | 0.936 | 57.76 | 14.84 | 20.50 | 378/656 |
| Debugging | 47 | 512 | 0.972 | 48.42 | 13.81 | 19.09 | 367/715 |
| Conversation | 40 | 256 | 0.867 | 46.17 | 10.17 | 12.79 | 143/555 |
| Reasoning | 55 | 256 | 0.979 | 56.21 | 16.05 | 21.29 | 189/321 |
| Mathematics | 53 | 256 | 0.935 | 56.74 | 18.55 | 24.45 | 199/278 |

[Stopping draft proposals below 0.20 probability](confidence.json) gave the same seven answers at 19.22 pooled t/s and 8.265 GB peak footprint. This showed no overall gain over 19.43 t/s, so the cutoff stays off by default.

## Which changes helped

The [profiled trials](summary.md) include separate paths and controls. Profiling records GPU timestamps at existing fences. The time sum can include overlapping work and is distinct from wall time.

* [Selective dense projections](../../tools/verify_dense.py) reuse unpacked Q6_K and Q8_0 values across two verification columns. The Q4_K 256 × 8192 mixer also spreads four independent row groups across idle lanes. A final odd column suppresses the second store. The larger Q4_K projection and Q5_K head instead process four output rows independently. [Pairing all matrices](pairs.jsonl) slowed both of those projections. [Selective dispatch](selective.jsonl) improved every measured median across nine matrices and widths 2, 3, 5, 6 and 8. All 90 comparisons returned bitwise-identical finite outputs on real weights. Each uses two warmups and 12 alternating measurements per variant.
* [Scheduling](../../src/engine.cpp) first pins resident hits for every row, then submits the selected reads before waiting on any row. Duplicate expert IDs share a slot and load. The original scores and rank order feed each projection. Small caches or unsupported layouts retain row-wise processing. At width five, six rows fit in one eight-row queue. The 128-output profile dropped from 2,320 to 1,160 explicit expert drains. Target graph fences stayed at 9.59 per emitted token amortized over speculative verification cycles.
* [Planned verification](dev/planned.json) reached 21.06 t/s at 6.39 GB. Its recorded GPU sum was 31.43 ms per emitted token across target graph (17.59), expert projections (8.53) and draft (5.30), with 11.01 ms route wait and 47.47 ms wall time per step. The two same-build controls measured 14.86 and 17.12 t/s. The change from the historical 65.73 ms GPU figure involves both different kernels and amortization over accepted tokens.
* The [batched expert kernel](../../kernels/batch.metal) passed the [direct bitwise check](dev/validate.json). [Direct graph handoff](dev/combined.json) cut explicit drains to 29 but reached only 18.78 t/s. Both remain opt-in for experiments. Each profiled trial kept all 5,080 ordered committed routes of the prior verifier. Against serial, two ranks exchanged places at one layer of one step, with every expert set unchanged.

## Fidelity and recovery

[Seven device tests](ctest.log) and the [serial graph check](logits.json) passed. The [target rollback test](planned-rollback.json) covered zero, two and five accepted proposals. It matched all 19 serial top choices. Logits varied by up to 0.000160 against serial. At fixed verification width, changing rejected suffixes left all ten compared rows and tap features identical. The [draft rollback test](planned-draft-rollback.json) verified shared Metal scratch and 12 follow-up rows after complete and partial rejection. These are bounded checks. They do not establish equivalence for every future prompt.

## Reproduce

Use fresh output directories. Run one device job at a time. The original captures used explicit `--queue-depth 8 --route-plan --verify-dense 124` before those became the DFlash2 defaults. See the [native executable hashes](binaries.sha256) and [host tests](host-tests.log).

```sh
tools/build.sh
zsh tools/verify_opt.sh results/new-verify-trials
tools/rebench.sh results/new-verify --dflash2
python3 tools/compare.py results/verified results/new-verify
python3 tools/profile_sweep.py --out results/new-verify/profiles
python3 tools/profile_sweep.py --accuracy --out results/new-verify/profiles
python3 tools/context_bench.py --dflash2 --watch-host --workloads --out results/new-verify/generation.json
python3 tools/bench.py --dflash2 --memory-profile balanced --speed-only --tokens 128 --repeat 3 --out results/new-verify/balanced-repeat.json
python3 tools/bench.py --dflash2 --memory-profile balanced --speed-only --tokens 512 --repeat 1 --out results/new-verify/balanced-long.json
```
