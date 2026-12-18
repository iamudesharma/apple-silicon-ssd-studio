# Testing a third graph per GPU submission

**Keep `--triple` opt-in.** The third graph saved another 1.46 waits per step in the four capped runs. The aggregate throughput difference was under 1% and the two run orders disagreed. The [default projection path](../projections/REPORT.md) still pairs up to two graphs.

The [scheduler](../../src/chain.inc) encodes at most two conditional routes on the original command buffer. Each selection tests all eight actual router IDs against its own snapshot. A first-route miss disables both downstream graphs. A second-route miss executes the first continuation and resumes normal routing from its output. Completed splits count once, with all cache updates committed in order at one fence. See the [design](../../docs/design.md#conditional-metal-execution).

## Order and cache controls

The [automated comparison](trace-comparison.json) checks the same 54-token Python prompt, 128 output tokens and model as the long baseline. All runs used Metal, a 6,656 MiB process target and the projection optimizations. The four measurements below each reached exactly 2,146,467,840 bytes of expert cache with a 2,048 MiB ceiling. All produced identical text and had zero observed task swap-ins and new system swap-outs. Peak process footprint was 4.27 GB.

| Run in execution order | Tokens/s | GPU ms/step | Route wait ms/step | Graph waits/step | Third graphs run | Cancelled after first miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Three graphs](chain-1.profile.json) | 9.32 | 63.63 | 23.24 | 33.17 | 240 | 1,003 |
| [Two graphs](two-1.profile.json) | 8.52 | 64.93 | 30.27 | 34.62 | 0 | 0 |
| [Two graphs](two-2.profile.json) | 4.80 | 76.94 | 62.79 | 34.84 | 0 | 0 |
| [Three graphs](chain-2.profile.json) | 4.64 | 76.89 | 63.77 | 33.38 | 228 | 1,000 |

Aggregating 254 steps per setting by elapsed time gave 6.14 tokens/s for two graphs and 6.20 for three. The mean wait counts were 34.73 and 33.28. The third graph ran 468 times on 1,017 actual second-route tests. An additional 2,003 encoded third graphs were cancelled before their router could run. A third graph sometimes takes the place of a pair that would otherwise have been possible. The net saving was 370 waits. The second pair of runs coincided with higher system load and much longer route waits. Both pairs are retained.

With the default adaptive expert limit, three graphs measured [10.27](triple-a.json) and [9.42](triple-retry.json) tokens/s. A two-graph control between them measured [10.20](pair-a.json). Varying memory pressure gave those runs different pool sizes. The first three-graph run observed 10,612 system swap-out pages and zero task swap-ins. One intervening [startup](triple-b.log) failed the reclaimable memory guard before loading weights. The retry used the same settings after headroom returned.

## Numeric and state checks

- [Both isolated tests](ctest.log) passed. The [test](../../tests/continuation.mm) compares the two dependent GPU outputs with direct execution. It rotates the slot table between routes, omits each of the eight IDs from either table in turn, and checks sentinel bytes on every skipped destination.
- The [standard teacher-forced run](logits.json) with `--triple` preserved all 2,979,840 Metal logits but completed no third graphs on those particular inputs.
- The [repeated-prompt test](warm.json) resets recurrent and KV state between identical inputs and retains the expert cache. The [profile log](warm.log) recorded 18 optimized decode steps, 35 successful continuations, seven of them third graphs. Eleven second-route misses and 90 prior cancellations exercised fallback. **All 5,959,680 Metal logits were bitwise identical**, with 24/24 top choices matching the CPU expert path. Peak footprint was 5.33 GB with no task swap-ins or system swap-outs.

Reproduce the warm check and a capped profile from the project root using a fresh output directory.

```sh
Q4_TEST_TRIPLE=1 Q4_TEST_WARM=1 Q4_TEST_CACHE=3072 Q4_PROFILE=1 build/bin/q4-parity models/*00001-of-00002.gguf
python3 tools/bench.py --speed-only --tokens 128 --repeat 1 --profile --cache-mib 2048 --triple --out results/retest/three.json
python3 tools/bench.py --speed-only --tokens 128 --repeat 1 --profile --cache-mib 2048 --no-triple --out results/retest/two.json
python3 tools/profile_report.py results/retest/three.json results/retest/two.json
python3 tools/trace_compare.py results/fused/longer.json results/retest/three.json results/retest/two.json
```
