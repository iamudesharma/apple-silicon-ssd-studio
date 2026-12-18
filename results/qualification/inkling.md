# Inkling 2 Mini qualification diagnostics

The original release, its Metal libraries and the working one-chunk trial are unchanged. The [optional probe](../../tools/inkling_diagnostics.py) compiled on this Mac with one compiler and passed the pinned source, archive, manifest and binary checks. **No live probe results are claimed.** The numbers below come from previous complete captures. The [131K](inkling-131072.preflight.json) and [200K](inkling-200000.preflight.json) qualification attempts stopped before loading a worker.

## What the existing measurements show

The two 128-output coding requests in each short run use the same text, different cache salts, automatic verification, BF16 KV and 16,384 context. Each contributes 127 post-first outputs. The Inkling requests set a zero thinking budget. The 131K run used the one-chunk trial with INT8 KV and a different prompt. See the [phase profile](../stability/inkling-profile.md) for request timings, memory and CPU counters.

| Saved decode window | Emitted after first | Routes | Resident misses | Misses/output | Source MB/miss | Fully read ahead | Credited to misses | Draft tokens accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Qwen4 cold + warm](../dual/qwen4-16k.json) | 254 | 56,587 | 21,557 | 84.87 | 1.449 | 19,274 | 8,802 | 190/247 |
| [Inkling cold + warm](../dual/inkling-bf16.json) | 254 | 60,545 | 21,219 | 83.54 | 2.610 | 10,996 | 8,283 | 197/245 |
| [Inkling 131,072](../dual/inkling-chunk-131k.json) | 89 | 31,363 | 11,093 | 124.64 | 2.646 | 6,095 | 4,596 | 62/135 |

For each request subtract `before.streamed_experts.decode` from `after.streamed_experts.decode`, then sum the deltas. Each load counts a physical block's distinct routed experts once. Use `read` for misses, `read_bytes / read / 1e6` for source MB per miss and `predicted_n - 1` for outputs. The two ahead columns use `read_ahead` and `prefetched`. Only completed whole experts count. Read-ahead can be partial or straddle a measurement boundary. The difference between those columns cannot establish wasted bytes. Likewise source bytes include speculative reads and may be served by macOS file cache. They cannot establish physical NVMe transfers.

Inkling incurred slightly fewer resident misses per output on the short pair. Its 55.37 GB of expert source reads versus Qwen4's 31.24 GB reflect higher traffic per miss. At both Inkling endpoints all 896 slots were occupied, with no pool shrink or growth. The six streamed slot sizes ranged from 1.783 to 3.193 MB versus 0.844 to 1.073 MB for Qwen4. Slot size measures the repacked layout. It differs from the size of the source rows. The older counters contain no block-level history, so repeated evictions cannot be quantified from them.

Inkling host steps averaged 0.49 ms pickup, 21.71 ms work and 4.40 ms resume per emitted token, compared with 0.36, 11.27 and 2.04 ms on Qwen4. These intervals overlap other operations. An entire GPU command span includes host waits. The higher work time is consistent with more bytes per miss, but it does not isolate the storage penalty. The 131K result also has a smaller share of accepted drafts and more misses per output. Length, prompt and configuration changed together.

## Source review

- [The layer schedule](../../.deps/research/qwen4m1/runtime/model/Inkling2Loop.hpp#L470) maps 48 applications onto 24 physical blocks. [The target](../../.deps/research/qwen4m1/runtime/model/Inkling2LoopTarget.cpp#L146) binds those same physical weights for all three passes through blocks 6–17. [The store](../../.deps/research/qwen4m1/runtime/model/ExpertStore.cpp#L557) touches resident slots before selecting replacements. A routed expert still resident needs no new staging or repack. A newly loaded slot gets a [quantized repack](../../.deps/research/qwen4m1/runtime/metal/kernels/shared/gguf_repack.metal#L287). Reusing the slot does not eliminate the next matrix operation. This review found no measurement of duplicated dequantization time.
- [The read-ahead policy](../../.deps/research/qwen4m1/runtime/model/ExpertStore.cpp#L1392) considers physical block + 1. Two loop transitions go from 17 back to 6 before the third reaches 18. When 18 streams, a prediction for 18 at those earlier transitions cannot serve 6 because [staging checks the block](../../.deps/research/qwen4m1/runtime/model/ExpertStore.cpp#L678). The same successor rule appears in long prefill. This is a possible source of wasted work. The saved logs do not say which pieces ran at that boundary. The policy and target routing remain unchanged.
- The [shared prefill arena](../../.deps/research/qwen4m1/runtime/model/RuntimeArenas.hpp#L574) creates views over a backing buffer. The shorter grouped geometry already reduced **planned** prefill storage from 1,056.0 to 596.8 MB across the saved configurations. Inkling expert staging remained 438,304,768 bytes. Avoid adding these allocations to measured physical footprint. No new scratch sharing, prefill changes or memory exemptions were introduced.

## Reproduce the optional trace

Use the pinned local checkout and release archive. Build and check commands leave both existing workers intact. The diagnostic root is `.deps/research/inkling-diagnostic-1chunk`. The current diagnostic source ID is `4f88188b026a67b35d16ede9f6c775888dea28e9853126ad53bbbb8d5c6718ca`. The local binary hash below is specific to this build. On another host verify the hash produced by its own build.

```sh
python3 -B tools/inkling_diagnostics.py --check-inputs
python3 -B tools/inkling_diagnostics.py --build
python3 -B tools/inkling_diagnostics.py --check-only --expected-sha256 48d8f35aeaa062d05f78d8250ebace401438515c3a29c14bb2a188564d2eb5eb
python3 -B tools/prepare_inkling_trial.py --check-only --expected-sha256 98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62
python3 -B -m unittest discover -s tests -p 'test_inkling*.py'
```

Use the [guarded short pair](../../tools/dual_bench.py) for both captures. Start only on an idle host and stop on any guard or error. Repeat with verification set to `all` in both arms and fresh output names for parity checks. Adaptive verification can respond to the overhead of instrumentation. Compare the two assistant responses and token counts before using the trace. The probe stays outside the server launcher.

```sh
python3 -B tools/dual_bench.py --short-pair --model inkling --ctx 16384 --kv-format bf16 --memory-profile balanced --min-host-mib 768 --max-swapout-mib 256 --verify-rows auto --inkling-trial-sha256 98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62 --out results/qualification/inkling-control.json
python3 -B tools/dual_bench.py --short-pair --model inkling --ctx 16384 --kv-format bf16 --memory-profile balanced --min-host-mib 768 --max-swapout-mib 256 --verify-rows auto --diagnostic --inkling-trial-sha256 48d8f35aeaa062d05f78d8250ebace401438515c3a29c14bb2a188564d2eb5eb --out results/qualification/inkling-probe.json
python3 -B tools/inkling_diagnostics.py --summarize results/qualification/inkling-probe.log --requests results/qualification/inkling-probe.json
```

Probe records contain aggregate counts and intervals only. A worker reports at most 2,048 commands with streamed expert loads. The parser rejects an explicit cap marker, missing or duplicate sequence numbers, malformed counters and unexpected decode shapes. Always supply the matching request capture to catch a missing suffix or unrelated traffic. The check reconciles loads, routes and misses by phase and source bytes across both phases. A truncated log alone cannot prove interval completeness.

| Probe output | Interpretation |
|---|---|
| `repeated`, `repeat_misses`, `rereads` | Decode visits to the same middle block and expert after its first route in one command, the subset missing then, and the subset also missing on an earlier visit. Counts reset every command. A reread may have been prefetched. |
| `staged`, `evictions` | Entries staged for GPU repack and occupied slots replaced by route claims. No timing of individual GPU unpack operations. |
| `demand_bytes`, `source_bytes` | Synchronous load bytes and engine-accounted expert bytes including read-ahead. |
| `demand`, `await`, `retire` | Time in nonempty synchronous reader batches, yielding for requested speculative pieces, and stopping a previous batch. These include host scheduling and may overlap GPU work. |
| `draft`, `target`, `commit` | Completed command-buffer spans. Regular target includes verification and commit together. A constrained ticket has separate forward and commit spans. |
| `gpu`, `gaps`, `split`, `wall` | GPU span, positive gaps between successive buffers, draft-to-target gap and ticket wall time. The split gap overlaps the total gaps. No extra Metal synchronization. Gaps cannot establish device-wide idleness. |
| `rows`, `accepted`, `retained` | Sums of actual lane rows, accepted draft count and retained target rows. Use request counters for emitted tokens and draft acceptance ratios. |

Times are arithmetic means in milliseconds per completed command. Missing or incompatible timing data remains null. There is no inference speed, physical disk latency, parity result or release approval implied by a successful compilation.
