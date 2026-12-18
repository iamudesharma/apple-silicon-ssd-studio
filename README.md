# Apple Silicon SSD Studio

Run Qwen4 and Inkling 2 Mini, generate short Wan videos, or create editable SVGs on a 16 GB M1 Pro. The project includes native C++ and Metal inference, explicit SSD weight readers, a guarded model switch and a local HTTP server. After setup, inference runs offline.

**New checkout** — Start with [the native build and Qwen weights](#set-up-a-new-checkout), [chat workers and Inkling setup](docs/switching.md#reproduce-the-offline-checks), then [Studio and optional media models](docs/media.md#install-on-another-checkout). The repository includes source, [third-party notices](docs/third-party/README.md), benchmark summaries and selected synthetic examples. Download model weights separately. Raw benchmark records, logs and build outputs stay local. References to those files in historical reports describe the original test workspace.

**One API for all models.** Run `./run.sh` on the prepared Mac for chat, SVG, tracing and video. It prints the Mac and trusted Wi-Fi addresses and loads the requested model on demand. Get the remote key with `./run.sh key`. The private Wi-Fi listener uses unencrypted HTTP. Use `./run.sh --local` to keep everything on the Mac. See [Wi-Fi setup, API examples and OpenCode](docs/studio-wifi.md).

The unified launcher keeps Qwen4 at 204,800 positions and Inkling at 16,384. For the same endpoints with 16,384 positions each, start `./studio.sh` instead. Keep 24 GiB free after installation for long-context Qwen. See [Studio installation](docs/media.md) and [M1 Pro results](results/media/REPORT.md). The original [Qwen-only fallback](docs/qwen4-api.md) remains available with `./run.sh qwen`.

**v1.0 qualification is still open.** See the [live hardware results](results/hardware-v1-1217/REPORT.md), [earlier qualification](results/qualification/REPORT.md), [reproduction instructions](results/qualification/REPRODUCE.md) and [fallback](results/stability/REPORT.md). For short coding sessions, start with Qwen4 on the [dual launcher](docs/switching.md) with Balanced and BF16. [Incremental OpenCode output](docs/switching.md#incremental-terminal-output) and [persistent prefixes](docs/switching.md#persistent-prefixes) are opt-in.

For **one OpenCode endpoint with two local models**, run `python3 tools/switch.py` and select
`q4m1/qwen4-35b-a3b` or `q4m1/inkling-2-mini` using the [dual configuration](examples/opencode.dual.v1.json).
Both use their own tokenizer, template and draft. The previous server exits before its replacement starts.
See the [setup and switching instructions](docs/switching.md) and [matched measurements](results/dual/REPORT.md).

For a [200K Qwen input](results/prefix/REPORT.md), the fresh request took 738.85 seconds to first token. Preserving the prefix cut that to 1.87–2.90 seconds for the next three direct requests. In a separate real OpenCode CLI run, the corresponding follow-ups first printed text after 6.47–15.59 seconds.

Inkling finished a 65,536-token input on the stock worker. The [optional smaller prefill build](docs/switching.md#optional-inkling-prefill-build) passed the 131,072-token test at 8.41 GB peak footprint. Mac memory guards stopped both 200K attempts. Use Qwen for 200K.

Run Qwen4-35B-A3B text inference on Apple Silicon from the original two [Unsloth UD-IQ2_XXS GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS). The 23.40 GB checkpoint includes the entire Engram table. A native C++/Objective-C++ engine streams the selected experts, Engram rows and token embeddings into bounded buffers. It plugs into a pinned llama.cpp graph, tokenizer and OpenAI-compatible HTTP server. Python handles setup, launch and tests. The inference process runs natively.

**For daily coding on this 16 GB M1 Pro**, the [qwen4m1 server](#optional-qwen4m1-server) averaged **29.63 and 29.31 generated tokens/s** over two seven-request runs at a 16K context limit. Peak sampled process footprint was 6.35 and 6.73 GB. These runs used short inputs and returned 19/24 exact short answers, the same score as the [9.97 tokens/s serial reference](results/verified/REPORT.md). Long answers differed. A 4K run reached 38.15 tokens/s with memory warnings. See the [measured results and fidelity limits](results/dflash/REPORT.md) before choosing a server.

The [2K–32K source reviews](results/dflash/REPORT.md#source-review-at-2k-through-32k) averaged 18.51 generated tokens/s with the default Metal ceiling and 23.57 with `--ctx 32768 --metal-mib 6912`. The larger setting reported pressure warnings on four of five requests. Both runs reversed two values at 16K, and all reviews reached the 256-token output cap.

Use the native engine when matching the reference matters. The [optimized native DFlash2 verifier](results/verify-opt/REPORT.md) returned the same text on all nine timed comparisons and generated **21.36 tokens/s** on the matched 128-token coding request at 6.21 GB. Three 128-output Balanced requests averaged 21.38 tokens/s. The 512-output request measured 18.88 tokens/s from a fresh process and 20.50 in a warmed process. Seven longer requests pooled 19.43 tokens/s. The [original serial reference](results/verified/REPORT.md) reached 9.97 tokens/s. Both Qwen servers retain all target experts and the original Engram table. Different arithmetic can affect near-ties.

This Mac also has a 16-core Apple Neural Engine. The [Core ML tests](docs/neural-engine.md) measured two real model components and tried overlapping the shared expert with Metal. Single-token decoding showed no advantage that justified changing the server. The optional Core ML probes run separately. The [design notes](docs/design.md) cover the research, cache policy, scheduling and kernels.

## Run the prepared workspace

Run one server at a time from the project root after preparing the binaries, target shards and applicable draft models. For the tested 16K configuration, start the [offline qwen4m1 server](#optional-qwen4m1-server).

```sh
python3 tools/run_peer.py --memory-profile balanced --ctx 16384
```

For the original serial path, use the native launcher.

```sh
python3 tools/run.py --stats
```

The server binds to `127.0.0.1:8080`, runs one sequence, and stops with Control-C. It accepts chat requests without an API key. The launcher limits browser origins to localhost and disables the server UI and built-in agent tools. The client can still ask the model to return function calls. The server does not execute them.

For faster coding experiments, stop the first server and start the optional verifier. Use the original launcher without `--dflash2` when serial reproducibility matters.

```sh
python3 tools/run.py --dflash2 --memory-profile balanced --stats
```

This enables the measured eight-row scheduling and selective Metal projections. Use
`--verify-mode classic` with `--dflash2` to restore the previous verifier. See the
[individual changes and correctness tests](results/verify-opt/REPORT.md#which-changes-helped).

In a second terminal, try a streaming request.

```sh
curl --no-buffer http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python binary search."}],"max_tokens":256,"temperature":0,"stream":true}'
```

Native endpoints also include `GET /health`, `GET /v1/models` and `GET /metrics`. Use `http://127.0.0.1:8080/v1` as the OpenAI-compatible base URL and `qwen4-35b-a3b` as the model. Clients requiring a key can use `local` with the default configuration.

### OpenCode

From the project root, set the config for only that invocation. The example targets the installed OpenCode 1.18.33.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.v1.json" opencode -m q4m1/qwen4-35b-a3b
```

For 16K, start the [optional server](#optional-qwen4m1-server) with `--ctx 16384 --metal-mib 6144` and select the [16K OpenCode config](examples/opencode.16k.v1.json). This command keeps npm offline for the client and its child processes, including any npm commands run by the agent. It leaves project configuration and existing permission rules in effect. For tools needing new packages, prepare them ahead of the offline session.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.16k.v1.json" \
  OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_MODELS_FETCH=1 \
  OPENCODE_DISABLE_LSP_DOWNLOAD=1 OPENCODE_DISABLE_DEFAULT_PLUGINS=1 \
  npm_config_offline=true npm_config_audit=false npm_config_fetch_retries=0 \
  opencode -m q4m1/qwen4-35b-a3b
```

For the optional 32K session, start the server with `--ctx 32768` and use [opencode.32k.v1.json](examples/opencode.32k.v1.json) in the same command. The 32K window was exercised via API. The OpenCode fixture was tested at 16K.

The [v1 config](examples/opencode.v1.json) sets a 4,096-token window and 1,024 output tokens. Large repositories, tool schemas and long conversations can exceed the window. If increasing `--ctx`, also update the client limit and recheck memory. The [v2 example](examples/opencode.v2.json) uses `Q4_LOCAL_KEY=local` and has not been run here. No global OpenCode configuration was changed.

### Optional qwen4m1 server

This alternative uses the [pinned qwen4m1 release](docs/alternatives.md#release-verification) with Splash-M1, the RadixArk BF16 DFlash2 sidecar and the same two local target shards. BF16 activations, KV format and adaptive verification can change outputs. The prebuilt binary requires a compatible arm64 macOS version and uses an ad hoc signature. Review the linked checks before use. Setup downloads the pinned release and draft when missing. There is no global installation.

```sh
python3 tools/prepare_peer.py
python3 tools/run_peer.py --memory-profile balanced
```

Start with `python3 tools/run_peer.py --memory-profile balanced --ctx 16384` and the [16K OpenCode configuration](examples/opencode.16k.v1.json). [Two runs](results/dflash/REPORT.md#daily-workload-at-16k) reached 27.40–27.69 output tokens/s including prompt time. A [larger cache](results/dflash/REPORT.md#cache-and-repeatability) at `--ctx 4096 --metal-mib 7168` generated more tokens/s and triggered memory pressure warnings. Leave the extra memory available for macOS and the editor during interactive work. The server uses adaptive verification. For fixed verification blocks use `--verify-rows all`. Neither setting guarantees serial-identical text.

The alternate launcher uses the same port and model alias, an isolated temporary home and a default 6,144 MiB Metal ceiling for Qwen or 8,192 MiB for Inkling. Its memory guard counts the launcher, frontend and engine. It requests idle release under pressure and stops the server on a measured budget violation, sustained swap-outs or less than 512 MiB of host headroom. The limits are sampled and cannot prevent transient peaks. The upstream engine adjusts the expert cache within the Metal budget. `--metal-mib` overrides that budget and reserves at least 1,024 MiB of the process limit for other allocations. Use `Q4_METAL_MIB` or the TOML `metal_mib` entry to set the same ceiling. The native expert-cache options do not apply here.

Use `python3 tools/prepare_peer.py --check-only` to verify the pinned package and draft offline. The launcher uses 256 staging places to avoid a failure in an earlier compact configuration. The [trial history](results/dflash/TRIALS.md) explains why the faster compact runs were superseded.

## Set up a new checkout

Use a native arm64 macOS terminal with a recent Xcode Command Line Tools SDK supporting Metal math modes, CMake 3.24+, Python 3.12+ and curl. The build uses the system Metal compiler at runtime. No Python packages, MLX, CUDA, Homebrew server or cloud inference service are required.

```sh
tools/build.sh
python3 tools/download.py
```

The optional DFlash2 path needs one additional [Q8_0 attention-mixer draft](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/tree/708b723b9230719d50621876677a5f0c99dd85eb/gguf) in the same directory. It is already present on the tested Mac. Run `python3 tools/download.py --draft-only` on a new installation. The launcher verifies its SHA-256 before each speculative start. Both modes run entirely offline after setup.

The build verifies the [llama.cpp b13098 archive](https://github.com/ggml-org/llama.cpp/tree/b13098), reapplies the integration from pristine sources in `.deps` and builds in `build/`. Edit [tools/prepare.py](tools/prepare.py), [src](src) and [kernels](kernels) to change the integration. Run `tools/build.sh` again after changing Metal source. The pinned dependency's [license](docs/llama.cpp.LICENSE) is included.

The downloader verifies both SHA-256 digests, resumes recorded ranges, and keeps a 16 GiB disk reserve. Allow at least 23,396,782,368 bytes for the pair plus that reserve and build space. No additional copy or repacked expert file is needed. Running the downloader again verifies existing files. Use `python3 tools/download.py /path/to/models` and `--model /path/to/models/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` to select another directory. Keep both shards together.

## Memory and performance controls

Choose a profile with `--memory-profile`, `Q4_MEMORY_PROFILE`, or a [TOML file](examples/profiles.toml) selected by `--config` or `Q4_CONFIG`. Process and cache limits also accept `Q4_MEMORY_MIB` and `Q4_CACHE_MIB`. Command-line values have priority, followed by the environment, file and built-in defaults. The limits below round decimal GB down to whole MiB. They include the expert pool. macOS headroom can keep the actual pool well below these ceilings.

| Profile | Process MiB | Expert ceiling MiB | Use |
| --- | ---: | ---: | --- |
| `low` | 7629 | 4096 | Up to 8 GB. Use --memory-mib 6656 to reproduce the earlier cap |
| `balanced` | 9536 | 6976 | Default up to 10 GB |
| `performance` | 11444 | 8884 | Up to 12 GB with ample headroom |
| `maximum` | 12397 | 9837 | Up to 13 GB when needed |
| `automatic` | varies | varies | Choose at startup from free and reclaimable memory, preserving 1 GiB for macOS when possible |

The engine checks memory throughout inference and when idle. Under pressure it drops unpinned cached weights, retaining all routes on SSD. The [design](docs/design.md) covers the guardrails, counters and failure cases.

| Launcher option | Default | Effect |
| --- | ---: | --- |
| `--memory-mib` | 9536 | Total process target for Balanced. The planner reserves space for dense weights, context and runtime before setting the expert limit. |
| `--cache-mib` | 6976 | Upper bound for packed expert slots, included in the total. The active limit changes with available memory. |
| `--reasoning` | off | Use `on` or `auto` to enable the chat template's thinking mode. Benchmarks use `off`. |
| `--ctx` | 4096 | Context tokens, up to 32,768 in this launcher. Allow space for the reply and any tool schema. |
| `--batch` | 32 | Prompt microbatch, from 1 to 128. |
| `--readers` | 6 | Parallel SSD workers, from 1 to 16. |
| `--prefetch` | 8 | Next-route slots to consider, from 0 to 8. Zero disables speculation. All eight selected experts are computed at every evaluated FFN with every setting. |
| `--backend` | metal | Use `cpu` for the slower reference path. |
| `--port` | 8080 | Loopback HTTP port. |
| `--stats` | off | Write cumulative JSON counters prefixed with `q4_stats` to stderr. |
| `--profile` | off | Log one `q4_profile` timing record per synchronized graph evaluation. |
| `--handoff` | on | Encode eligible single-row routed operations in the following Metal encoder. |
| `--quad-mixer` | on | Use four sets of lanes for the narrow Q4_K mixer in Metal decode. |
| `--split-reads` | on | Issue three disjoint ranges of each demand miss independently. |
| `--pipeline` | on | Overlap Metal prompt work and prefetch using up to four rows. |
| `--pair` | on | With Metal handoff, continue into a second graph when all eight selected experts are ready. |
| `--triple` | off | With pairing, allow a third graph after two consecutive complete cache hits. |
| `--fuse-dense` | on | Fuse eligible single-token Metal mixer, residual, gate and recurrent operations. |
| `--compact` | on | Charge each resident expert at its page-rounded packed size. |
| `--project` | on | Decode signed IQ weights and project adjacent expert rows together on Metal. |
| `--tile-dense` | on | Process four output rows together on selected dense single-token projections. |
| `--fuse-shared` | on | With `--fuse-dense`, run the shared expert's two Q8 projections and SwiGLU in one dispatch. |
| `--fuse-norm` | on | With `--fuse-dense`, combine convolution with query/key normalization and combine output normalization with the recurrent gate. |
| `--fuse-down` | on | With `--fuse-dense`, combine the shared Q8 down projection, scalar gate, routed sum and four residual updates. |
| `--overlap` | on | Encode eligible single-row Metal work during outstanding reads and check every read before submitting the command buffer. |
| `--log-routes` | off | Log layer numbers and ordered expert IDs for separate route comparisons. Logging affects timing. |
| `--dflash2` | off | Propose with the Q8 draft and verify with the original target. Requires Metal. |
| `--draft-width` | 5 | Maximum simultaneous proposals. One more row is needed for the anchor. The tested matrix-vector verification path covers widths up to seven. |
| `--verify-mv` | on | Use the target's ordinary matrix-vector reductions for eligible narrow verification batches. |
| `--verify-mode` | optimized | With DFlash2, select the tested Metal kernels and scheduling. Use `classic` for the original verifier. |
| `--queue-depth` | 8 optimized, 4 classic | Maximum prompt or verification rows queued per layer. |
| `--route-plan` | optimized only | Pin hits and enqueue known reads across a narrow batch before waiting. |
| `--verify-dense` | 124 optimized, 0 classic | Pair Q6 and Q8 columns and Q4 mixer columns. Tile four output rows for Q5 vocabulary and Q4 QKV projections. |
| `--batch-project` | off | Experimental expert batching with `on`, `verify` or `handoff`. Leave off for the measured profile. |
| `--share-scratch` | on | Let sequential draft and target Metal graphs reuse temporary storage. |
| `--adaptive-draft` | off | Sample four serial steps, shrink the proposal window if it costs more per committed token, then stop proposing for the request if it remains slow. |
| `--draft-min-prob` | 0 | Stop proposing at a low-confidence candidate. |
| `--group-experts` | off | Experimental reuse of packed expert projections. Slower on this Mac. Use `--verify-groups` for a bitwise check. |
| `--dump-splits` | off | With `--profile`, print the first decode graph's split layout to stderr. |

The options from `--handoff` through `--overlap` accept negative forms such as `--no-pair`. Use `--no-overlap --no-fuse-norm --no-fuse-down` to reproduce the [previous Metal path](results/verified/REPORT.md). On the direct Metal path `moe_compute_s` measures host preparation. Use `--profile` for GPU durations.

For a smaller footprint, try `python3 tools/run.py --memory-mib 6144 --cache-mib 2048`. The memory limit is sampled in user space. macOS controls compression and swap. This engine needs neither a full model mapping nor a swap-backed model cache. It leaves OS settings unchanged. Insufficient headroom, short reads, and failed Metal work cause an error or stop the inference worker. Inference never falls back to a partial route. Use the launcher so the required loader flags and environment are applied together. The upstream loader may log skipped or unused expert and embedding tensors because the SSD engine owns those reads. Layer 40 is the unused draft network.

## Reproduce measurements

On a fresh checkout, collect your own baseline in an empty output directory with `tools/rebench.sh results/verified` before running comparisons that expect the original JSON files. The published Markdown reports describe the original measurements. Keep your own raw data private.

Run one test at a time with the interactive server stopped. The API tests launch their own local process and stop it on exit. Use a fresh output name to retain earlier captures.

Run the original five-workload suite at the original limits, compare it with the previous captures and collect two long profiles. Use a fresh destination for each suite.

```sh
tools/rebench.sh results/retest
python3 tools/compare.py results/verified results/retest >results/retest/comparison.json
python3 tools/bench.py --memory-profile low --no-overlap --no-fuse-norm --no-fuse-down --profile --speed-only --tokens 128 --repeat 1 --out results/retest/control.json
python3 tools/bench.py --memory-profile low --profile --speed-only --tokens 128 --repeat 1 --out results/retest/trace.json
python3 tools/profile_report.py results/retest/control.json results/retest/trace.json
python3 tools/trace_compare.py results/verified/longer.json results/retest/control.json results/retest/trace.json >results/retest/trace-comparison.json
```

Run a matched DFlash2 suite, test rollback with the real feature taps, and exercise the local client. The extended context test is a separate, long-running workload.

```sh
tools/rebench.sh results/spec-retest --dflash2
python3 tools/draft_report.py results/verified results/spec-retest/{default,longer,extended,cpu-6144,demand-6144}.json
Q4_VERIFY_MV=1 build/bin/q4-rollback models/*00001-of-00002.gguf 5 models/*DFlash2*.gguf
build/bin/q4-draft-rollback models/*00001-of-00002.gguf models/*DFlash2*.gguf
python3 tools/profile_sweep.py --out results/new-profiles
python3 tools/profile_sweep.py --accuracy --out results/new-profiles
python3 tools/context_bench.py --dflash2 --practical --out results/workflows.json
python3 tools/context_bench.py --dflash2 --watch-host --workloads --out results/generation.json
python3 tools/peer_bench.py --suite --ctx 16384 --out results/peer-suite.json
python3 tools/workload_report.py --pooled results/peer-suite.json
python3 tools/peer_profiles.py --ctx 16384 --out results/peer-profiles
python3 tools/peer_bench.py --practical --ctx 16384 --out results/peer-api.json
python3 tools/peer_bench.py --suite --ctx 4096 --metal-mib 6144 --out results/peer-4k.json
python3 tools/peer_bench.py --suite --ctx 4096 --metal-mib 7168 --out results/peer-4k-large.json
python3 tools/workload_report.py results/generation.json results/peer-suite.json
python3 tools/check_opencode.py --dflash2 --debug-fixture --out results/opencode-code.json
python3 tools/check_opencode.py --peer --ctx 16384 --metal-mib 6144 --debug-fixture --out results/opencode-peer.json
python3 tools/peer_bench.py --ctx 32768 --context-lengths 2048 4096 8192 16384 32768 --out results/contexts-peer.json
python3 tools/context_bench.py --dflash2 --watch-host --batch 128 --ctx 32768 --context-lengths 2048 4096 8192 16384 32768 --tokens 16 --allow-shorter --out results/contexts.json
python3 tools/context_report.py results/contexts.json results/contexts-peer.json
python3 tools/peer_bench.py --ctx 32768 --source-lengths 2048 4096 8192 16384 32768 --out results/source-review.json
python3 tools/peer_bench.py --ctx 32768 --metal-mib 6912 --source-lengths 2048 4096 8192 16384 32768 --out results/source-review-large.json
python3 tools/source_compare.py results/source-review.json results/source-review-large.json
```

Individual checks can also be run separately.

```sh
ctest --test-dir build --output-on-failure
Q4_TEST_OVERLAP=1 build/bin/q4-parity models/*00001-of-00002.gguf
Q4_TEST_OVERLAP=1 Q4_TEST_CACHE=3584 Q4_PROFILE=1 build/bin/q4-parity models/*00001-of-00002.gguf
Q4_TEST_TRIPLE=1 Q4_TEST_WARM=1 Q4_TEST_OVERLAP=1 Q4_TEST_CACHE=2560 Q4_PROFILE=1 build/bin/q4-parity models/*00001-of-00002.gguf
Q4_PROJECT=1 Q4_READERS=6 build/bin/q4-replay models/*00001-of-00002.gguf
build/bin/q4-ab models/*00001-of-00002.gguf
build/bin/q4-ab models/*00001-of-00002.gguf --project
build/bin/q4-dense models/*00001-of-00002.gguf
build/bin/q4-dense models/*00001-of-00002.gguf --rows
build/bin/q4-dense models/*00001-of-00002.gguf --shared
build/bin/q4-dense models/*00001-of-00002.gguf --finish
build/bin/q4-norm
python3 tools/bench.py --out results/retest.json
python3 tools/bench.py --speed-only --tokens 128 --repeat 1 --out results/retest-long.json
python3 tools/bench.py --speed-only --prefetch 0 --out results/retest-control.json
python3 tools/bench.py --extended --memory-mib 6144 --out results/retest-accuracy.json
python3 tools/check_opencode.py --out results/retest-opencode.json
```

For a separate cache simulation, record every ordered route. Use a fresh filename for the second run to keep the two captures distinct.

```sh
python3 tools/bench.py --memory-profile low --no-overlap --no-fuse-norm --no-fuse-down --profile --log-routes --speed-only --tokens 128 --repeat 1 --out results/ids-before.json
python3 tools/bench.py --memory-profile low --profile --log-routes --speed-only --tokens 128 --repeat 1 --out results/ids-after.json
python3 tools/trace_compare.py results/verified/longer.json results/ids-before.json results/ids-after.json
python3 tools/route_sim.py results/ids-after.log
```

The OpenCode check needs the 1.x CLI. It uses a temporary home directory and one enabled provider. By default it denies tools. `--attach-fixture` sends two generated Python files and checks the diagnosis. `--debug-fixture` allows reading those two files with the OpenCode read tool. It checks a real response through the model. Text generation and function-call formatting are covered. Vision, speculative decoding with MTP, concurrent sessions and sustained long-context coding-agent performance are outside these tests.
