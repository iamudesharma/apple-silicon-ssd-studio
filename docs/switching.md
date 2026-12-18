# Switching local models on M1 Pro

## Start the prepared workspace

From the repository root run one instance. The first chat request loads its model. Listing the models is cheap.

```sh
python3 tools/switch.py --memory-profile balanced
```

Use a second terminal for OpenCode 1.x. The config applies to this invocation. Change the model through the model picker or start a separate invocation with the other alias.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/qwen4-35b-a3b
OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/inkling-2-mini
```

Inkling sometimes spends a short reply entirely on reasoning. For answer-only requests, use `python3 tools/switch.py --inkling-thinking-budget 0`. The normal switch leaves reasoning available.

The provider is local. Inference needs no network or API key. Network access by tools, plugins or the OpenCode client is controlled separately. These checks exercise the OpenAI chat interface directly.

```sh
curl --noproxy '*' http://127.0.0.1:8080/v1/models
curl --noproxy '*' -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Reply with only OK"}],"stream":true,"max_tokens":24,"thinking_token_budget":0,"temperature":0}'
curl --noproxy '*' http://127.0.0.1:8080/status
```

The switch checks the worker PID, instance, alias, window and expert stores. It relays ordinary and streaming chat completions, tool definitions, tool results and supported structured output settings. It also accepts POST to `/v1/chat/completions/count_tokens`. Include the full conversation in each call. Switching drains the previous worker before starting another with a private temporary home. Disconnect to cancel. Stop the switch with Control-C and let it finish writing checkpoints. Use the single-model server for detailed Splash diagnostics.

One generation runs at a time. Up to eight submissions including the active request can occupy the queue. Excess submissions receive 429. After a worker exit or a detected long sleep, the next submission starts a fresh worker. A broken stream without the final `data: [DONE]` event is incomplete. Check the workspace and tool results before resubmitting an interrupted edit.

## Incremental terminal output

The standard OpenCode 1.18.33 `run` command can hold stdout until generation ends. To stream text in a terminal, leave the local server running and use the following in a second terminal.

```sh
python3 -B tools/opencode_stream.py --model qwen4 'Explain a Python generator in one sentence.' 'Give a two-line example.'
python3 -B tools/opencode_stream.py --model inkling --fixture
```

Each invocation starts a private OpenCode 1.x session and subscribes to its event stream before submission. Prompts in one command share that session. The helper flushes visible assistant text, checks it against the completed messages and omits reasoning and tool arguments. It runs in a temporary workspace with tools denied. The optional fixture allows reading two temporary files and editing one, then runs an isolated, syntax-checked test. Use the interactive OpenCode configuration above for work in your repository. The helper leaves the installed CLI and global configuration unchanged. Use `--out NEW.json` to record timings and answers. Treat the capture as private.

## Persistent prefixes

For a project whose prompts may be stored on the internal SSD, run this instead of the default switch.

```sh
python3 -B tools/switch.py --memory-profile balanced --inkling-thinking-budget 0 \
  --project billing --persistent-cache --disk-gib 8
```

The cache contains recoverable token IDs and model state. Keep it out of shared storage and backups. Its default path is `.deps/research/prefix-cache`. An explicit `--cache-dir` must be an empty dedicated directory or a previous private cache owned by you, with mode 0700. Use its real path. The parent must exist. Omit persistence to keep conversation state temporary. A separate private `.deps/research/peer-metadata` directory holds model preparation data and links to the local weights. It contains no conversation history.

The project defaults to the directory where the switch started. Set the same project on restart. Clients can send a distinct `X-Q4-Project` header per workspace and a stable `cache_salt` per conversation. The switch hashes those values with the startup project, model and runtime settings. This separates cooperative clients. Other local programs with access to the endpoint can choose the same labels. The dedicated single-model endpoint has no switch namespace, so its clients must manage their own salts. Reasoning and verification settings can change results, including at temperature zero. Use `--verify-rows all` to compare fixed verification blocks.

The runtime only restores matching token prefixes and compatible checkpoints. It may fall back to a shorter prefix or recompute after changes, eviction or integrity errors. Keep the full transcript externally. Check `/status` for the last worker check, including `disk.persistent`, `disk.taken_back` and `disk.damage`. Use `usage.prompt_tokens_details.cached_tokens` for actual reuse. The pinned backend reclaims idle namespaces after 14 days and can evict sooner to meet the shared quota. Reserve at least the quota plus 16 GiB of free disk. For manual cleanup, stop the server and remove only its dedicated prefix directory. See the [stability report](../results/stability/REPORT.md) for the current validation boundary.

Inkling can reason at effort `none`. With a short output cap it may finish without any visible answer. Use `thinking_token_budget: 0` on individual requests. To reproduce the short-answer OpenCode setting, launch the switch with `--inkling-thinking-budget 0` or use `--thinking-budget 0` on a dedicated Inkling server. Leave room for reasoning if you want it. The default imposes no separate thinking cap.

## One model without switching

Run only one command at a time. A shared lock protects the two guarded launchers. Stop any independently launched server or native benchmark before testing another model.

```sh
python3 tools/run_peer.py --model qwen4 --ctx 16384
python3 tools/run_peer.py --model inkling --ctx 16384
```

| Setting | Qwen4 | Inkling 2 Mini |
|---|---|---|
| Alias | `qwen4-35b-a3b` | `inkling-2-mini` |
| GGUF | Two original UD-IQ2_XXS shards | Original UD-IQ2_XXS in Downloads |
| Expert store | 40 × 256, top 8 | 24 × 128, top 8, looped layers |
| Embeddings | Full IQ4_NL Engram, SSD row cache | Inkling model layout |
| Draft | RadixArk Qwen4 DFlash2 | incoai Inkling DFlash2 |
| Default Metal ceiling | 6144 MiB | 8192 MiB |
| Active attention state | BF16, optional SSD spill | Resident BF16, explicit INT8 option |

Balanced targets 10 decimal GB including the frontend and server. Performance allows 12 GB. Maximum allows up to 13 GB and should only run with sufficient headroom. These are upper limits. The default Metal budgets stay lower to leave room for the editor and other processes. Automatic selects a profile at startup. Low memory and Automatic when it chooses Low can fail Inkling's minimum allocation. The backend reports what fits. It never prunes experts or changes the KV format to fit. Watch host pressure and avoid increasing the ceiling when the machine is busy.

The 16K launch checks require normal host pressure and at least 6,656 MiB reclaimable for Qwen or 7,424 MiB for stock Inkling. After file verification the launcher waits up to 15 seconds for two acceptable readings. HTTP 503 on startup can mean a memory refusal. Check the server terminal. For a smaller Qwen-only session, stop the switch and run `python3 -B tools/run.py --dflash2 --ctx 8192 --memory-mib 4096 --cache-mib 640`. Use `--ctx 8192` with the streaming helper. The native server has no persistent cache or project namespaces. Use `--no-cache-prompt` for independent prompts. It accepts `reasoning_effort` values `none`, `off`, `low`, `high` and `xhigh`. Avoid contradictory template overrides.

## Long-context settings

The default switch and the example client allow 16,384 tokens per model including system and tool inputs, history and output. A larger cache window can reduce expert residency. Two-bit weights do not set KV precision. For Qwen, a window above 32,768 enables an 8 GiB temporary SSD quota by default. The launcher checks for 16 GiB of disk headroom in addition to the quota before launch. The backend chooses when to spill. Use `--disk-gib 0` to disable it. Inkling cannot spill active KV. The paired launcher accepts different per-model limits. The following requests a long Qwen window and the standard Inkling window.

```sh
python3 tools/switch.py --qwen4-ctx 204800 --qwen4-metal-mib 7680 --inkling-ctx 16384
```

In the second terminal, the [long-context config](../examples/opencode.long.v1.json) matches these settings, with 2,048 tokens reserved for Qwen output. It disables automatic compaction and pruning and allows an hour per request. Start a fresh session before its total input plus reply would exceed the window. The full input includes tool definitions, system instructions and history.

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.long.v1.json" opencode --model q4m1/qwen4-35b-a3b
```

Keep the same worker and put stable repository context first. Append changes at the end. Switching models or restarting discards in-memory KV. Only previously persisted, compatible prefixes can survive. Restoring a long prefix still requires SSD reads and processing the last few tokens of the previous prompt.

The standard launcher limits Qwen to 204,800 total positions, stock Inkling BF16 to 16,384, and stock Inkling with explicit INT8 KV to 66,560. The hash-pinned smaller Inkling build below supports a tested window of 135,168 with INT8 KV. Reserve reply space within each window. A larger research window requires `--allow-untested-context` on the dedicated launcher or benchmark. It does not relax process, disk or host protections. Inkling at 200K remains unqualified.

Set the matching model's `limit.context` in a local copy of the example client config to use a different window. Context includes output tokens. An advertised window alone says nothing about completing a long request. Check the [actual-input tests](../results/dual/REPORT.md) before selecting a large setting. The native llama.cpp launcher stays Qwen-only with its existing 32K limit and serial fallback.

## Reproduce the offline checks

Prepare the target files separately. Keep Inkling at `~/Downloads/Inkling-2-Mini-UD-IQ2_XXS.gguf`. The dedicated Inkling launcher also accepts `--inkling-file PATH`. Verify original files and staged software without a download.

```sh
python3 tools/prepare_peer.py --check-only --model qwen4 --verify-target
python3 tools/prepare_peer.py --check-only --model inkling --verify-target
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 tools/switch_check.py --out results/retest-dual/switch.json
```

For a new machine, run `tools/prepare_peer.py` with Python 3.12+ once per model without `--check-only` to stage the pinned runtime and its drafts. It leaves the main GGUFs in place. The [Inkling target](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) and [Inkling draft](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) have independent hashes. See [release verification](alternatives.md#release-verification) for the runtime and Qwen draft. The original model and software licenses still apply.

## Optional Inkling prefill build

The stock worker remains the default. The separate build reduces Inkling's prefill group and pins its expert cache at the full staging floor. It uses the existing local GGUF and the Inkling draft. The [device report](../results/dual/REPORT.md#smaller-inkling-prefill-groups) compares INT8 KV with the same choice on the stock worker. It does not establish equivalence to BF16 KV. The large-input tests used an idle machine and no other model service.

This build requires the [pinned source tree](https://github.com/semsturgut/qwen4m1/tree/c21e1663c9a51c0ae3fc770c61645f47c4341eeb) in `.deps/research/qwen4m1`, the verified release archives and Command Line Tools with the macOS 27.0 SDK. All are already staged here. To reproduce the build on a compatible host run the following, recording the printed binary SHA-256. The builder never replaces the stock server. If the trial already exists it validates that directory.

```sh
python3 -B tools/prepare_inkling_trial.py --check-inputs
python3 -B tools/prepare_inkling_trial.py --build --jobs 2
```

The hash below pins the binary built here. On another host substitute the digest from your own verified build. Stop other local inference workers first.

```sh
TRIAL_SHA=98ce2bda9e89485c2e0e3113dffa81d2d66d65ae09ca771b94daefc67d1c0f62
python3 -B tools/prepare_inkling_trial.py --check-only --expected-sha256 "$TRIAL_SHA"
python3 tools/switch.py --memory-profile performance --inkling-trial-sha256 "$TRIAL_SHA" --inkling-kv-format int8 --inkling-ctx 135168 --inkling-metal-mib 8704
```

Set the Inkling model's client context to 135168 in a local copy of the dual config and leave space for system instructions, tool calls and output. This switch setting keeps Qwen at 16K. Direct tests used the guarded Inkling worker. The switch forwards the trial options only for Inkling. In addition to the usual process and sustained-swap checks, the trial shuts down below 768 MiB of host headroom or above 384 MiB of cumulative host swap-outs. These counters include other applications. Omit the trial flags and restart with the normal 16K command to restore the original setup.
