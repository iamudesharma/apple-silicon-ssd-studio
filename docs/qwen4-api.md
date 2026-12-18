# Qwen4 on this Mac and trusted Wi-Fi

This page covers the **Qwen-only fallback**. For all installed models use the [unified API](studio-wifi.md). The `qwen` subcommand serves `qwen4-35b-a3b` independently of Studio. It uses the existing offline Qwen4 IQ2_XXS pair, full Engram table, DFlash2, BF16 KV and SSD streaming. The Wi-Fi and local addresses share the same guarded worker, queue and cancellation handling. No global OpenCode configuration changes are needed.

## 1. Start the API on the Mac

```sh
cd "$HOME/apple-silicon-ssd-studio"
./run.sh qwen --wifi
```

Use `./run.sh qwen` for the Mac only. Start just one instance. The server loads Qwen on the first completion or token-count request. Listing models confirms that the API is listening. The model still needs to pass its launch checks. Leave this terminal open. Control-C stops the server and releases the worker.

The launcher prints the current Wi-Fi base URL. On another network, stop it and restart only when you trust that network. The Wi-Fi listener requires a private IPv4 address and accepts clients on that same subnet. If Wi-Fi detection or binding fails, the launcher exits. No public listener or router forwarding is configured.

## 2. OpenCode on the Mac

Open a second terminal in the repository you want OpenCode to work in.

```sh
"$HOME/apple-silicon-ssd-studio/run.sh" opencode
```

This selects [the Qwen-only OpenCode 1.x configuration](../examples/opencode.qwen4-mac.json) for that command and keeps the current project directory. To set the config directly, use the equivalent command below.

```sh
OPENCODE_CONFIG="$HOME/apple-silicon-ssd-studio/examples/opencode.qwen4-mac.json" \
  opencode --model qwen4mac/qwen4-35b-a3b
```

## 3. Connect a phone or another computer

Use a native client with a custom OpenAI-compatible **Chat Completions** provider and support for an HTTP base URL. Copy the key on the Mac after starting Wi-Fi mode.

```sh
cd "$HOME/apple-silicon-ssd-studio"
./run.sh key | pbcopy
```

Use `./run.sh key` to display it instead. The first Wi-Fi launch generates the secret and stores it at `~/.config/qwen4-m1/wifi.key` with mode 0600. It remains the same across restarts. Keep it private. If you need a replacement, stop the server, move the key file to a private backup location and start Wi-Fi mode again.

| Client field | This Mac | Phone or other computer |
|---|---|---|
| Base URL | `http://127.0.0.1:8080/v1` | Exact Wi-Fi URL printed at startup, such as `http://192.168.1.25:8080/v1` |
| API key | `local` placeholder | The generated key, without a `Bearer ` prefix in the client's key field |
| Model ID | `qwen4-35b-a3b` | `qwen4-35b-a3b` |
| Protocol | Chat Completions, streaming available | Same |
| Context and maximum reply | 204,800 total, 4,096 reply in OpenCode | Set the same limits if supported |

For OpenCode on another computer, copy just the JSON configuration, set `baseURL` to the Mac's printed Wi-Fi URL and set `apiKey` to `"{env:QWEN4_WIFI_KEY}"`. Supply the key through that client's environment and point `OPENCODE_CONFIG` at its copy. Do not commit the actual key.

**Wi-Fi mode uses unencrypted HTTP.** Both prompts and the bearer key travel over the network. Use it only on trusted private Wi-Fi. Do not forward port 8080 to the internet. If the client cannot connect, check that the Mac is awake, the devices can reach each other, the URL still matches the Mac's IP, and macOS allows incoming connections for this server. Browser apps needing cross-origin access and clients requiring HTTPS are outside this setup.

## API examples

The first command lists the available model on the Mac. The second starts a streaming request. For a remote request, use the printed Wi-Fi URL and include `Authorization: Bearer YOUR_KEY` on every call.

```sh
curl --noproxy '*' http://127.0.0.1:8080/v1/models

curl --noproxy '*' -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python function to remove duplicates."}],"max_tokens":512,"stream":true}'
```

Use `GET /v1/models` and `POST /v1/chat/completions`. A provider that asks for a full endpoint needs `/v1/chat/completions` exactly once. The local extension `POST /v1/chat/completions/count_tokens` is also available. `/status` and `/health` are Mac-only. The endpoint does not implement the OpenAI Responses API.

## Context and resource limits

The existing [long-context setup](switching.md#long-context-settings) allows 204,800 positions including system instructions, tool schemas, history and output. A 131,072-token input fits with space for a reply. OpenCode's automatic compaction and pruning are disabled here. Keep the full conversation within the limit. Reuse the same worker and stable prompt prefix. Persistent disk checkpoints are off.

Balanced keeps the 10 GB process limit, 7,680 MiB Metal budget and an 8 GiB temporary SSD quota. Launch requires normal pressure, at least 8,960 MiB of reclaimable memory and 24 GiB of available disk. A busy Mac can refuse a request or stop a long prefill even after startup. [Previous 131K direct input](../results/prefix/REPORT.md) took almost eight minutes to first token. The [latest attempts](../results/hardware-v1-1217/REPORT.md) hit compression guards. Use a long client timeout. The provided OpenCode configuration allows one hour per request.
