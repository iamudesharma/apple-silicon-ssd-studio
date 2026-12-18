# All models on this Mac and trusted Wi-Fi

## Start once

Save any Studio results you want to keep and stop the old launcher with Control-C. A running Python process keeps its original listeners until it restarts. In Terminal on the prepared Mac, run

```sh
cd "$HOME/apple-silicon-ssd-studio"
./run.sh
```

Use one launcher at a time. The server starts immediately. The first request selects the model, so there is no separate load command. Both addresses use the same guarded model switch, bounded queue and media jobs. A switch releases the previous worker before loading another large model.

| Command | Behavior |
|---|---|
| `./run.sh` | Unified API and Studio, Qwen4 204,800 positions, Inkling 16,384 |
| `./studio.sh` | Same API and Studio, 16,384 positions each |
| Append `--local` | Serve this Mac only, without checking Wi-Fi or creating a key |
| Append `--wifi` | Require private Wi-Fi or exit |
| Append `--port 8090` | Use another port on both addresses |
| `./run.sh key` | Print the existing private Wi-Fi key without starting another server |
| `./run.sh qwen` | Original [coding-only fallback](qwen4-api.md), Mac only unless you add `--wifi` |

The two unified launchers enable Wi-Fi automatically at startup if the Mac has a private IPv4 Wi-Fi address. Otherwise the console reports Mac-only mode. Restart after switching networks or changing IP address. An invalid key or occupied port stops startup. The service does not forward ports or change the firewall.

**Use trusted Wi-Fi only.** This setup uses HTTP. Anyone able to intercept that traffic can read prompts, results and credentials. See [HTTP authentication security](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/Authentication#security_of_basic_authentication). Use `--local` on public or shared networks. Keep the Mac awake. Only devices on the Mac's Wi-Fi subnet with the key can connect remotely. The key is shared by clients. Give it only to people you trust to use the same instance and job results.

## Connect

On the Mac, the API base URL is `http://127.0.0.1:8080/v1`. Use `local` if your client requires an API key. The local Studio UI is at [http://127.0.0.1:8080/](http://127.0.0.1:8080/).

For another device, use the exact Wi-Fi IP address and port printed in Terminal. The examples below use `192.168.1.25`. Copy the key on the Mac using a second terminal in the project directory.

```sh
./run.sh key | pbcopy
```

| Client | Settings |
|---|---|
| OpenAI-compatible chat client | Choose Chat Completions, base URL `http://192.168.1.25:8080/v1`, paste the key in the API key field, choose `qwen4-35b-a3b` or `inkling-2-mini` |
| Browser on a phone or computer | Visit `http://192.168.1.25:8080/`, sign in as `studio` with the key as password. Studio is the media UI. |
| HTTP client | Set `Authorization: Bearer <key>` on every request, including polling, downloads and cancellation. Send JSON with Content-Length. |

The first Wi-Fi launch creates `~/.config/qwen4-m1/wifi.key` with mode 0600. Keep the key out of URLs, repositories and command history. To rotate it, stop Studio, move the file to a private backup location and restart. The Mac-only `/status` and `/health` endpoints are unavailable remotely. Cross-origin browser requests are rejected. Use the served UI or a native HTTP client.

## Direct API calls

In Bash on the other computer, set the printed base URL and paste the key at the hidden prompt. On the Mac you can instead use `STUDIO_BASE_URL=http://127.0.0.1:8080/v1` and `QWEN4_WIFI_KEY=local`.

```bash
export STUDIO_BASE_URL=http://192.168.1.25:8080/v1
read -r -s -p 'Studio key: ' QWEN4_WIFI_KEY
echo
export QWEN4_WIFI_KEY

studio_request() {
  printf 'Authorization: Bearer %s\n' "$QWEN4_WIFI_KEY" |
    curl --noproxy '*' -sS -H @- -H 'Content-Type: application/json' "$@"
}

studio_request "$STUDIO_BASE_URL/models"
studio_request -N "$STUDIO_BASE_URL/chat/completions" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python binary search."}],"max_tokens":256,"stream":true}'
```

Change the chat model ID to `inkling-2-mini` to switch. GET `/v1/models` includes each backend's capabilities and exact POST endpoints. Model discovery is cheap. Successful inference still depends on installed weights and free resources.

| Model ID | POST routes |
|---|---|
| `qwen4-35b-a3b` | `/v1/chat/completions`, `/v1/chat/completions/count_tokens`, `/v1/svg/generations`, `/v1/svg/edits` |
| `inkling-2-mini` | `/v1/chat/completions`, `/v1/chat/completions/count_tokens` |
| `wan2.1-1.3b` | `/v1/videos/generations` |
| `nexora-vector-4bit` | `/v1/svg/generations` |
| `vtracer`, `anionex-q8-ssd` | `/v1/svg/vectorize` |
| `resvg` | `/v1/svg/preview` |

Chat supports OpenAI-compatible streaming and tool calls. Media uses Studio's asynchronous JSON API. Choose one example below. A successful submission returns HTTP 202 and an `id`. The SVG and video routes accept a `profile` of `low`, `balanced`, `performance` or `automatic`, with the existing 5–8 GB limits.

```bash
studio_request "$STUDIO_BASE_URL/svg/generations" \
  -d '{"model":"nexora-vector-4bit","prompt":"A simple yellow sun icon","profile":"performance"}'

studio_request "$STUDIO_BASE_URL/videos/generations" \
  -d '{"model":"wan2.1-1.3b","prompt":"A red sailboat glides across a lake.","width":320,"height":192,"frames":9,"steps":12,"fps":8,"seed":42,"profile":"balanced"}'

# For a local PNG on the client, use VTracer or change the model to anionex-q8-ssd.
python3 - logo.png <<'PY'
import base64, json, os, pathlib, sys, urllib.request
data='data:image/png;base64,'+base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()
payload=dict(model='vtracer',image=data,profile='performance')
req=urllib.request.Request(os.environ['STUDIO_BASE_URL']+'/svg/vectorize',
    json.dumps(payload).encode(), {'Content-Type':'application/json',
    'Authorization':'Bearer '+os.environ['QWEN4_WIFI_KEY']})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req) as response:
    print(json.load(response))
PY

id=PASTE_JOB_ID
studio_request "$STUDIO_BASE_URL/jobs/$id"
# When completed, download the corresponding format advertised in files.
studio_request "$STUDIO_BASE_URL/jobs/$id/result?format=svg" -o artwork.svg
studio_request "$STUDIO_BASE_URL/jobs/$id/result?format=mp4" -o clip.mp4
# To stop a queued or running job instead, use
studio_request -X POST "$STUDIO_BASE_URL/jobs/$id/cancel"
```

See the [Studio API guide](media.md) for request options and output validation. Anionex is detected when installed and must be selected explicitly per request. VTracer remains the default. Save outputs before stopping the server. Job files belong to that server session.

## OpenCode 1.x

Copy [opencode.wifi.json](../examples/opencode.wifi.json) to the client. Use the same two environment variables from the Bash example. In the directory containing the copied JSON, run

```bash
export OPENCODE_CONFIG="$PWD/opencode.wifi.json"
opencode --model q4m1/qwen4-35b-a3b
# Or choose this model
opencode --model q4m1/inkling-2-mini
```

The example targets the `./run.sh` context limits. When using `./studio.sh`, change the Qwen context in the copy to 16384. On the Mac, [opencode.long.v1.json](../examples/opencode.long.v1.json) matches `./run.sh`, and [opencode.dual.v1.json](../examples/opencode.dual.v1.json) matches `./studio.sh`.

## Troubleshooting

- **Port busy** means a previous server may still be running. Save results and stop it in its terminal. The new launcher does not kill other processes.
- **Connection refused or timed out** means to check the current Wi-Fi URL, Mac sleep, macOS inbound permissions and guest-network client isolation. Use the printed IP, including the port. Avoid proxying these requests.
- **401 or 403** means to check the key, exact host, subnet and browser origin. A remote device cannot use `local`.
- **503 or a failed job** can reflect memory pressure, swap activity, missing files or a busy worker. Read the returned error and the server terminal. Free memory before retrying. Qwen's long configuration needs at least 8,960 MiB of startup headroom. The 16K settings require 6,656 MiB for Qwen and 7,424 MiB for Inkling. Guards stay active in both modes.
