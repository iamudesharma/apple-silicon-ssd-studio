# Local Studio on Apple Silicon

Local Studio combines the existing Qwen4 and Inkling 2 Mini chat endpoints with Wan video, editable SVG, raster tracing and static previews. It runs on this Mac. The [hardware report and examples](../results/media/REPORT.md) distinguish measured results, reference measurements and limits. See [video selection](media-video-research.md) and [SVG selection](media-svg-research.md) for model provenance and licenses.

## Start on the prepared Mac

```sh
cd "$HOME/apple-silicon-ssd-studio"
./studio.sh
```

Open [http://127.0.0.1:8080/](http://127.0.0.1:8080/) in a browser. Pick a task, describe it or drop an image, choose a profile, and start the job. Download results you want to keep. Control-C stops the server, retires workers and removes the session directory. Use only one launcher. Both `./studio.sh` and `./run.sh` also enable authenticated access when a private Wi-Fi address is available. See [Wi-Fi clients and API examples](studio-wifi.md). Use `--local` on untrusted networks. No external assets or inference services are needed.

Studio detects the installed Anionex model. Set `STUDIO_ANIONEX=0` to hide it or `STUDIO_ANIONEX=1` to require its installation checks to succeed at startup.

Choose **Image to SVG → Anionex Q8 · SSD → Performance** to use the tested 8 GB profile. Drop a still image and click **Vectorize image**. VTracer remains the default, including when the extra model is enabled. Anionex can produce useful named groups, but takes considerably longer and may flatten transparency or outline lettering. Apply edit instructions after conversion. See the [same-logo comparison and streaming measurements](../results/media/arrow/STREAMING.md) and [one-time installation for a new checkout](../results/media/arrow/README.md#reproduction). The opt-in requires the pinned local runner, interpreter and weights, and never downloads them at startup.

The browser starts video at the [tested short clip](../results/media/wan-shore/video.mp4) settings of 320 × 192, nine frames at 8 fps, 12 steps, seed 42, guidance 5 and projection streaming on. These settings worked under Low. The browser initially selects Automatic. More steps and frames did not consistently improve the image on this model. For a longer clip, compare the [17-frame example](../results/media/wan-sunset/video.mp4) before choosing settings.

For a [moving sailboat](../results/media/motion-prompt/video.mp4), choose **Text to video → Load sailboat preset**. This fills the prompt and video settings, enables projection streaming, tiled decoding and original PNG export, and keeps your selected memory profile. Choose **Balanced** to reproduce the 6 GB benchmark. Press **Generate video** to start. **Reset** restores the small defaults. See the [512×320 motion comparison](../results/media/MOTION.md) for measured travel, camera drift and a command-line replay.

For OpenCode in another terminal, from the same repository, run

```sh
OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json" opencode --model q4m1/qwen4-35b-a3b
```

The other chat ID is `inkling-2-mini`. Both default to 16,384 positions. The API base is `http://127.0.0.1:8080/v1`. Use `local` if a client requires a key. The media routes are separate HTTP extensions. An ordinary chat client will not automatically create a video. The launcher accepts the [existing switch options](switching.md), for example `./studio.sh serve --port 8090 --memory-profile balanced`. Adjust the client URL when changing the port. The CLI memory profile applies to chat. Each media request has its own independent limit.

## Install on another checkout

Use a native ARM64 shell with Xcode command-line tools, Python 3, Git, curl and uv. First follow the [existing build guide](../README.md) for the native Qwen Metal server, original GGUF pair, DFlash2 draft and [dual chat workers](switching.md). No model files are distributed with this code. Tracing and previews can work without a loaded language model. The media environment is separate from native builds and existing Python installations.

```sh
df -h .
./studio.sh install
./studio.sh install-video
# Optional specialist comparison
./studio.sh install-nexora
```

The installer creates `.deps/media-env` with Python 3.12 and pinned wheels. It checks out the Shuttrr revision under `.deps/media-research`. Model artifacts come from pinned manifests, including the tokenizer and local notices. Wan needs 7,884,673,851 bytes, optional Nexora 2,274,526,131 bytes, plus environment, source files, scratch space, output and installer caches. Model downloads resume by checked ranges and verify SHA-256 for LFS weights and Git object IDs for small files. Repeat the same install subcommand if a download is interrupted. The guard reserves 16 GiB on the workspace SSD. Keep **24 GiB free after installation** for the existing Qwen 204,800-position chat launcher with its 8 GiB cache quota. Check disk space before installing. The installation guard alone does not reserve that additional quota.

No network is needed for generation after setup. For a full offline recheck of the checkpoint digests, use

```sh
python3 -B tools/media_download.py --verify
python3 -B tools/media_download.py --verify --nexora
```

The second check applies only to the optional model. Launch checks file presence, sizes, architecture and tensor spans. It avoids an extra full read of the checkpoint on every request. Recheck hashes after copying models, after storage errors or if results become suspect.

## API examples

```sh
api=http://127.0.0.1:8080/v1
curl -fsS "$api/models"
curl -fsS "$api/svg/generations" -H 'Content-Type: application/json' \
  -d '{"prompt":"A flat icon of a golden sun over two teal mountains. Name the layers.","width":512,"height":512,"transparent":true,"palette":["#ffbe42","#137e83"],"profile":"low"}'
curl -fsS "$api/videos/generations" -H 'Content-Type: application/json' \
  -d '{"prompt":"A single bright orange sailboat with one triangular orange sail glides slowly across a sparkling turquoise alpine lake. Soft ripples trail behind the boat. Distant pine-covered mountain peaks, golden evening sunlight. Wide cinematic landscape shot, steady camera.","width":320,"height":192,"frames":9,"steps":12,"fps":8,"seed":42,"guidance":5,"profile":"low","stream_projections":true,"export_frames":true}'
```

A successful submission returns HTTP 202 and a job ID. Use that ID below. Poll until `status` is `completed`, `failed` or `cancelled`. The result links are also supplied in `files`. Use the format appropriate to that job.

```sh
id=PASTE_JOB_ID
curl -fsS "$api/jobs/$id"
curl -fsS "$api/jobs/$id/result?format=mp4" -o clip.mp4
curl -fsS "$api/jobs/$id/result?format=frames" -o frames.zip
curl -fsS "$api/jobs/$id/result?format=svg" -o drawing.svg
curl -fsS "$api/jobs/$id/result?format=png" -o preview.png
# To stop a queued or running job
curl -fsS -X POST "$api/jobs/$id/cancel"
```

Trace an image and optionally edit it with an instruction. The input field is a base64 **upload**. The output contains ordinary SVG geometry.

```sh
python3 - results/media/sun-qwen-quiet/art.png <<'PY'
import base64, json, mimetypes, pathlib, sys, urllib.request
path = pathlib.Path(sys.argv[1])
image = 'data:' + mimetypes.guess_type(path)[0] + ';base64,' + base64.b64encode(path.read_bytes()).decode()
body = dict(image=image, prompt='Convert this icon into a monochrome design', profile='low')
req = urllib.request.Request('http://127.0.0.1:8080/v1/svg/vectorize',
                             json.dumps(body).encode(), {'Content-Type': 'application/json'})
with urllib.request.urlopen(req) as response:
    print(json.load(response))
PY
```

| Route | Request details |
|---|---|
| `GET /v1/models` | Chat and media model IDs and capabilities. A listed optional adapter still needs its local files. |
| `POST /v1/svg/generations` | `prompt`, optional `style`, `width`, `height`, `transparent`, `palette`. Auto selects native `qwen4-35b-a3b`. Optional `nexora-vector-4bit` is text-only. |
| `POST /v1/svg/vectorize` | `image` data URL for one PNG, JPEG, WebP or BMP. Default `vtracer` accepts optional `prompt`, `simplify`, `monochrome`, `remove_background`, `palette`, `style` and dimensions. For the opt-in adapter use `body = dict(image=image, model='anionex-q8-ssd', profile='performance')` in the example above. Only output dimensions are optional for that model beyond image and profile. |
| `POST /v1/svg/edits` | `svg` source, `prompt` and optional dimensions, `palette`, `monochrome`, `transparent` or `simplify`. Exact color mapping preserves path coordinates. Complex requests use native Qwen. |
| `POST /v1/svg/preview` | `svg` source. Returns rebuilt static SVG and a raster preview through `resvg`. |
| `POST /v1/videos/generations` | `wan2.1-1.3b`. API defaults match the browser geometry and sampling settings above, with projection reads enabled, Balanced memory, no tiling and no ZIP. Set `negative_prompt` for your own text or omit it to use the checkpoint default. The optional positive number `sample_shift` (Advanced → Shift) changes the UniPC noise schedule and defaults to 5. A higher shift does not guarantee more motion. Use the smaller explicit example first. |
| `GET /v1/jobs/{id}` | Status, progress, stage, elapsed seconds, error, files and final metrics. ETA uses a previous completed video with matching shape, steps, guidance batching and export settings. Without a relevant measurement it stays null. |
| `GET /v1/jobs/{id}/result` | `format=svg`, `png`, `mp4` or `frames` as applicable. Supports a single explicit byte range. |
| `POST /v1/jobs/{id}/cancel` | Cancels only that job. Closing a tab does not cancel an asynchronous job. |

Use `model: "auto"` or omit the key to select by route. Palette entries accept #RGB and #RRGGBB. With generation, colors and styles are instructions to a model. Validate their appearance. A traced logo gets groups of adjacent paints, not semantic recognition of individual objects. A complex edit runs after tracing has finished and its pixel buffers have been released. There is no vision-language model hidden behind the tracer. Keep highly textured inputs simple. Text, transparency and fine edges can be approximate. Background removal expects a uniform connected background at the corners.

## Safety and resource model

For a smaller text encoder working set, keep **Stream text projections** enabled in advanced video settings or pass `"stream_projections":true`. This reads each packed matrix on demand with one asynchronous lookahead. With guidance active, it reads the matrices twice, once per prompt. Setting it to false reads the full packed block once. The setting leaves the requested geometry, sampling and FP32 products unchanged. It has no effect on VAE memory.

- Media budgets are in decimal GB. `low` is 5, `balanced` is 6, `performance` is 8 and `automatic` uses available memory minus 1 GiB clamped to 5–8 GB. The API default is Balanced. The browser exposes all four choices. A budget is a ceiling, not an allocation target. Native SVG generation limits the Qwen process and its cache inside that envelope. Long prompts can still be refused.
- The single consumer shares the coding router's reservation, sleep generation and worker lock. It retires the prior chat worker before launching a media process. That discards its live prefix cache. Explicit persistent chat prefixes are managed by the existing switch. A new chat request loads its own worker on demand. The media process and its subprocesses run in a private group with a parent watchdog. Cancellation, failure and shutdown reap the group before another model gets access. Independent standalone native binaries started manually outside the manager are outside this contract.
- The host monitor samples the supervisor and worker tree about every 45 ms plus collection cost. It checks aggregate physical footprint and RSS separately, child lifetime highs and a 64 MiB margin. MLX allocation limits and stage estimates provide earlier checks. Pressure, compressor growth, free SSD space and system swap-out activity can stop a job. Unified Metal allocations overlap the process footprint and are reported separately. A sampled watchdog cannot prove that sub-sample spikes are impossible. The OS can already have swap in use before a run. The guard watches **new** swap-outs and rejects the job on growth.
- Video accepts multiples of 16 pixels and `4n+1` frames. Select aspect ratio through width and height. The umT5 limit is 512 tokens per prompt including EOS. Guidance 1 disables the negative branch. Use `vae_tile: true` explicitly for 256-pixel spatial tiles with 64-pixel overlaps. Tiling can change edges. The ordinary decoder uses causal temporal chunks. No automatic downscaling or frame dropping. If a request is refused, try 320×192 and nine frames, a quieter Mac, or request tiling. The updated M1 Pro admission calculation rejects untiled 512×320 even at 8 GB. The [512 × 320 sample](../results/media/wan-tiled/video.mp4) used explicit tiling. Longer or larger requests still need individual qualification. Wan 2.1 T2V here does not accept image conditioning.
- The new reader issues indexed positional reads with Darwin uncached I/O and read-ahead hints disabled. One background reader prefetches the next block. The worker materializes MLX arrays and retires them at a synchronization boundary. There is no promise of zero-copy conversion. No mapping, whole-checkpoint conversion, background model download or remote inference is needed. See [stream reader](../tools/media_stream.py), [Wan stages](../tools/media_wan.py) and [Nexora decoder](../tools/media_nexora.py).
- Both listeners check Host and Origin and share a single upload slot. Media JSON requests have a 32 MiB limit. The service accepts up to 12 million source pixels, 8 MiB SVG and 16,777,216 preview pixels with additional render complexity checks. Unsafe documents fail. A sandboxed static subset is rebuilt, with no scripts, images, external links, stylesheets, events or DTDs. The browser uses a raster preview and edits text without injecting generated markup into the page.
- Session downloads live in a private temporary directory. At the next submission the server expires completed history older than 24 hours, beyond 64 records or outside the newest 2 GiB. Save large videos immediately. Clean shutdown discards all session files. An abrupt machine shutdown can leave a private `.deps/studio-*` directory. Check for a running server before removing stale artifacts. Benchmarks in `results/media` are intentionally persistent.

## Repeat validation

See [the device report](../results/media/REPORT.md) for settings and measured outcomes. Use a fresh directory for each benchmark. The test client sends real local jobs and should be used against a dedicated Studio instance with no other clients.

```sh
python3 -B tools/media_accept.py --port 8080 --source results/media/sun-qwen-quiet/art.png \
  --out results/local-studio-check --edit
Q4_TEST_OPENCODE_MOCK=1 Q4_TEST_WAN_MLX=1 Q4_TEST_NEXORA_MLX=1 \
  .deps/media-env/bin/python -B -Werror::ResourceWarning -m unittest discover -s tests -p 'test_*.py' -v
ctest --test-dir build --output-on-failure
```
