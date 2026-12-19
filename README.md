# Apple Silicon SSD Studio

Run a coding assistant, turn images into editable SVGs and generate short videos on an Apple Silicon Mac. Studio serves an OpenAI-compatible chat API and a browser workspace for media. Inference stays local after setup. A shared queue keeps one large model active at a time.

[Quick start](#quick-start) · [Downloads](#model-downloads) · [API](#use-the-api) · [OpenCode and Wi-Fi](#opencode-and-wi-fi) · [Architecture](#architecture) · [Benchmarks](#m1-pro-benchmarks)

| Frame 0 | Frame 16 | Frame 32 |
|:---:|:---:|:---:|
| ![Sailboat at frame zero](results/media/motion-prompt/stills/frame-0000.png) | ![Sailboat at frame 16](results/media/motion-prompt/stills/frame-0016.png) | ![Sailboat at frame 32](results/media/motion-prompt/stills/frame-0032.png) |

**[Download the sailboat MP4](results/media/motion-prompt/video.mp4)** · Wan 2.1, 512 × 320, 33 frames, 16 fps. The [motion study](results/media/MOTION.md) compares three renders and explains why the background drifts.

## Quick start

Use a native **arm64** Terminal. The reference machine is a **16 GB M1 Pro** with an internal SSD. The [prebuilt chat worker](docs/alternatives.md#release-verification) targets macOS **26.4** or newer. A fresh install was checked on macOS 27.2.1.

Setup uses Git, curl, Xcode Command Line Tools and [uv](https://docs.astral.sh/uv/). Run `xcode-select --install` once if the tools are missing and let installation finish before continuing.

### 1. Install Studio

These commands use [Homebrew](https://brew.sh/) to install uv. Skip the first line if uv is already available. Keep more than 16 GiB free on the SSD, even for the small tracing example.

```sh
brew install uv
git clone https://github.com/iamudesharma/apple-silicon-ssd-studio.git
cd apple-silicon-ssd-studio
uname -m
df -h .
uv python install 3.12
./studio.sh install
source .deps/media-env/bin/activate
```

Run the rest of the commands from the repository root. Repeat `source .deps/media-env/bin/activate` in new terminals for the Python utilities. The installer creates a private environment with pinned packages. Model downloads are separate.

### 2. Try a job without downloading weights

```sh
./studio.sh --local
```

Open [Studio](http://127.0.0.1:8080/), choose **Image to SVG**, drop in [`results/media/arrow/logo.png`](results/media/arrow/logo.png) and select **Vectorize image** with VTracer. Leave the instruction blank. You should get a right-pointing arrow between **IN** and **OUT**. Download the SVG before stopping the server with **Control-C**. Job files are temporary.

> [!IMPORTANT]
> Keep `--local` for Mac-only access. Both unified launchers also serve [authenticated HTTP over Wi-Fi](#opencode-and-wi-fi) by default when a private address is available.

### 3. Add a coding assistant

For Qwen4 chat, plan on **24.36 GB of downloads** plus unpacking space and at least **16 GiB free afterward**. Run the following with Studio stopped.

```sh
python3 tools/download.py
python3 tools/prepare_peer.py --model qwen4 --verify-target
./studio.sh --local
```

In a second terminal, try the [streaming chat request](#use-the-api). The first chat request verifies and starts the worker. Repeated requests to the same model keep it warm. For daily coding, start with the default 16,384-token window and Balanced memory profile.

## Model downloads

Choose just the features you need. Sizes are decimal GB, rounded, before installer caches, environments and build outputs. Keep **16 GiB free after installation** for the disk guard, or **24 GiB** for long-context Qwen with its 8 GiB disk quota. Check both the repo and Downloads volumes if they differ.

| Feature | Weights and runtime | Download |
|---|---|---:|
| Chat runtime, shared by both models | [qwen4m1 2.0.0 and Splash-M1 1.8.0-m1](docs/alternatives.md#release-verification) in `.deps/research/prebuilt` | 0.18 GB |
| Qwen4 chat | [Unsloth UD-IQ2_XXS pair](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ2_XXS) in `models/` and [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) | 23.40 + 0.79 GB |
| Inkling 2 Mini chat | [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/8078d149286eec7193795413b9e0643da6d11fa1) and [incoai DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/4f9088ea66c21f2b99ed657d1941c306b03e84d2) | 8.49 + 0.99 GB |
| Qwen4 SVG generation and AI edits | Same Qwen4 pair plus a [native GGUF draft](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2/tree/708b723b9230719d50621876677a5f0c99dd85eb/gguf) | 0.43 GB extra |
| Wan 2.1 video | [1.3B MLX 8-bit LowMem](tools/wan-checkpoint.json) in `models/wan-2.1-lowmem` | 7.88 GB |
| Tracing and preview | VTracer and resvg are included in Studio | No weights |
| Optional SVG models | [Anionex Q8](tools/anionex-checkpoint.json) for images or [Nexora 4-bit](tools/nexora-checkpoint.json) for text | 3.57 or 2.27 GB |

### Inkling 2 Mini

The unified server looks for a single complete GGUF in `~/Downloads`. If you already have that file, skip curl. The manual curl download has **no disk guard**. Check free space before starting. The preparation script installs the shared runtime and Inkling draft, then verifies the target layout and SHA-256.

```sh
mkdir -p "$HOME/Downloads"
df -h "$HOME/Downloads"
file=Inkling-2-Mini-UD-IQ2_XXS.gguf
rev=8078d149286eec7193795413b9e0643da6d11fa1
if [ ! -e "$HOME/Downloads/$file" ]; then
  curl -fL --retry 3 -C - -o "$HOME/Downloads/$file.partial" \
    "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/$rev/$file" &&
    mv -n "$HOME/Downloads/$file.partial" "$HOME/Downloads/$file"
fi
python3 tools/prepare_peer.py --model inkling --verify-target
```

Inkling works independently of Qwen4. Use `inkling-2-mini` in the chat example. The default BF16 KV cache allows 16,384 positions. See [tested context settings](docs/switching.md) before changing KV precision.

### Qwen4 SVG and the native engine

Studio uses the project's C++/Objective-C++ and Metal build for Qwen SVG generation and complex edits. The chat setup above uses a separate prebuilt worker. If you already downloaded the Qwen pair, skip the second line.

```sh
brew install cmake
python3 tools/download.py
python3 tools/download.py --draft-only
tools/build.sh
```

The build needs CMake 3.24+ and a recent Xcode SDK. It fetches and verifies pinned llama.cpp sources. See the [native reference](docs/native-reference.md) for serial inference, DFlash2, memory tuning and the standalone server.

### Video and optional vector models

```sh
./studio.sh install-video
python3 tools/media_download.py --verify
```

This installs pinned Shuttrr sources and Wan weights. Start with **Text to video** at 320 × 192 and nine frames. To match the sample above, click **Load sailboat preset**, choose **Balanced**, then **Generate video**.

For named groups on reference art, follow the [Anionex installation](results/media/arrow/README.md#reproduction) and explicitly select **Anionex Q8 · SSD** with **Performance**. VTracer remains the default. The optional `./studio.sh install-nexora` enables an experimental text-to-SVG model. Its [benchmark](results/media/REPORT.md#svg-results) ended without a completed drawing.

## Use the API

Start **one** launcher, then issue requests from a second terminal. Each context includes space for the reply.

| Command | Chat windows | Services |
|---|---|---|
| `./studio.sh --local` | 16,384 each | Chat, Studio UI and media jobs |
| `./run.sh --local` | Qwen4 204,800 · Inkling 16,384 | Same services with long-context Qwen |
| `./run.sh qwen` | Qwen4 204,800 | [Qwen-only chat fallback](docs/qwen4-api.md), independent of Studio packages |

### Stream a chat completion

```sh
api=http://127.0.0.1:8080/v1
curl -fsS "$api/models"
curl -fsSN "$api/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","stream":true,"temperature":0,"max_tokens":256,
       "messages":[{"role":"user","content":"Write a Python binary search with two tests."}]}'
```

`GET /v1/models` lists capabilities and endpoints. A listing alone does not verify installed weights. The chat response streams server-sent events ending in `data: [DONE]`. Disconnect to cancel. Include message history on every turn. Clients can send tool definitions and tool results, and count inputs at `POST /v1/chat/completions/count_tokens`. The client decides which tools to execute.

### Submit a media job

These are Studio extensions. Use the same `api` variable as above and choose a request for an installed backend. Each successful submission returns HTTP 202 with an `id`. The first example needs only the base Studio install.

```sh
image=$(base64 -i results/media/arrow/logo.png)
curl -fsS "$api/svg/vectorize" -H 'Content-Type: application/json' \
  -d "{\"model\":\"vtracer\",\"image\":\"data:image/png;base64,$image\"}"

curl -fsS "$api/svg/generations" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","prompt":"A gold sun over teal mountains. Name the layers.",
       "width":512,"height":512,"transparent":true,"profile":"low"}'

curl -fsS "$api/videos/generations" -H 'Content-Type: application/json' \
  -d '{"model":"wan2.1-1.3b","prompt":"An orange sailboat races across a turquoise lake.",
       "width":320,"height":192,"frames":9,"fps":8,"steps":12,"seed":42,"profile":"balanced"}'
```

Replace `PASTE_JOB_ID` with the returned ID. Repeat the status request until `status` is `completed`, `failed` or `cancelled`. After completion, choose a format listed in `files`. Set `format=mp4` for video.

```sh
id=PASTE_JOB_ID
curl -fsS "$api/jobs/$id"
format=svg
curl -fsS "$api/jobs/$id/result?format=$format" -o "$id.$format"
```

Cancel queued or active work with `curl -fsS -X POST "$api/jobs/$id/cancel"`. The [media API guide](docs/media.md#api-examples) includes image uploads to `/v1/svg/vectorize`, source edits at `/v1/svg/edits`, static previews at `/v1/svg/preview` and PNG or frame downloads.

## OpenCode and Wi-Fi

For an OpenAI-compatible client on this Mac use `http://127.0.0.1:8080/v1`, **Chat Completions** and `local` if a key is required. For OpenCode 1.x, run this from the clone while `./studio.sh --local` is running.

```sh
export OPENCODE_CONFIG="$PWD/examples/opencode.dual.v1.json"
opencode --model q4m1/qwen4-35b-a3b
```

Switch to `q4m1/inkling-2-mini` in OpenCode after installing Inkling. With `./run.sh` select [opencode.long.v1.json](examples/opencode.long.v1.json) instead. See [incremental terminal output](docs/switching.md#incremental-terminal-output) for client-side streaming behavior.

**Trusted Wi-Fi only.** Dropping `--local` from either unified launcher enables a second listener when a private Wi-Fi address is available. Pass `--wifi` to require it. Use the printed address and port from the same subnet. HTTP traffic, including keys, is unencrypted.

- On the Mac, run `./run.sh key | pbcopy` after startup.
- For a remote API client use the printed `/v1` URL and the key as a bearer token, including on job downloads.
- For a browser use the root URL, username `studio` and the key as password. See [remote curl and OpenCode setup](docs/studio-wifi.md).

## Architecture

```mermaid
flowchart TD
    A["OpenCode or chat client"] --> B["Local HTTP server"]
    C["Studio UI or media client"] --> B
    B --> D["Bounded queue and model switch"]
    D --> E["Chat worker · Qwen4 or Inkling"]
    D --> F["One media job"]
    F --> G["Native Qwen4 · SVG"]
    F --> H["MLX · Wan or optional SVG models"]
    F --> I["VTracer and resvg · CPU"]
```

The [switch](tools/switch.py) retires the previous worker before loading another model. A chat worker can reuse matching prefixes. Media jobs release their workers after each request. [Persistent prefixes](docs/switching.md#persistent-prefixes) are opt-in.

Select a chat profile with `./studio.sh --local --memory-profile balanced`. Profiles include `low` (8 GB), `balanced` (10 GB), `performance` (12 GB), `maximum` (13 GB) and `automatic`. Each media request selects its own `low` (5 GB), `balanced` (6 GB), `performance` (8 GB) or `automatic` limit.

```mermaid
flowchart LR
    A["Indexed weights on SSD"] --> B["Read selected rows or blocks"]
    B --> C["Bounded buffers"]
    C --> D["Metal computation"]
    D --> E["Release or reuse buffers"]
    E --> C
    B -.-> F["Prefetch next block"]
    F -.-> C
```

The [native engine](docs/design.md) reads routed experts and Engram rows while retaining the model's full routing choices. The [media reader](tools/media_stream.py) uses explicit positional reads for indexed safetensors. [Wan](tools/media_wan.py) separates prompt encoding, repeated diffusion steps and VAE decoding. The [media supervisor](tools/media_guard.py) monitors process memory, system pressure, compression, swap-outs and free disk space.

## M1 Pro benchmarks

These are recorded results from a 16 GB M1 Pro. Sampled physical footprint overlaps RSS and Metal or MLX allocations. Adding those counters would double-count memory.

### Coding and chat

The [hardware qualification](results/hardware-v1-1217/REPORT.md) used nine strict tasks over ten requests per worker. Rates pool fresh prompt tokens and generated tokens separately. Generation excludes the first emitted batch. The chat workers used Balanced, BF16 KV and 16K windows. The native runs used an 8K window and a smaller 4,096 MiB process limit.

| Worker | Prefill tokens/s | Generated tokens/s | Peak physical | Strict tasks |
|---|---:|---:|---:|---:|
| Qwen4 chat | 90.35 | 28.38 | 6.38 GB | 6/9 |
| Inkling 2 Mini chat | 52.35 | 18.48 | 7.09 GB | 7/9 |
| Native Qwen4 DFlash2 | 36.97 | 10.98 | 3.47 GB | 6/9 |
| Native Qwen4 serial | 33.15 | 8.14 | 2.94 GB | 6/9 |

On a [separate 54-input, 128-output native benchmark](results/verify-opt/REPORT.md), DFlash2 reached **21.36 generated tokens/s at 6.21 GB**. The [Qwen prefix test](results/prefix/REPORT.md) measured 738.85 s to the first server token on 200K fresh input and 1.87–2.90 s for same-worker follow-ups. Client display latency can be higher.

**Qualification remains open.** A 20-switch run passed after an earlier swap-out stop. Later long-context trials hit compression guards. Neither chat worker completed a two-hour endurance run. Keep the guards enabled and review generated code before execution.

### Generated media

| [Qwen4 SVG](results/media/sun-qwen-quiet/art.svg) | [Qwen4 edit](results/media/api/gulls.svg) | [VTracer logo](results/media/arrow/vtracer-rerun/art.svg) | [Anionex logo](results/media/arrow/ssd-final/art.svg) |
|:---:|:---:|:---:|:---:|
| ![Sun and mountains](results/media/sun-qwen-quiet/art.png) | ![Birds added](results/media/api/gulls.png) | ![Traced arrow](results/media/arrow/vtracer-rerun/art.png) | ![Grouped arrow](results/media/arrow/ssd-final/art.png) |

| Workload | Time | Peak physical | Profile |
|---|---:|---:|---|
| [Qwen4 sun icon](results/media/REPORT.md#svg-results) | 42.02 s | 3.54 GB | Low |
| [Wan 320 × 192, 9 frames, 12 steps](results/media/wan-shore/video.mp4) | 39.80 s | 2.63 GB | Low |
| [Wan 512 × 320, 33 frames, 20 steps](results/media/MOTION.md) | 416.26 s | 2.75 GB | Balanced |
| [VTracer, transparent logo](results/media/arrow/STREAMING.md) | 0.327 s | 63.18 MB | Performance |
| [Anionex Q8 SSD, same logo](results/media/arrow/STREAMING.md) | 60.182 s | 2.212 GB | Performance |

The first three rows use worker time and sampled process-tree footprint. The logo rows include Studio end to end. Both tracers outlined the lettering. Anionex separated **IN**, the arrow and **OUT** into three named groups. All five runs recorded zero new system swap-outs.

## Troubleshooting

| Symptom | What to check |
|---|---|
| Port 8080 is busy | Save outputs and stop the previous launcher, or append `--port 8090` and update the client. |
| A listed model fails to load | Check its install steps and disk space. Rerun the download command to resume the Qwen pair or Wan. Run `python3 tools/prepare_peer.py --model qwen4 --check-only --verify-target` for offline chat verification. Substitute `inkling` for the second model. |
| HTTP 503 or stopped job | Read the error and terminal. Close memory-heavy apps. Launch needs normal pressure and 6,656 MiB reclaimable for 16K Qwen, 7,424 MiB for 16K Inkling or 8,960 MiB for long Qwen. |
| HTTP 429 | Eight requests including the active one already occupy the queue. Wait for work to finish. |
| Remote 401 or 403 | Recheck the key, printed host and subnet. Restart the server after changing networks. |

## Reproduce measurements

Stop other launchers and use a quiet Mac. Run these checks in the activated environment. The last command requires the native build.

```sh
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 -B tools/media_bench.py vectorize --input results/media/arrow/logo.png \
  --profile performance --out "results/local-logo-$(date +%Y%m%d-%H%M%S)"
ctest --test-dir build --output-on-failure
```

The example measures a private VTracer worker. Use the [Studio logo procedure](results/media/arrow/STREAMING.md#reproduction) for the end-to-end comparison. See [chat and switching tests](results/hardware-v1-1217/REPRODUCE.md), [native suite commands](docs/native-reference.md#reproduce-measurements) and [Studio regression checks](docs/media.md#repeat-validation). Historical reports reference some local raw logs and captures omitted from Git.

Review the [third-party notices](docs/third-party/README.md) and upstream model terms for the components you install.
