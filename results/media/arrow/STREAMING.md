# Anionex Q8 streamed from SSD on M1 Pro

18 December 2026 · MacBook Pro, M1 Pro, 16 GB unified memory · Performance profile, 8,000,000,000 bytes

**Use VTracer for routine tracing.** On the [same transparent logo](logo.png), the opt-in Anionex adapter produced a more faithful silhouette and grouped the arrow and each word separately. It required about a minute and tens of GB of SSD reads. A single example cannot establish a general quality advantage.

[Input](logo.png) · [VTracer SVG](vtracer-rerun/art.svg) · [Uncorrected Q8 SVG](ssd-cache/art.svg) · [Studio Q8 SVG](ssd-final/art.svg) · [Studio Q8 preview](ssd-final/art.png)

## Same-image comparison

| Measured through Studio | [VTracer](vtracer-rerun/trial.json) | [Anionex Q8 SSD, final](ssd-final/trial.json) |
|---|---:|---:|
| End to end | 0.327 s | 60.182 s |
| Peak worker family physical footprint | 36.88 MB | 2.186 GB |
| Peak physical footprint including Studio | 63.18 MB | 2.212 GB |
| System swap-out delta | 0 MiB | 0 MiB |
| Final size | 512×256 | 512×256 after canvas restoration |
| Arrow direction and mask IoU | Right, 98.28% | Right, 100% |
| Foreground IoU | 96.07% | 99.46% |
| Alpha mask IoU | 95.44% | 99.39% |
| Fully transparent input pixels still below 50% opacity | 99.75% | 100% |
| Separate selectable objects | Arrow, individual letter paths | IN, arrow, OUT |
| [VTracer scores](vtracer-rerun/score.json) and [Q8 scores](ssd-final/score.json) | 2 groups | 3 named groups |

The [reference geometry](logo.svg) was withheld from both workers. Each received the same SHA-256-checked 512×256 PNG without a caption or hints. Both words are legible and spelled correctly on visual inspection. Both files contain six paths and zero text nodes. In Q8 the original model emitted named groups with accessible labels. In VTracer the arrow is independently selectable and each word requires selecting multiple paths. [Scoring code](../../../tools/media_logo.py) measures intersection over union (IoU) on binary masks. Foreground is measured on white and transparency separately. A score of 100% on the arrow mask does not imply exact path coordinates or colors.

**Canvas handling matters.** The upstream runner composites transparency onto white and fits the input to a gray 2048-square canvas. The [raw Q8 render](ssd-cache/art.png) was 1024×1024, with a white 1024×512 rectangle. On the uncorrected canvas, [foreground and alpha IoU](ssd-cache/score.json) were only 45.91% and 23.25%. Studio removes the first solid white panel only when it matches the known padding, the input has transparent corners, the remaining shapes stay inside the image, and their silhouette agrees with the uploaded alpha mask at least 90%. It restores the viewport and dimensions. No paths are redrawn, relabeled or regrouped. Ambiguous cases retain the validated model output, which can include a white background.

## What was streamed

The [original resident run](README.md) stopped on rapid compression before image encoding. This follow-up reuses the local [pinned Anionex runner](https://github.com/Anionex/unlimited-svg-mlx/tree/49e840cae7d9c8f3538c8dd3774fc13609c0122b) and its [matched Q8 checkpoint](https://huggingface.co/anionex/Unlimited-SVG-MLX-Q8/tree/2825b70df2c378b2cf2339568e9ed8731ccfa820) with the existing MIT notices. The same seven shards and auxiliary files occupy 3,567,942,464 bytes. No replacement checkpoint, conversion, or additional download was needed.

- The [shared reader](../../../tools/media_stream.py) indexes native safetensors headers and uses explicit positional reads with Darwin `F_NOCACHE` and read-ahead disabled. The [worker](../../../tools/media_anionex.py) checks the shard inventory, shapes and data types. It bypasses the upstream full checkpoint loader.
- The encoder processes 12 SAM and 24 CLIP blocks, prefetching 34 successor blocks in total. The worker waits for evaluation before releasing weights. It discards the encoder after forming the image embedding.
- The decoder holds 369,610,240 bytes of dense, shared and output weights plus working state. It gathers token embeddings by row and constructs the upstream vocabulary screening tables in stripes, retaining the original Q8 rescore. The original router selects six of 64 possible experts in each of 11 routed layers. Repeated routes share one read and compact indices preserve route order. If all experts are needed at prefill, the reader can load that layer. The measured run needed zero full routed layers.
- A 512 MiB LRU holds packed expert rows across tokens within one job. Both the worker and its cache are discarded after each job. The Studio supervisor enforces the aggregate cap and the existing pressure, compression, swap-out, disk and cancellation checks. Streaming admission requires 4,011 MiB of available memory, derived from a 2.1 GB MLX reserve, 1.3 GB CPU reserve and 768 MiB headroom. The resident control still requires 6,400 MiB. Only the 8 GB profile was exercised here.

## Cache and physical reads

| Fresh worker | Elapsed | Peak including Studio | Logical reads | Process disk reads | Whole SSD reads |
|---|---:|---:|---:|---:|---:|
| [Raw, 192 MiB cache](ssd/trial.json) | 105.54 s | 1.725 GB | 97.416 GB | 92.423 GB | 92.863 GB |
| [Raw, 512 MiB cache](ssd-cache/trial.json) | 68.06 s | 2.434 GB | 58.939 GB | 45.807 GB | 46.235 GB |
| [Studio, 512 MiB](ssd-studio/trial.json) | 63.05 s | 2.189 GB | 58.939 GB | 45.868 GB | 45.880 GB |
| [Studio, final guard](ssd-final/trial.json) | 60.18 s | 2.212 GB | 58.939 GB | 45.801 GB | 45.900 GB |

A token touches 241,274,880 packed expert bytes across the routed layers. The first cache was smaller than one pass and recorded zero hits. The larger cache served 94,720 of 232,254 row lookups (40.78%, counting the nine tensors per expert separately) and avoided 38.477 GB of requests. Foreground reader time includes allocation and copies. Process disk reads use sampled worker-family counters. Device reads include other applications. Logical bytes, physical reads and whole-device reads are separate measures.

## Stability and fidelity

- The final worker generated 390 tokens at 7.74 tokens/s after its first token, with 37.62 s in foreground reads. The [physical samples](ssd-final/samples.jsonl) show a 2.212 GB peak including Studio. MLX peaked at 1.103 GB and reported 1,050 active bytes after release. RSS peaked at 2.086 GB. These measurements overlap and must be kept separate. Sampling may miss brief spikes. Pressure stayed normal, available headroom reached a minimum of 3,944 MiB and compression rose at most 16.85 MiB. Thermal state stayed nominal.
- The two raw cache configurations produced byte-identical SVGs. Both Studio runs recorded the same validated pre-correction SHA-256 as those files. The delivered SVG and PNG were also byte-identical between Studio runs. Each used seed 42, temperature zero and the upstream screened greedy head.
- [Cancellation during Q8 decoding](ssd-final-cancel/trial.json) completed in 0.118 s from cancel request through cleanup. [Cancellation during VTracer tracing](vtracer-rerun-cancel/trial.json) took 0.130 s. Both released the process group and model lock, removed temporary data, exposed no result and had zero swap-out growth.
- [250 Python tests](ssd-host.log) and [7 native tests](ssd-ctest.log) passed. [Metal parity checks](../../../tests/test_media_anionex.py) used the original routed layers 1 and 11 one at a time, input lengths 1, 17 and 128, repeated reads, embedding rows and a 768-row vocabulary sample. Results matched exactly in those checks. There is no complete resident-versus-streamed model comparison because the resident run tripped protection. The tests include OpenCode with a mock provider and small Metal workloads. They do not rebenchmark full chat or video generation.
- Browser checks passed on desktop and mobile for both [enabled](../../../output/playwright/media-1797595372009/report.json) and [ordinary](../../../output/playwright/media-1797595388641/report.json) startup. They exercise model selection, parameter handling, tracing, preview and downloads. The Q8 generation measurements used the HTTP path.

## Reproduction

The prepared Mac can start with `STUDIO_ANIONEX=1 ./studio.sh` and **Image to SVG → Anionex Q8 · SSD → Performance**. Ordinary startup and Auto keep VTracer. See the [Studio guide](../../../docs/media.md) and [one-time setup](README.md#reproduction) for another checkout. Stop other launchers before running trials.

```sh
python=.deps/media-env/bin/python
base=results/media/arrow/repeat-$(date +%Y%m%d-%H%M%S)
for backend in vtracer anionex-studio; do
    "$python" -B tools/media_arrow_bench.py "$backend" --wait 600 --out "$base/$backend" &&
        "$python" -B tools/media_logo.py "$base/$backend/art.svg" > "$base/$backend/score.json"
    "$python" -B tools/media_arrow_bench.py "$backend" --cancel --wait 600 --out "$base/$backend-cancel"
done
```

The [benchmark](../../../tools/media_arrow_bench.py) starts an isolated loopback Studio server, posts to `/v1/svg/vectorize`, polls the job and downloads both files. The clock covers POST through both downloads, including worker startup and shutdown, excluding the wait for safe admission and server setup. Each worker is cold with no retained model state. The OS file cache was left intact. For the native canvas use `anionex-stream`. The historical `anionex` option explicitly requests the old resident control and is excluded from these commands.
