# Wan sailboat motion check on the M1 Pro

[Selected video](motion-prompt/video.mp4) · [First](motion-prompt/stills/frame-0000.png) · [Middle](motion-prompt/stills/frame-0016.png) · [Last](motion-prompt/stills/frame-0032.png) · [33 original PNGs](motion-prompt/frames.zip) · [Previous video](wan-tiled/video.mp4)

## What changed

The old prompt asked a sailboat to glide slowly across a lake in a wide, steady shot. Wan generated a flat illustration with a nearly fixed sail. All 32 transitions contain some pixel changes, but the orange area moved only 0.29 px end to end. Decoding the MP4 separately confirmed the near-static result. The lack of travel was present before compression. The adapter passes nine time positions to the causal decoder, and the tiles divide the spatial axes only. The matched run with a new prompt shows that this pipeline can produce motion without changing the model, decoder, frame rate or weights.

For the first comparison I specified real sports footage, a rapid horizontal crossing, wind in the sail, a bouncing hull, spray and a trailing wake. The prompt alone produced a more photographic lake, moving highlights and a visible wake. The boat now moves right in the picture, but the mountains also drift right, even faster. That makes the implied travel relative to the shore inconsistent with the wake. The model did not follow the requested edge-to-edge crossing exactly.

I also exposed `sample_shift`, previously fixed at 5. The [Wan 1.3B instructions](https://github.com/Wan-Video/Wan2.1#1-without-prompt-extension) suggest shift 8–12 and guidance 6 for a larger 832×480 example. I tested the pair 8/6 together on the same motion prompt and seed. The sail has a more defined outline, but the boat stays near the middle and the scene still pans. This comparison cannot separate the effects of shift and guidance. Shift changes which noise levels the solver visits. It does not directly set motion speed. The defaults remain 5/5.

## Comparison

All completed clips use local Wan 2.1 T2V 1.3B LowMem Q8 on a 16 GB M1 Pro, 512×320, 33 frames, 20 UniPC steps, 16 fps (2.0625 s), the same negative prompt, projection streaming, 256 px spatial VAE tiles with 64 px overlap and H.264 export. No interpolation, resampling, stabilization, artificial pan or generated frame replacement. The original is the saved reference. The other rows are new hardware runs. Exact prompts and settings are in each linked report.

| Clip and report | Seed | Shift / guidance | Sail Δx | Background Δx | Relative Δx | Mean RGB change |
|---|---:|---:|---:|---:|---:|---:|
| [Original](wan-tiled/report.json) | 42 | 5 / 5 | −0.05 px | 0 px | −0.05 px | 0.64 |
| [Action prompt](motion-prompt/report.json) · [MP4](motion-prompt/video.mp4) | 42 | 5 / 5 | +67.01 px | +111 px | −43.99 px | 8.67 |
| [Action prompt, alternate sampling](motion-shift/report.json) · [MP4](motion-shift/video.mp4) | 42 | 8 / 6 | +11.87 px | +82 px | −70.13 px | 6.84 |

[Measurement code](../../tools/media_motion.py) tracks the mean position of saturated orange pixels in the source PNGs and estimates integer background translation against the first frame by phase correlation in the top 53 rows. Positive x points right. Relative displacement subtracts the scenery estimate from the screen displacement. This is a scene-specific proxy. A changing sail shape, lighting or a new orange object can affect the centroid. Image change is the mean consecutive absolute RGB difference on a 0–255 scale and includes flicker. It cannot establish motion or quality alone. See each folder’s `motion-png.json`, `motion-mp4.json` and `quality.json`. I also inspected first, middle and last frames. Visual assessments are qualitative.

## Resource measurements

| Run | Worker / wall seconds | Peak footprint | Peak RSS | MLX peak | Process disk reads | Whole SSD reads | Swap-out growth |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 414.78 / 977.23 | 3.00 GB | 0.94 GB | 2.24 GB | 10.81 GB | 14.94 GB | 0 MiB |
| Action prompt | 416.26 / 416.32 | 2.75 GB | 1.03 GB | 2.24 GB | 14.78 GB | 15.41 GB | 0 MiB |
| Alternate sampling | 405.04 / 405.10 | 2.80 GB | 1.01 GB | 2.24 GB | 12.80 GB | 13.01 GB | 0 MiB |

Times exclude waiting for admission. The historical reference had a large clock gap, so do not compare its wall time to the new runs as a speedup. Each successful run used Balanced (6,000,000,000 bytes) under the 8 GB ceiling with normal sampled system pressure and verified worker release. Peak footprint is the monitored process tree. RSS, physical footprint and MLX overlap. Logical model reads were 39.83 GB per render, with explicit uncached positional reads, 30 DiT weight blocks per step, 600 total and 580 prefetched. Logical bytes, process disk accounting and Apple SSD counters have different scopes. Device totals include other applications. No run used resident DiT mode.

A [separate wider-shot trial](motion-crossing/report.json) stopped after step 8 because system compression rose rapidly. Its worker released with no swap-out increase during the attempt. A [guarded retry](motion-crossing-retry/report.json) waited 1,050 seconds and ended with 3,308 MiB available against a 5,266 MiB requirement, before starting a worker. The host already had swap in use and counters changed outside the measured jobs. No partial output was used.

## Validation

The selected H.264 file decodes to 33 frames at 16 fps. Its [measured sail displacement](motion-prompt/motion-mp4.json) is +67.06 px on screen and −43.94 px relative to the moving scenery. Its [PNG sequence](motion-prompt/motion-png.json) gives +67.01 px and −43.99 px respectively. The SHA-256 of the concatenated RGB pixels matched the generator’s record for each completed clip. The selected MP4 SHA-256 is `0922b5f510640ecc2f5cf56891a72356dc0a421330f702754d06104cd5bde8d8`.

All [232 Python tests](motion-host.log) and [seven native tests](motion-ctest.log) passed. This includes a small Q8 Metal model comparing streamed and resident output at the default shift, a check that changing the shift changes the denoised output, and synthetic motion checks for background translation, reversals and still frames. [Desktop and mobile Chromium checks](../../output/playwright/media-1797567683065/report.json) verified the preset payload, retained Low profile, sampling control and reset. The full renders ran through the guarded benchmark worker. The browser test did not submit another inference job.

## Reproduce locally

With the [Studio dependencies and existing model](../../docs/media.md), start `./studio.sh serve`. In **Text to video**, select **Load sailboat preset**, choose **Balanced**, then **Generate video**. The preset replaces prompt and video controls only when clicked. The engine never injects motion text into your own requests. **Reset** restores the small defaults.

For the exact guarded benchmark choose one of the completed run folders and an unused output directory. The prompt and parameters are read from the recorded request.

```sh
source_run=motion-prompt
out=results/media/sailboat-$(date +%Y%m%d-%H%M%S)
python3 -B - "$source_run" "$out" <<'PY'
import json, subprocess, sys
from pathlib import Path
settings = json.loads((Path("results/media") / sys.argv[1] / "report.json").read_text())["settings"]
subprocess.run([sys.executable, "-B", "tools/media_bench.py", "video", "--out", sys.argv[2],
                "--wait", "1200", "--profile", settings.pop("profile"),
                "--prompt", settings.pop("prompt"), "--params", json.dumps(settings)], check=True)
PY
.deps/media-env/bin/python -B tools/media_motion.py "$out/frames.zip"
.deps/media-env/bin/python -B tools/media_motion.py "$out/video.mp4"
```
