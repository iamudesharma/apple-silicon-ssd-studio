# Studio arrow comparison on M1 Pro with the original resident loader

**Update.** The [SSD-streaming follow-up](STREAMING.md) completed the same benchmark and added an opt-in backend to Studio. The resident results below describe the earlier attempt. Qwen4 handles text-to-SVG and VTracer remains the default for flat art.

[Input PNG](logo.png) · [VTracer SVG](vtracer/art.svg) · [Rendered VTracer PNG](vtracer/art.png) · [Measurements](vtracer/score.json)

## Measured results

| M1 Pro with 16 GB | [VTracer](vtracer/trial.json) | [Matched Anionex Q8, first attempt](q8/trial.json) |
|---|---:|---:|
| Cold end to end | 0.328 s | Failed after 13.44 s during load |
| Worker family physical peak, sampled | 35.36 MB | 3.88 GB through stop |
| Including Studio, sampled | 61.33 MB | 3.91 GB through stop |
| System swap-out delta | 0 MiB | 0 MiB through last sample, final delta unavailable |
| Rightward arrow | Yes, right template overlap 98.28% vs 59.05% reversed | No output |
| IN and OUT | Visually exact, six paths total including arrow, no text nodes | No output |
| Independent editing | Arrow is one selectable path. Letters are individually selectable, neither word is a separate group | No output |
| Canvas | 512×256, 2:1 | No output |
| Transparency | 99.75% of fully transparent source pixels remained below half opacity, alpha mask overlap 95.44% | No output |

The VTracer foreground mask overlaps the source by 96.07% on white. The small differences around glyph boundaries matter if exact tracing is required. I inspected the two rendered labels as well as checking the SVG structure. [Cancellation with tracing active](vtracer-trace-cancel/trial.json) took 0.131 s from the cancel request through cleanup. There was no published file, no remaining private job file, no swap-out delta and no retained peer lock. An [earlier cancellation during startup](vtracer-cancel/trial.json) also passed.

The Q8 attempt started with 6,895 MiB available. Compressed memory grew from 1,282.5 MiB at launch to 4,436.83 MiB at the [last sample](q8/samples.jsonl), tripping the rapid compression guard. The stop occurred before image encoding. The observed peak is a lower bound on full-run requirements. The server failed closed because it could not confirm process group release at shutdown. Its immediate peer-lock check failed. A subsequent process-group inspection found no survivor and an exclusive nonblocking file lock succeeded before the retry. No final swap-out reading was available in the failed job. System counters grew outside the sampled interval, so this is not a verified zero-swap result. The initial cleanup exception did not preserve its low-level cause. The supervisor now records that cause and the harness keeps the job failure even when the lock is still busy. No protection was relaxed.

The [next admission window](q8-retry/trial.json) lasted 1,500 seconds and ended with 3,998 MiB available against the required 6,400 MiB. A [final 700-second retry](q8-final/trial.json) ended at 3,199 MiB. Neither launched a worker. Q8 decoding, completed end-to-end timing, label correctness, aspect ratio, arrow direction, alpha reconstruction, independent editing and explicit cancellation during decoding remain unverified. This does not establish that the model can never fit on a quieter Mac. It did not meet the adoption criteria on this test.

The final test run passed [243 Python tests](host-final.log) and [7 native tests](ctest-final.log). These cover the synthetic fixture, protected model selection, a second admission check under the lock, cleanup failure, the OpenCode mock and small Metal parity cases. This is regression coverage, not a fresh full video or coding-model performance run.

## Test scope

The [only input](logo.png) is a 512×256 PNG with a rightward orange arrow between the words IN and OUT. The canvas has transparent corners and a 2:1 aspect ratio. [Source geometry](logo.svg) was used to produce the PNG and to score results. Neither backend receives the original SVG, a caption, text, dimensions or palette hints. Each run uses a new process and the same SHA-256-checked raster. Cold here means no existing model or embedding cache in the worker. The macOS file cache was left alone.

The [trial](../../../tools/media_arrow_bench.py) starts a temporary loopback instance using Studio’s HTTP handler, the Switch queue and lock, and the normal child-process supervisor. Only the evaluation process can select the Q8 worker. Both paths POST to `/v1/svg/vectorize` and fetch SVG and PNG through the normal result endpoints. The clock starts immediately before POST, after admission, and ends when both downloads finish. It includes validation, rendering, process startup and shutdown. The harness does not prewarm the model. The process monitor records the simultaneous worker family and the larger total including Studio. These overlap with RSS and Metal counters. System swap-out deltas include other apps. Peak footprint is sampled and may miss short spikes.

The [Anionex runner](https://github.com/Anionex/unlimited-svg-mlx/tree/49e840cae7d9c8f3538c8dd3774fc13609c0122b) is v0.2.0. Its [own Q8 pin](https://github.com/Anionex/unlimited-svg-mlx/blob/49e840cae7d9c8f3538c8dd3774fc13609c0122b/src/unlimited_svg_mlx/checkpoints.json) selects [anionex/Unlimited-SVG-MLX-Q8](https://huggingface.co/anionex/Unlimited-SVG-MLX-Q8/tree/2825b70df2c378b2cf2339568e9ed8731ccfa820). Both provide MIT licenses, retained with the local source and weights. Seven native safetensors shards and eight auxiliary files total 3,567,942,464 bytes. The predownload check found 153,600,000,000 bytes free, about 139.73 GiB projected free after weights, above the 16 GiB reserve. The isolated dependency environment occupies about 829 MiB. No second weight set or conversion was used.

This is a **resident Q8 experiment**. The [loader](https://github.com/Anionex/unlimited-svg-mlx/blob/49e840cae7d9c8f3538c8dd3774fc13609c0122b/src/unlimited_svg_mlx/weights.py) combines the shard tensors. The [runner](https://github.com/Anionex/unlimited-svg-mlx/blob/49e840cae7d9c8f3538c8dd3774fc13609c0122b/src/unlimited_svg_mlx/model.py) evaluates all parameters. It composites alpha onto white and fits the result inside a 2048-square gray canvas before image encoding. The benchmark specifies local model and private archive directories, greedy decoding, seed 42, default screened vocabulary head and native token budget. No artificial background removal, OCR, grouping, relabeling or resizing is applied to the delivered SVG. Runner archiving happens inside the private job folder. Studio validates output before exposure. The [upstream timing method](https://github.com/Anionex/unlimited-svg-mlx/blob/49e840cae7d9c8f3538c8dd3774fc13609c0122b/benchmarks/README.md) is a warm M5 Pro comparison which excludes model loading and final rendering.

## Reproduction

From the project root, with the existing Studio environment, run the blocks below only as needed. The first block requires network access for installation. `tools/anionex-checkpoint.json` pins every required file. The stock downloader checks the 16 GiB reserve before allocation and throughout the large shard reads. The benchmark itself takes local files only.

```sh
git clone https://github.com/Anionex/unlimited-svg-mlx.git .deps/media-research/anionex
git -C .deps/media-research/anionex checkout --detach 49e840cae7d9c8f3538c8dd3774fc13609c0122b
uv venv --python .deps/media-env/bin/python .deps/anionex-env
uv pip install --python .deps/anionex-env/bin/python --only-binary :all: -r results/media/arrow/requirements.txt
python3 -B - <<'PY'
import json,sys
from pathlib import Path
sys.path.insert(0,'tools')
import media_download as d
m=json.loads(Path('tools/anionex-checkpoint.json').read_text())
p=Path('models/anionex-unlimited-q8')
d.install(p,m)
d.verify(p,m)
PY
```

Use the [new commands](STREAMING.md#reproduction) to test the streamed model. The following historical commands exercise the original resident control only. Each trial uses Performance, 8,000,000,000 bytes including the supervisor. The resident Q8 loader needs 6,400 MiB of reclaimable and free system headroom with normal pressure and stable swap-outs at admission. Only one trial runs at a time. A failed guard is a failed trial. The instrumented server exists only for the duration of the request.

```sh
python=.deps/media-env/bin/python
base=results/media/arrow/repeat-$(date +%Y%m%d-%H%M%S)
for backend in vtracer anionex; do
    "$python" -B tools/media_arrow_bench.py "$backend" --wait 1500 --out "$base/$backend" && \
        "$python" -B tools/media_logo.py "$base/$backend/art.svg" > "$base/$backend/score.json"
    "$python" -B tools/media_arrow_bench.py "$backend" --cancel --wait 1500 --out "$base/$backend-cancel"
done
```

[Scoring](../../../tools/media_logo.py) compares the arrow against both the original and a reversed template, measures alpha separately from ink on white, and checks whether hiding a single object removes at least 95% of one region with at least 98% of the change confined there. Visual spelling and actual editable text nodes are separate checks. Only visible foregrounds are scored for edit isolation. Outlined letters can be selected as sets of curves. A single logo cannot establish performance for general illustrations or photographs.
