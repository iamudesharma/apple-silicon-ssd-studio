# Choosing an offline video backend for the 16 GB M1 Pro

Research snapshot, 17 December 2026. **Wan 2.1 T2V 1.3B LowMem is the sole initial hardware candidate.** It offers a complete indexed checkpoint, an existing Apple Silicon implementation, causal decoding and a published block-streaming comparison on a 16 GB Mac. That combination makes it possible to test the memory and fidelity requirements without converting a larger checkpoint. [M1 Pro measurements and clips](../results/media/REPORT.md#wan-21-full-checkpoint-tests) cover the streamed and resident DiT comparison and a full tiled run. This is a compatibility shortlist. Establishing a quality or speed winner across different models would require matched device trials.

## What the published benchmark actually measured

The [LowMem model card](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem#measured) describes a 16 GB MacBook Pro **M5**, MLX 0.32.5, 512 × 320 pixels, 33 frames, 20 steps, seed 42. The publisher encoded the prompt once in another process and passed the embedding to both runs.

| Publisher's execution mode | Reported peak | Time | Comparison |
|---|---:|---:|---|
| Resident | 6.48 GB | 139 s | Reference |
| `stream_tight` | 4.94 GB | 131 s | Identical output frames to resident |

The [manifest](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem/blob/a3029232d32ac0ed6ac5f7b2c7bf7b30df0adbdc/shuttrr.json) retains those figures. The card specifies the earlier [BF16 text encoder revision](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem/tree/709d9c4f88b386a38cb2044b58009912a314e464). Our download uses the later Q8 encoder. In a separate resident comparison the publisher measured 6.03 GB MLX peak, 30.6 dB PSNR and 0.969 SSIM between one Q8 and BF16 clip. Those differences matter when comparing across quantizations. A match between two executions of the same Q8 model tests the loader and execution order.

None of these measurements predicts total worker footprint, SSD throughput or wall time on the M1 Pro. The local path includes fresh text encoding, a different block reader, stage teardown and MP4 export. The local controls compare the same quantized weights with only DiT residency varied.

## Alternatives screened before downloading weights

Sizes refer to artifacts unless the column explicitly says RAM or VRAM. Publisher VRAM targets on discrete GPUs exclude some host allocations. A small artifact alone provides no evidence that a full request fits the 8 GB ceiling.

| Source and license | Relevant evidence | Decision |
|---|---|---|
| [Wan-AI Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B), Apache-2.0 | The original recipe cites 8.19 GB VRAM. Its reference pack uses a separate umT5 encoder, DiT and VAE. | Keep as the architecture reference. LowMem avoids downloading and converting the original roughly 17.5 GB of source tensors. |
| [Apple MLX Wan example](https://github.com/ml-explore/mlx-examples/blob/main/video/wan2.1/README.md), [MIT](https://github.com/ml-explore/mlx-examples/blob/main/LICENSE) | About 10 GB RAM for unquantized 1.3B and 81 frames in the example. [Loader](https://github.com/ml-explore/mlx-examples/blob/main/video/wan2.1/wan/utils.py) uses the official weight layout. The [pipeline](https://github.com/ml-explore/mlx-examples/blob/main/video/wan2.1/wan/pipeline.py) constructs the DiT and VAE. | Useful reference. The loader would need an adapter for LowMem's quantized shards and explicit per-block storage reads. |
| [Wan 2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), Apache-2.0 | The [official example](https://github.com/Wan-Video/Wan2.2) describes a 24 GB GPU. [MLX-video](https://github.com/Blaizzy/mlx-video/blob/main/mlx_video/models/wan_2/README.md) documents 48 latent channels and a different spatial stride. | Possible future image-to-video path. Requires distinct decoder and conditioning support. The selected 1.3B T2V package has only a decoder. |
| [LTX-Video 2B distilled 0.9.8](https://huggingface.co/Lightricks/LTX-Video/tree/main), [LTXV Open Weights 0.X](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt) | 6.34 GB, or 4.46 GB FP8. The [distilled recipe](https://github.com/Lightricks/LTX-Video/blob/main/configs/ltxv-2b-0.9.8-distilled.yaml) also names a separate text encoder. | Attractive alternative for fewer denoising steps. Its compressed latent layout, encoder and FP8 tensors require a different streaming implementation. No matched sub-8 GB M1 Pro result found. |
| [LTX-Video 13B distilled](https://huggingface.co/Lightricks/LTX-Video/tree/main), same 0.X terms, [Apache-2.0 reference code](https://github.com/Lightricks/LTX-Video) | 28.6 GB or 15.7 GB FP8 for the 0.9.8 distilled weights alone. | Consider after a low-memory path for the 2B family has been demonstrated. |
| [LTX-2](https://huggingface.co/Lightricks/LTX-2) and [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), respective LTX-2 and LTX-2.x community licenses | LTX-2 offers 19B FP8 and NVFP4 variants. [dgrauet's MIT MLX port](https://github.com/dgrauet/ltx-2-mlx) offers disk block streaming for 2.3 and 2.5. It lists about 12 GB for 2.3 INT4 and 47 GB for [2.5 INT4](https://huggingface.co/dgrauet/ltx-2.5-mlx-q4). | Credible streaming alternative if synchronized audio becomes important. A 16 GB host recommendation does not establish an 8 GB process cap. Text encoding and the audio/video stages need independent validation. |
| [Bernini-R 1.3B INT4 MLX](https://huggingface.co/mlx-community/Bernini-R-1.3B-int4), Apache-2.0 | Wan-derived renderer, 0.8 GB DiT, 10.6 GB umT5, 0.5 GB VAE. Multi-reference support uses segment-aware 3D rotary position embeddings. | Promising for future editing. It needs a different attention path and explicit streaming of its larger encoder. |
| [Wan 2.1 VACE 1.3B MLX](https://huggingface.co/bahae98/Wan2.1-VACE-1.3B-MLX), Apache-2.0 | 4.01 GB BF16 model plus external umT5. The release describes sequential component loading and recommends 32 GB RAM. | Valuable for video masks and source-video conditioning. The published path lacks evidence of a bounded transformer block window on a 16 GB Mac. |

## How weights move through the worker

The [Wan paper](https://arxiv.org/abs/2503.20314) describes a video diffusion transformer and causal video autoencoder. The [LTX-Video paper](https://arxiv.org/abs/2501.00103) explains a different compression and denoising design. These architectures determine the latent geometry and decoding state to preserve. Apple's [LLM in a Flash](https://machinelearning.apple.com/research/efficient-large-language) motivates reducing bytes transferred and grouping nearby storage reads. Here each denoising pass visits every block in order, so the next read is known exactly.

[Shuttrr's Wan pipeline](https://github.com/sarthakrawool/shuttrr/blob/22a8b6c0a2577c2caa465790b948eb7c74da76d6/shutter/families/wan/pipeline.py) sets a window of two and releases the model in `stream_tight`. Its [stream reader](https://github.com/sarthakrawool/shuttrr/blob/22a8b6c0a2577c2caa465790b948eb7c74da76d6/shutter/core/stream.py) keeps MLX operations on the compute thread. [Our adapter](../tools/media_wan.py) reuses the MLX model, quantized linear operations, [UniPC](https://arxiv.org/abs/2302.04867) sampler and decoder while routing tensor reads through the [shared storage layer](../tools/media_stream.py).

1. Gather the distinct umT5 embedding rows needed by the prompts and padding. Read 24 encoder blocks in order. With `stream_projections=false`, positive and negative prompts share packed blocks with independent attention masks. Both modes expand one linear projection at a time with the original BF16 rounding and FP32 product. The default `stream_projections=true` setting fetches individual matrices in call order, caps the MLX encoder at 950 MB and reads the matrices separately for each prompt. This trades extra SSD traffic for smaller read windows. Only prompt embeddings survive into the following stage.
2. Load the small DiT trunk once. For each diffusion step, read all 30 Q8 blocks, prefetch one ahead, evaluate the current block and synchronize before detaching its parameters. The reader coalesces adjacent byte ranges with `preadv` and requests uncached reads on macOS. Conversion into MLX arrays can involve copies.
3. Release DiT and prompt buffers, then load the 293 MB FP32 decoder as one component. Decode the first latent frame and then four output frames per remaining latent frame, preserving causal history. Pipe RGB to FFmpeg. Optional 256 px spatial tiles with 64 px overlap can change boundary pixels. They are explicitly selected.
4. The [supervisor](../tools/media_guard.py) checks host pressure and swap, monitors the process family and stops jobs near the profile cap. [MLX's memory limit](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.set_memory_limit.html) is advisory. Sampled footprint and RSS are separate views. Adding MLX allocation to either would count overlapping unified memory twice. Sampling can miss short peaks.

The [pinned download inventory](../tools/wan-checkpoint.json) totals **7,884,673,851 bytes**, including tokenizer, indices, notices and configuration. The Python environment, source checkout and outputs use additional disk. There is no local model conversion or second full model copy required.

## Checking the hardware result

After `./studio.sh install` and `./studio.sh install-video`, run the following from the repository root, one job at a time, with the other inference workers idle. Choose a new output directory for each run. Each job still undergoes memory, pressure and disk admission.

```sh
prompt='A red fox running through fresh snow in a pine forest, morning light, cinematic'
settings='{"width":512,"height":320,"frames":33,"steps":20,"fps":16,"seed":42,"guidance":5,"vae_tile":true}'
python3 -B tools/media_bench.py video --profile balanced --prompt "$prompt" \
  --params "$settings" --out results/wan-stream
python3 -B tools/media_bench.py video --profile balanced --prompt "$prompt" \
  --params "$settings" --resident-control --out results/wan-control
```

These commands explicitly select tiled VAE after calibration on the M1 Pro. The prior untiled reference stopped during diffusion. Its decoder was never measured. Use the same profile, seed, prompt, guidance and decoding mode for both runs. The control holds only the DiT resident and streams the encoder. A second identical streamed request measures repeat-run behavior. Each job has a fresh process and uncached-read hints, so repetitions alone cannot establish that the physical disk cache was cold or warm.

- Check `report.json` for completion before comparing results. For matching runs, compare `latent_sha256` and `rgb_sha256` before H.264 compression. Watch the videos for subject adherence, coherent motion, temporal artifacts and seams. The hashes cannot assess those qualities.
- A 20-step stream should visit 600 DiT blocks. As a layout check, 51,557,504 trunk bytes plus 600 × 49,400,320 bytes yields 29,691,749,504 logical DiT bytes. This calculation excludes the encoder, decoder and headers. Check measured process read counters separately. System disk counters also include unrelated applications.
- Compare end-to-end and per-stage times, sampled process peaks, MLX peak, swap changes, compression and pressure. The [tiny-model tests](../tests/test_media_wan.py) check exact Q8 umT5 parity against the upstream forward and two-layer streamed versus resident DiT parity with and without classifier-free guidance. Those fixtures do not exercise the full tokenizer, real VAE, sustained disk traffic or full-resolution quality.

## Attribution and distribution

The local installer pins the [unofficial Apache-2.0 MLX conversion](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem/tree/a3029232d32ac0ed6ac5f7b2c7bf7b30df0adbdc) with its original LICENSE and [NOTICE](https://huggingface.co/SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem/blob/a3029232d32ac0ed6ac5f7b2c7bf7b30df0adbdc/NOTICE). It retains [Shuttrr's MIT license](https://github.com/sarthakrawool/shuttrr/blob/22a8b6c0a2577c2caa465790b948eb7c74da76d6/LICENSE) and [Prince Canuma's MIT mlx-video notice](https://github.com/sarthakrawool/shuttrr/blob/22a8b6c0a2577c2caa465790b948eb7c74da76d6/shutter/families/wan/model/LICENSE.mlx-video). [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) has a BSD-2-Clause wrapper. The executable with libx264 has separate [FFmpeg licensing conditions](https://ffmpeg.org/legal.html). This setup installs dependencies locally and does not redistribute their binaries or the model weights.
