# Third-party notices

This repository provides integration code and scripts for independently maintained projects. Model checkpoints, package installations and prebuilt inference engines are downloaded separately. Review the upstream terms for the components you choose.

| Component | Use in this repository | Notices |
|---|---|---|
| [llama.cpp and GGML](https://github.com/ggml-org/llama.cpp/tree/b13098) | The native integration applies graph, verification, scheduling and Metal changes to a pinned source archive at build time. | [MIT](../llama.cpp.LICENSE) |
| [qwen4m1](https://github.com/semsturgut/qwen4m1/tree/c21e1663c9a51c0ae3fc770c61645f47c4341eeb) and Splash-M1 | The alternate server uses pinned releases. The optional [Inkling trial builder](../../tools/prepare_inkling_trial.py) changes prefill arena grouping and KV page calculations. The [diagnostic builder](../../tools/inkling_diagnostics.py) adds timing and expert storage counters. These are local modifications. | [Apache 2.0](qwen4m1/LICENSE) and [upstream third-party notices](qwen4m1/THIRD_PARTY_NOTICES) |
| [Shuttrr](https://github.com/sarthakrawool/shuttrr) and its MLX Video integration | The [Wan adapter](../../tools/media_wan.py) streams indexed weights and controls evaluation and release by stage. | [Shuttrr MIT](shuttrr.LICENSE) and [MLX Video MIT](mlx-video.LICENSE) |
| [Anionex Unlimited-SVG MLX](https://github.com/Anionex/unlimited-svg-mlx) | The [Q8 adapter](../../tools/media_anionex.py) changes how the encoder and routed experts are loaded, and validates the generated canvas. | [MIT](anionex.LICENSE) |
| [Apple MLX-LM](https://github.com/ml-explore/mlx-lm) | The Nexora decoder uses indexed layer reads. | [MIT notice in the adapter](../../tools/media_nexora.py) |

See [model switching](../switching.md), [video research](../media-video-research.md) and [SVG research](../media-svg-research.md) for model sources, installation requirements and upstream licensing information. The notices above apply to their respective third-party components.
