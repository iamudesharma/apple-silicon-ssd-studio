# Apple Neural Engine tests on the M1 Pro

**This Mac has an available 16-core Apple Neural Engine (ANE).** The [device query](../tests/devices.mm) asked Core ML for its devices and current availability. Both [the first inventory](../results/optimized/devices.json) and [the repeat](../results/optimized/devices-recheck.json) list the ANE, the Apple M1 Pro GPU and the CPU.

The server continues to use Metal for its GPU work. The tests below found a way to schedule a Core ML branch alongside Metal during prompt processing. They found no speed or parity case for moving single-token generation to the ANE.

## Which devices can run the model?

Apple's [Core ML compute units](https://developer.apple.com/documentation/coreml/mlcomputeunits?language=objc) let an app allow all devices, CPU with GPU, CPU with ANE, or CPU alone. There is no public ANE-only selection in this API. Allowing all devices lets the OS choose. For a split implementation the application can submit its own Metal commands and separately call Core ML with CPU and ANE allowed.

[MLComputePlanDeviceUsage](https://developer.apple.com/documentation/coreml/mlcomputeplandeviceusage) reports preferred and supported devices for each operation. The results below use **preferred placement** and measured call latency. No hardware utilization counters were collected. The plan does not establish how much time the ANE spent busy or whether the GPU and ANE executed simultaneously.

This engine's custom Metal functions decode packed GGUF blocks directly from changing SSD cache slots. Selecting a Core ML compute unit cannot retarget those functions. The experiment exported only two static portions of layer zero, using the [channels-first layout and 1×1 convolutions described by Apple](https://machinelearning.apple.com/research/neural-engine-transformers). The router, dynamic top-eight expert reads, Engram and recurrent state stayed outside the export. Neither experiment replaced weights in the server.

## Measurements

The [exporter](../tools/ane_model.py) used the actual Q8_0 shared expert plus its FP32 gate, and separately the Q4_K recurrent QKV/gate projection with 2,048 inputs and 12,288 outputs. It dequantized these weights, built FP16 Core ML programs and generated a deterministic FP32 input for each shape. Error is the L2 norm of the difference divided by the reference norm, relative to FP32 matrix operations on the same dequantized GGUF weights. This measures a layer output on synthetic activations. It cannot predict an answer accuracy percentage.

The [native test](../tests/ane.mm) compiled and loaded each model outside the timer, warmed it for 10 calls and measured 60 synchronous predictions. Entries give the median call time in milliseconds and the preferred device for the convolution operations. Input/output casts may use the CPU.

| Branch | Tokens | CPU only | CPU + GPU | CPU + ANE | All allowed | Relative error with CPU + ANE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Shared expert](../results/optimized/ane.jsonl) | 1 | 0.083 CPU | 0.083 CPU | 0.084 CPU | 0.071 CPU | 0.844% |
| Shared expert | 32 | 0.183 CPU | 0.153 CPU | 0.384 ANE | 0.376 ANE | 4.452% |
| [QKV/gate](../results/optimized/ane-qkv.jsonl) | 1 | 0.657 CPU | 0.689 GPU | 1.418 ANE | 1.410 ANE | 0.081% |
| QKV/gate | 32 | 0.784 CPU | 0.793 CPU | 1.311 ANE | 1.327 ANE | 0.080% |

The [QKV repeat](../results/optimized/ane-qkv-2.jsonl) gave 0.696 ms with CPU + GPU allowed and 1.425 ms with CPU + ANE allowed for one token. The one-token GPU-preferred output had 0.030% relative error. In the 32-token shared expert case the CPU-preferred output had 0.916% error. The native server consumes packed matrices within a larger graph, so the Core ML measurements cannot be directly substituted into its token timings.

## Running both branches together

The [paired test](../tests/overlap.hpp) used layer zero's real packed experts 0 through 7, fixed routing weights and the same input as the shared expert. For the overlap schedule it submitted the first group of up to four routed rows on Metal, called Core ML, waited for Metal and drained remaining groups. The serial schedule finished all routed work first. Each condition used four warmups and 24 timed samples, alternating order. These are median wall times with weights resident. The timers exclude SSD reads, routing, transposition, merging outputs and the rest of the graph.

| Trial | Tokens | Preferred shared device with CPU + ANE | Metal routed alone, ms | Both serial, ms | Both overlapped, ms |
| --- | ---: | --- | ---: | ---: | ---: |
| [First](../results/optimized/ane-paired.jsonl) | 1 | CPU | 0.567 | 0.771 | 0.548 |
| [Repeat](../results/optimized/ane-paired-2.jsonl) | 1 | CPU | 0.401 | 0.532 | 0.426 |
| First | 32 | ANE | 8.511 | 9.543 | 8.506 |
| Repeat | 32 | ANE | 8.885 | 9.411 | 8.812 |

The two 32-token runs saved 1.04 and 0.60 ms against serial Core ML plus Metal. Some medians were slightly below the routed-only control, which illustrates run-to-run noise. The routed Metal results matched bit for bit across schedules. The exported shared output still differed from the reference. The comparison does not establish an improvement over the existing end-to-end Metal server. Adding FP16 copies would also consume memory. The [full-model benchmarks](../results/optimized/REPORT.md) contain no Core ML work.

## Reproduction

The inventory and measurement binaries are optional CMake targets. The exporter uses a separate Python environment. Run in the prepared checkout with a macOS 15+ SDK and OS, with the inference server stopped. Use a new output directory for each export. The exporter refuses to overwrite an existing fixture.

```sh
cmake --build build --target q4-devices q4-ane -j 3
build/bin/q4-devices
uv venv --cache-dir build/ane-cache --python 3.11 build/ane-test-env
uv pip install --cache-dir build/ane-cache --python build/ane-test-env/bin/python 'coremltools==9.0' 'numpy==1.26.4'
build/ane-test-env/bin/python tools/ane_model.py build/test-shared
build/ane-test-env/bin/python tools/ane_model.py --qkv build/test-qkv
build/bin/q4-ane "$PWD/build/test-shared" models/*00001-of-00002.gguf
build/bin/q4-ane "$PWD/build/test-qkv"
```

Omit the first shard argument on the shared test to measure Core ML in isolation. The model exports live under the ignored build directory. No global Python installation or inference configuration change is required.
