#pragma once
#include "ggml.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model_loader;
struct llama_model;
void q4_idle_pressure(llama_model * model);
struct q4_chain;

namespace q4 {
constexpr size_t MiB = 1024*1024;
constexpr unsigned K = 8;
constexpr unsigned PromptDepth = 8; // storage maximum, runtime default remains four
using Route = std::array<int32_t, K>;
using Scores = std::array<float, K>;

struct Tensor {
    int fd = -1;
    uint64_t offset = 0;
    ggml_type type = GGML_TYPE_F32;
    unsigned cols = 0, rows = 0;
    size_t rowBytes() const { return ggml_row_size(type, cols); }
    size_t bytes() const { return rowBytes()*rows; }
};
struct Layer {
    Tensor gate, up, down;
    size_t bytes() const { return gate.bytes()+up.bytes()+down.bytes(); }
};
struct Memory {
    uint8_t * data = nullptr;
    virtual ~Memory() = default;
};
using Group = std::array<Memory *, K>;
struct Compute {
    virtual ~Compute() = default;
    virtual std::unique_ptr<Memory> allocate(size_t bytes) = 0;
    virtual void run(const Layer &, const Group &, const float *, const Scores &, float *) = 0;
    virtual void retire() {}
    // Failure or teardown only. Fence submitted work without touching caller outputs.
    virtual void cancelPending() noexcept {}
    virtual uint64_t metalBytes() const { return 0; }
    virtual void enqueue(const Layer &,const Group &,const float *,const Scores &,float *) = 0;
    virtual bool tryBatchHandoff(const Layer &,const Group *,const float *,const Scores *,
                                 float *,unsigned) { return false; }
    virtual void flush() {}
    virtual void prepare(const Layer &) {}
    virtual bool continuation(q4_chain &,const Layer &,const std::array<Memory *,256> &) { return false; }
};
std::unique_ptr<Compute> cpu();
std::unique_ptr<Compute> metal();
double checkDelta();
int thermalState();
void expand(ggml_type type, const uint8_t * row, unsigned n, float * out);

struct Config {
    size_t budget = 9536*MiB, cache = 6976*MiB, dense = 0;
    unsigned threads = 6, predict = K, context = 4096;
    bool gpu = true;
    bool splitReads = false, pipeline = false, compact = false;
    unsigned queueDepth = 4;
    bool routePlan = false, batchHandoff = false;
    static Config environment();
};
struct Stats {
    std::array<uint64_t,40> layerRows{};
    uint64_t requests = 0, hits = 0, predictions = 0, useful = 0, joined = 0;
    uint64_t expertBytes = 0, pleBytes = 0, tokenBytes = 0, rows = 0, evictions = 0;
    uint64_t peakMetal = 0, wired = 0, available = 0, swapUsed = 0, cpuUs = 0;
    int thermal = 0;
    uint64_t peakRSS = 0, peakFootprint = 0, peakCache = 0, compressed = 0;
    uint64_t readBytes = 0, startupReadBytes = 0;
    uint64_t combined = 0, pipelined = 0;
    uint64_t plannedLayers = 0, plannedRows = 0, queueFlushes = 0;
    uint64_t batchHandoffs = 0, batchHandoffRows = 0;
    uint64_t attempts = 0, paired = 0;
    uint64_t swapouts = 0, capacity = 0, cache = 0;
    int64_t swapins = -1;
    double waitSeconds = 0, ioSeconds = 0, computeSeconds = 0;
    std::string json() const;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    // Duplicates descriptors. File offsets refer to original GGUF bytes.
    Engine(Config, std::vector<Layer>, Tensor ple, unsigned experts, Tensor tokens = {});
    ~Engine();
    void moe(unsigned layer, const Route &, const Scores &, const float * x, float * out,
             const Route * nextToken = nullptr, bool prompt = false,
             const int32_t * following = nullptr, size_t count = 0);
    bool tryPlan(unsigned layer,const int32_t * ids,const float * weights,
                 const float * x,float * out,size_t rows);
    void gather(const int32_t * ids, size_t n, float * out, bool tokens = false);
    Stats stats();
    void trim(size_t slots);
    void idle();
    bool continuation(q4_chain &,unsigned layer,bool completed);
    struct Node { Engine * engine; unsigned layer; };
    std::vector<Node> nodes;
    unsigned headDim, tokenDim;
};
bool enabled();
std::shared_ptr<Engine> attach(llama_model_loader &, unsigned layers, unsigned hidden,
                               unsigned ff, unsigned experts, unsigned used, unsigned headDim);
ggml_tensor * routed(Engine &, ggml_context *, int il, ggml_tensor * x,
                     ggml_tensor * ids, ggml_tensor * weights);
ggml_tensor * lookup(Engine &, ggml_context *, ggml_tensor * ids, bool tokens = false);
} // namespace q4
