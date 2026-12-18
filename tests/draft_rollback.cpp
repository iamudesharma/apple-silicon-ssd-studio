// Test the actual DFlash2 proposal path after rolling back two equal-length
// verification batches with different rejected tails. This supplements the
// target-only serial and clean-prefix comparisons in rollback.cpp.
#include "speculative.h"
#include "llama-context.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace {
constexpr int width = 5;
constexpr int hidden = 2048, vocab = 248320;
using Floats = std::vector<float>;

void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

void position(llama_context * ctx, int next) {
    require(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == next - 1,
            "wrong sequence position");
}

void trim(llama_context * ctx, int next) {
    require(llama_memory_seq_rm(llama_get_memory(ctx), 0, next, -1), "rollback refused");
    position(ctx, next);
}

void finite(const Floats & data) {
    require(!data.empty() && std::all_of(data.begin(), data.end(),
            [](float x) { return std::isfinite(x); }), "invalid model output");
}

bool identical(const Floats & a, const Floats & b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
}

// A shared device chunk remains allocated in both schedulers but is charged
// only to the target. Reject a silent fallback to independent scratch.
size_t metal_scratch(llama_context * ctx, bool charged) {
    const auto accounting = ctx->memory_breakdown();
    auto sched = ctx->get_sched();
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        auto backend = ggml_backend_sched_get_backend(sched, i);
        auto type = ggml_backend_sched_get_buffer_type(sched, backend);
        if (std::strcmp(ggml_backend_buft_name(type), "MTL0")) continue;
        size_t size = ggml_backend_sched_get_buffer_size(sched, backend);
        require(size && accounting.at(type).compute == (charged ? size : 0),
                "unexpected shared Metal scratch accounting");
        return size;
    }
    throw std::runtime_error("MTL0 unavailable");
}

struct Result {
    llama_tokens initial, next;
    Floats accepted_features, follow_features, follow_logits, selector;
    llama_token correction;
};

struct Pair {
    llama_context * target;
    llama_context * draft;
    common_speculative_ptr spec;
    int top_k;

    Pair(llama_context * t, llama_context * d) : target(t), draft(d) {
        common_params_speculative p;
        p.types = {COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2};
        p.draft.ctx_tgt = t;
        p.draft.ctx_dft = d;
        p.draft.n_max = width;
        p.draft.n_min = 1;
        p.draft.p_min = 0;
        p.draft.probabilistic = false;
        spec.reset(common_speculative_init(p, 1));
        require(spec && common_speculative_n_max(spec.get()) == width, "DFlash2 unavailable");
        top_k = llama_model_dflash_selector_top_k(llama_get_model(draft));
        require(top_k > 0 && top_k <= 44, "invalid selector width");
        const auto & taps = t->get_cparams().embeddings_layer_inp;
        for (int layer : {20,24,28,32,36})
            require(taps.at(layer) == LLAMA_TAP_QWEN4_ATTN, "missing attention-mixer tap");
        require(llama_supports_embd_row(draft), "device injection disabled");
        auto * features = target->get_layer_inp_dev();
        require(features && features->type == GGML_TYPE_F32 && features->ne[0] == 5*hidden &&
                ggml_is_contiguous(features) &&
                !std::strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(features->buffer)), "MTL0"),
                "invalid target device feature buffer");
    }

    // Inject all rows, including the suffix, before pruning either model.
    void evaluate(const llama_tokens & ids, int start) {
        common_batch b(target);
        for (auto token : ids) b.add(token, start + b.size(), 0, true);
        require(llama_process(target, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "target decode failed");
        require(common_speculative_process(spec.get(), b), "device feature injection failed");
        position(target, start + b.size());
        position(draft, start + b.size());
    }

    llama_token best(int i) const {
        const float * p = llama_get_logits_ith(target, i);
        require(p, "missing target logits");
        return llama_token(std::max_element(p, p + vocab) - p);
    }

    Floats taps(int n) const {
        llama_synchronize(target);
        llama_synchronize(draft);
        Floats out(size_t(n) * 5 * hidden);
        ggml_backend_tensor_get(target->get_layer_inp_dev(), out.data(), 0, out.size()*sizeof(float));
        finite(out);
        require(std::any_of(out.begin(), out.end(), [](float x) { return x != 0; }), "empty taps");
        return out;
    }

    llama_token reset(const llama_tokens & prompt) {
        for (auto * ctx : {target, draft}) {
            llama_synchronize(ctx);
            llama_memory_clear(llama_get_memory(ctx), true);
        }
        evaluate(prompt, 0);
        common_speculative_begin(spec.get(), 0, prompt);
        return best(int(prompt.size()) - 1);
    }

    llama_tokens propose(const llama_tokens & history, llama_token anchor, Floats * scores = nullptr) {
        llama_tokens ids;
        auto & req = common_speculative_get_draft_params(spec.get(), 0);
        req = {};
        req.drafting = true;
        req.n_max = width;
        req.pos0 = llama_pos(history.size());
        req.id_last = anchor;
        req.prompt = &history;
        req.result = &ids;
        common_speculative_draft(spec.get());
        req = {};
        require(ids.size() == width, "incomplete DFlash2 proposal");
        if (scores) {
            const float * lattice = llama_get_embeddings_nextn(draft);
            require(lattice, "missing DFlash2 selector output");
            // Ignore the anchor and padding. Keep candidate IDs and all pair scores.
            for (int i = 1; i <= width; ++i) {
                auto row = lattice + i*hidden;
                scores->insert(scores->end(), row, row + top_k*(1 + top_k));
            }
            finite(*scores);
        }
        // The server drops temporary mask rows before injecting verified features.
        trim(draft, int(history.size()));
        return ids;
    }

    Result trial(llama_tokens history, const llama_tokens & greedy, int accepted, llama_token poison) {
        Result out;
        const int start = int(history.size()), kept = accepted + 1;
        require(reset(history) == greedy.front(), "changed prompt anchor");
        out.initial = propose(history, greedy.front());

        // Force the acceptance boundary independent of the draft's quality.
        // The second proposal below is unmodified and consumed by the target.
        llama_tokens block(greedy.begin(), greedy.begin() + kept);
        block.resize(width + 1, poison);
        evaluate(block, start);
        for (int i = 0; i < accepted; ++i) require(best(i) == block[i+1], "prefix rejected");
        out.correction = best(accepted);
        require(out.correction == greedy.at(kept) && out.correction != poison, "unexpected correction");
        out.accepted_features = taps(kept);
        common_speculative_accept(spec.get(), 0, accepted);
        history.insert(history.end(), block.begin(), block.begin() + kept);
        trim(target, start + kept);
        trim(draft, start + kept);

        out.next = propose(history, out.correction, &out.selector);
        llama_tokens follow{out.correction};
        follow.insert(follow.end(), out.next.begin(), out.next.end());
        evaluate(follow, start + kept);
        out.follow_features = taps(width + 1);
        for (int i = 0; i <= width; ++i) {
            const float * logits = llama_get_logits_ith(target, i);
            require(logits, "missing follow-up logits");
            out.follow_logits.insert(out.follow_logits.end(), logits, logits + vocab);
        }
        finite(out.follow_logits);
        require(metal_scratch(target, true) == metal_scratch(draft, false), "scratch size mismatch");
        return out;
    }
};

void exercise(const char * main_path, const char * draft_path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    llama_model_ptr model(llama_model_load_from_file(main_path, mp));
    llama_model_ptr sidecar(llama_model_load_from_file(draft_path, mp));
    require(model && sidecar && llama_model_n_embd(model.get()) == hidden &&
            llama_model_n_embd(sidecar.get()) == hidden &&
            llama_model_dflash_variant(sidecar.get()) == LLAMA_DFLASH_VARIANT_DFLASH2, "wrong model pair");
    auto * v = llama_model_get_vocab(model.get());
    require(llama_vocab_n_tokens(v) == vocab, "wrong vocabulary");
    auto p = llama_context_default_params();
    p.n_ctx = 512;
    p.n_batch = p.n_ubatch = 32;
    p.n_seq_max = 1;
    p.n_threads = p.n_threads_batch = 6;
    p.n_rs_seq = width;
    llama_context_ptr target(llama_init_from_model(model.get(), p));
    require(target && llama_n_rs_seq(target.get()) == width, "target rollback unavailable");
    p.ctx_other = target.get();
    p.n_rs_seq = 0;
    llama_context_ptr draft(llama_init_from_model(sidecar.get(), p));
    require(bool(draft), "draft context unavailable");
    Pair pair(target.get(), draft.get());
    auto prompt = common_tokenize(v, "1, 2, 3, 4,", true, true);
    require(prompt.size() > 2 && prompt.size() <= 32, "wrong prompt length");
    llama_tokens greedy{pair.reset(prompt)};
    for (int i = 0; i < 3; ++i) {
        pair.evaluate({greedy.back()}, int(prompt.size()) + i);
        greedy.push_back(pair.best(0));
    }
    for (int accepted : {0, 2}) {
        const llama_token correct = greedy.at(accepted + 1);
        const auto eos = llama_vocab_eos(v);
        require(eos >= 0 && eos < vocab, "missing EOS");
        auto a = pair.trial(prompt, greedy, accepted, correct == eos ? 1 : eos);
        auto b = pair.trial(prompt, greedy, accepted, correct == 2 ? 3 : 2);
        require(a.initial == b.initial, "initial proposal changed");
        require(identical(a.accepted_features, b.accepted_features), "accepted device features changed");
        require(a.next == b.next, "draft proposal changed after rollback");
        require(identical(a.selector, b.selector), "draft selector changed after rollback");
        require(identical(a.follow_features, b.follow_features), "follow-up device features changed");
        require(identical(a.follow_logits, b.follow_logits), "follow-up target logits changed");
    }
    std::printf("{\"drafts\":5,\"accept_counts\":[0,2],\"rollbacks_per_context\":4,"
                "\"device_taps\":[20,24,28,32,36],\"shared_mtl0\":true,\"selector_top_k\":%d,"
                "\"followup_rows_compared\":12,\"passed\":true}\n", pair.top_k);
}
} // namespace

int main(int argc, char ** argv) try {
    require(argc == 3, "usage: q4-draft-rollback first-shard.gguf DFlash2.gguf");
    for (auto key : {"Q4_STREAM", "Q4_METAL", "Q4_HANDOFF", "Q4_SPLIT_READS", "Q4_PIPELINE",
                     "Q4_PAIR", "Q4_COMPACT", "Q4_PROJECT", "Q4_QUADS", "Q4_OVERLAP", "Q4_DFLASH",
                     "Q4_SHARE_SCRATCH", "Q4_VERIFY_MV", "LLAMA_DFLASH_DEV"}) setenv(key, "1", 1);
    for (auto key : {"Q4_TRIPLE", "Q4_GROUP_EXPERTS"}) unsetenv(key);
    setenv("Q4_TILE", "8", 1);
    setenv("Q4_DENSE", "511", 1);
    setenv("Q4_MEMORY_MIB", "6144", 1);
    setenv("Q4_CACHE_MIB", getenv("Q4_TEST_CACHE") ? getenv("Q4_TEST_CACHE") : "2048", 1);
    setenv("Q4_CONTEXT", "512", 1);
    setenv("Q4_PREFETCH", "8", 1);
    setenv("Q4_READERS", "6", 1);
    ggml_backend_load_all();
    llama_backend_init();
    exercise(argv[1], argv[2]);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "draft rollback: %s\n", e.what());
    return 1;
}
