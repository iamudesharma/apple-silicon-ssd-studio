// Exercise the Qwen4 target verifier without running a draft model. Derive
// candidate IDs from serial greedy decoding, then change the rejected suffix.
// A different rejected suffix of the SAME width must have no effect, including
// on the next batch's DFlash feature rows and logits.
#include "llama.h"
#include "llama-ext.h"
#include "ggml-backend.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Tokens = std::vector<llama_token>;
using Floats = std::vector<float>;
constexpr int vocab = 248320;
constexpr int hidden = 2048;

struct Row {
    Floats logits, features;
    llama_token top() const {
        return llama_token(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
};
using Trace = std::vector<Row>;

void check(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}

int integer(const char * text) {
    int value = 0;
    auto end = text + std::strlen(text);
    auto result = std::from_chars(text, end, value);
    check(result.ec == std::errc() && result.ptr == end, "invalid draft length");
    return value;
}

struct Decoder {
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    std::vector<int> taps;
    llama_pos next = 0;

    Decoder(llama_model * model, unsigned depth, const llama_model * draft = nullptr) {
        auto p = llama_context_default_params();
        p.n_ctx = 512;
        p.n_batch = p.n_ubatch = 32;
        p.n_seq_max = 1;
        p.n_threads = p.n_threads_batch = 6;
        p.n_rs_seq = depth;
        ctx.reset(llama_init_from_model(model, p));
        check(ctx && llama_n_rs_seq(ctx.get()) == depth, "recurrent rollback unavailable");
        if (draft) {
            const auto n = llama_model_target_layer_ids_n(draft);
            const auto * ids = llama_model_target_layer_ids(draft);
            check(n && n <= 40 && ids, "missing DFlash2 target layers");
            for (unsigned j = 0; j < n; ++j) {
                check(ids[j] >= 0 && ids[j] < 40 &&
                      std::find(taps.begin(), taps.end(), ids[j]) == taps.end(),
                      "bad DFlash2 target layer");
                taps.push_back(ids[j]);
            }
            llama_configure_dflash_taps(ctx.get(), draft);
        } else if (depth) {
            taps = {1, 19, 39}; // representative host-side mean features
            for (int lid : taps) llama_set_embeddings_layer_inp(ctx.get(), lid, true);
        }
        batch.reset(llama_batch_ext_init(ctx.get()));
        check(bool(batch), "batch allocation failed");
    }
    void reset() {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        next = 0;
    }
    void reject(int count) {
        auto mem = llama_get_memory(ctx.get());
        check(count > 0 && count <= int(llama_n_rs_seq(ctx.get())), "invalid rollback length");
        check(llama_memory_seq_rm(mem, 0, next - count, -1), "rollback refused");
        next -= count;
        check(llama_memory_seq_pos_max(mem, 0) == next - 1, "incorrect rollback position");
    }
    Trace run(const Tokens & input, bool prefill = false) {
        check(!input.empty() && input.size() <= 32, "bad input length");
        llama_batch_ext_clear(batch.get());
        const int first = prefill ? int(input.size()) - 1 : 0;
        for (int i = 0; i < int(input.size()); ++i) {
            llama_pos pos = next + i;
            check(llama_batch_ext_add_token(batch.get(), 0, input[i]) == i &&
                  llama_batch_ext_set_pos(batch.get(), i, &pos) &&
                  llama_batch_ext_set_output_logits(batch.get(), i, i >= first), "batch setup failed");
        }
        check(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
        next += llama_pos(input.size());
        check(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == next - 1, "incorrect end position");
        Trace rows;
        for (int i = first; i < int(input.size()); ++i) {
            auto * data = llama_get_logits_ith(ctx.get(), i);
            check(data, "missing logits");
            Row row;
            row.logits.assign(data, data + vocab);
            for (int lid : taps) {
                auto * base = llama_get_embeddings_layer_inp(ctx.get(), lid);
                check(base, "missing DFlash target features");
                auto * f = base + i * hidden;
                row.features.insert(row.features.end(), f, f + hidden);
            }
            check(row.features.size() == taps.size() * hidden, "target feature length mismatch");
            for (float x : row.logits) check(std::isfinite(x), "invalid logits");
            for (float x : row.features) check(std::isfinite(x), "invalid features");
            rows.push_back(std::move(row));
        }
        return rows;
    }
};

struct Comparison {
    size_t rows = 0, matches = 0, changed = 0, changed_features = 0;
    double max_kl = 0, max_abs = 0;

    void add(const Row & ref, const Row & test, bool compare_features = false) {
        ++rows;
        auto a = ref.top(), b = test.top();
        matches += a == b;
        double sa = 0, sb = 0, delta = 0;
        for (int i = 0; i < vocab; ++i) {
            double x = ref.logits[i] - double(ref.logits[a]);
            double y = test.logits[i] - double(test.logits[b]);
            sa += std::exp(x);
            sb += std::exp(y);
            delta += std::exp(x) * (x - y);
            changed += std::memcmp(&ref.logits[i], &test.logits[i], sizeof(float)) != 0;
            max_abs = std::max(max_abs, std::abs(double(ref.logits[i]) - test.logits[i]));
        }
        max_kl = std::max(max_kl, delta / sa + std::log(sb / sa));
        if (compare_features) {
            check(!ref.features.empty() && ref.features.size() == test.features.size(), "feature shape changed");
            for (size_t i = 0; i < ref.features.size(); ++i)
                changed_features += std::memcmp(&ref.features[i], &test.features[i], sizeof(float)) != 0;
        }
    }
    bool valid() const { return rows && rows == matches && max_kl < 1e-3; }
    void print() const {
        std::printf("{\"rows\":%zu,\"top1_matches\":%zu,\"changed_logits\":%zu,"
                    "\"max_abs\":%.9g,\"max_kl\":%.9g}", rows, matches, changed, max_abs, max_kl);
    }
};

// The prefix contains the anchor plus the accepted drafts. The correction
// or bonus token is predicted by its last output and begins the next batch.
Trace verify(Decoder & d, const Tokens & prompt, const Tokens & serial, Tokens block, int keep) {
    d.reset();
    check(d.run(prompt, true).front().top() == block.front(), "anchor changed");
    auto rows = d.run(block);
    int accepted = 0;
    while (accepted + 1 < int(block.size()) && rows[accepted].top() == block[accepted + 1])
        ++accepted;
    check(accepted + 1 == keep, "target accepted a different prefix");
    if (int(block.size()) > keep) d.reject(int(block.size()) - keep);
    rows.resize(keep);
    check(rows.back().top() == serial.at(keep), "correction or bonus token changed");
    auto correction = d.run({rows.back().top(), serial.at(keep + 1)});
    for (auto & row : correction) rows.push_back(std::move(row));
    auto last = d.run({serial.at(keep + 2)});
    rows.push_back(std::move(last.front()));
    return rows;
}

int exercise(llama_model * model, int drafts, const llama_model * draft) {
    const auto * v = llama_model_get_vocab(model);
    check(llama_vocab_n_tokens(v) == vocab && llama_model_n_embd(model) == hidden, "unexpected model");
    auto eos = llama_vocab_eos(v);
    check(eos >= 0 && eos < vocab, "missing EOS token");
    const char * text = "1, 2, 3, 4,";
    Tokens prompt(32);
    int n = llama_tokenize(v, text, int(std::strlen(text)), prompt.data(), int(prompt.size()), true, true);
    check(n > 2 && n <= 32, "prompt tokenization failed");
    prompt.resize(n);
    Tokens tokens;
    Trace serial;
    {
        Decoder base(model, 0);
        base.reset();
        auto first = base.run(prompt, true);
        tokens.push_back(first.front().top());
        for (int i = 0; i < drafts + 4; ++i) {
            auto out = base.run({tokens.back()});
            tokens.push_back(out.front().top());
            serial.push_back(std::move(out.front()));
        }
    }
    Decoder target(model, drafts, draft);
    Comparison serial_cmp, clean_cmp, suffix_cmp;
    for (int accepted : {0, drafts / 2, drafts}) {
        const int keep = accepted + 1;
        Tokens clean(tokens.begin(), tokens.begin() + keep);
        auto expected = verify(target, prompt, tokens, clean, keep);
        for (size_t i = 0; i < expected.size(); ++i) serial_cmp.add(serial[i], expected[i]);
        if (accepted == drafts) continue;
        Tokens poisoned = clean, alternate = clean;
        for (int i = keep; i <= drafts; ++i) {
            const auto bad = tokens[i] == eos ? 1 : eos;
            auto other = (tokens[i] + 1) % vocab;
            if (other == bad) other = (other + 1) % vocab;
            poisoned.push_back(bad);
            alternate.push_back(other);
        }
        auto a = verify(target, prompt, tokens, poisoned, keep);
        auto b = verify(target, prompt, tokens, alternate, keep);
        for (size_t i = 0; i < expected.size(); ++i) {
            clean_cmp.add(expected[i], a[i]);
            clean_cmp.add(expected[i], b[i]);
            suffix_cmp.add(a[i], b[i], true);
        }
    }
    bool pass = serial_cmp.valid() && clean_cmp.valid() && suffix_cmp.valid() &&
                !suffix_cmp.changed && !suffix_cmp.changed_features;
    std::printf("{\"drafts\":%d,\"accept_counts\":[0,%d,%d],\"rollbacks\":4,"
                "\"vocab\":%d,\"sidecar_metadata\":%s,\"taps\":[",
                drafts, drafts / 2, drafts, vocab, draft ? "true" : "false");
    for (size_t j = 0; j < target.taps.size(); ++j)
        std::printf("%s%d", j ? "," : "", target.taps[j]);
    std::printf("],\"feature_width\":%zu,\"vs_serial\":", target.taps.size() * hidden);
    serial_cmp.print();
    std::printf(",\"vs_clean_prefix\":");
    clean_cmp.print();
    std::printf(",\"same_width_tails\":");
    suffix_cmp.print();
    std::printf(",\"changed_tail_features\":%zu,\"passed\":%s}\n",
                suffix_cmp.changed_features, pass ? "true" : "false");
    return pass ? 0 : 2;
}
} // namespace

int main(int argc, char ** argv) try {
    check(argc >= 2 && argc <= 4, "usage: q4-rollback first-shard.gguf [draft_count [dflash2.gguf]]");
    const int drafts = argc >= 3 ? integer(argv[2]) : 3;
    check(drafts >= 2 && drafts <= 15, "expected 2 to 15 drafts");
    for (auto key : {"Q4_STREAM", "Q4_METAL", "Q4_HANDOFF", "Q4_SPLIT_READS", "Q4_PIPELINE",
                     "Q4_PAIR", "Q4_COMPACT", "Q4_PROJECT", "Q4_QUADS", "Q4_STATS", "Q4_OVERLAP"})
        setenv(key, "1", 1);
    unsetenv("Q4_TRIPLE");
    setenv("Q4_TILE", "8", 1);
    setenv("Q4_DENSE", getenv("Q4_TEST_DENSE") ? getenv("Q4_TEST_DENSE") : "511", 1);
    setenv("Q4_MEMORY_MIB", "6144", 1);
    setenv("Q4_CACHE_MIB", getenv("Q4_TEST_CACHE") ? getenv("Q4_TEST_CACHE") : "2048", 1);
    setenv("Q4_CONTEXT", "512", 1);
    setenv("Q4_PREFETCH", "8", 1);
    setenv("Q4_READERS", "6", 1);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> draft(nullptr, llama_model_free);
    if (argc == 4) {
        // vocab_only would discard the trained feature IDs. no_alloc retains
        // the metadata and tensor descriptors without allocating any weights.
        auto meta = mp;
        meta.no_alloc = true;
        meta.n_gpu_layers = 0;
        draft.reset(llama_model_load_from_file(argv[3], meta));
        check(draft && llama_model_dflash_variant(draft.get()) == LLAMA_DFLASH_VARIANT_DFLASH2,
              "expected a DFlash2 draft GGUF");
        char value[32]{};
        int n = llama_model_meta_val_str(draft.get(), "dflash.block_size", value, sizeof(value));
        check(n < int(sizeof(value)), "invalid DFlash2 block size");
        int limit = n < 0 ? 16 : integer(value); // same fallback as common/speculative.cpp
        check(drafts + 1 <= limit, "anchor and drafts exceed DFlash2 block size");
    }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    check(bool(model), "model load failed");
    int result = exercise(model.get(), drafts, draft.get());
    model.reset();
    draft.reset();
    llama_backend_free();
    return result;
} catch (const std::exception & e) {
    std::fprintf(stderr, "rollback: %s\n", e.what());
    return 1;
}
