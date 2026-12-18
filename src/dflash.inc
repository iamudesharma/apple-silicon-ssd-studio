#include "engine.hpp"

// Called before allocating the optional device feature buffer. A malformed
// feature list must fail before altering the target's extraction settings.
void llama_configure_dflash_taps(llama_context * ctx, const llama_model * draft) {
    const auto & target = ctx->get_model();
    const bool qwen = target.arch == LLM_ARCH_QWEN4EXP;
    const bool dflash2 = llama_model_dflash_variant(draft) == LLAMA_DFLASH_VARIANT_DFLASH2;
    const uint32_t blocks = target.hparams.n_layer();
    const auto feature = draft->gguf_kv.find("dflash.target.feature_source");
    const bool declared = feature != draft->gguf_kv.end();
    // Legacy RadixArk Qwen4-35B-A3B drafts predate the feature-source key.
    bool mix = qwen && target.type == LLM_TYPE_35B_A3B && dflash2;
    if (declared) {
        mix = feature->second == "attn_mix";
        if (!mix && feature->second != "mean") {
            throw std::runtime_error("unknown DFlash feature source: " + feature->second);
        }
    }
    if (mix && !qwen) {
        throw std::runtime_error("DFlash attention mixer features require a Qwen4 target");
    }
    if (target.q4_stream && dflash2) {
        const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(&target));
        const auto * draft_vocab = llama_model_get_vocab(draft);
        const auto mask = llama_vocab_mask(draft_vocab);
        if (draft->hparams.n_embd != target.hparams.n_embd ||
            llama_vocab_n_tokens(draft_vocab) != vocab || mask < 0 || mask >= vocab) {
            throw std::runtime_error("invalid DFlash2 width, vocabulary or mask for streamed Qwen4");
        }
    }
    for (auto layer : draft->target_layer_ids) {
        if (layer < 0 || uint32_t(layer) > blocks || (qwen && uint32_t(layer) == blocks)) {
            throw std::runtime_error("unavailable DFlash feature layer " + std::to_string(layer));
        }
    }
    const auto tap = mix ? LLAMA_TAP_QWEN4_ATTN : LLAMA_TAP_DEFAULT;
    for (auto layer : draft->target_layer_ids) {
        ctx->set_embeddings_layer_inp(uint32_t(layer), tap);
    }
    if (target.q4_stream && std::getenv("Q4_STATS")) {
        std::fprintf(stderr,"q4_stats %s\n",target.q4_stream->stats().json().c_str());
    }
    std::fprintf(stderr,"%s: DFlash target layer input = %s (%s), %zu layers\n", __func__,
            mix ? "attn_mix" : (qwen ? "mean" : "default"),
            declared ? "draft GGUF" : "checkpoint fallback", draft->target_layer_ids.size());
}
