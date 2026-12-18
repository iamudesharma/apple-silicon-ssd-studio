"""Backport Qwen4 DFlash feature selection to b13098 and share streamed inputs.

The attn_mix vs mean contract follows llama.cpp PR 33695. b13098 already
supports Qwen4 tokenization, DFlash2 blocks, feature transfer and verification.
The target token table in this engine has no resident ggml buffer.
"""


def dflash(root, patch):
    # Unscoped enum with zero for disabled. Existing extraction, allocation
    # and device-buffer code tests the value as a boolean. Only Qwen4 needs
    # to distinguish *which* input to capture at an enabled layer.
    patch('src/llama-cparams.h', [
        ('struct llama_cparams {', '''enum llama_input_tap : uint8_t {
    LLAMA_TAP_DISABLED = 0,
    LLAMA_TAP_DEFAULT,
    LLAMA_TAP_QWEN4_ATTN,
};

struct llama_cparams {'''),
        ('std::vector<bool> embeddings_layer_inp;', 'std::vector<llama_input_tap> embeddings_layer_inp;'),
    ])
    patch('src/llama-context.h', [
        ('void set_embeddings_layer_inp(uint32_t lid, bool enable);',
         'void set_embeddings_layer_inp(uint32_t lid, llama_input_tap source);'),
    ])
    patch('src/llama-ext.h', [
        ('LLAMA_API bool llama_arch_supports_save(llm_arch arch);',
         '''LLAMA_API bool llama_arch_supports_save(llm_arch arch);
LLAMA_API void llama_configure_dflash_taps(llama_context * ctx, const llama_model * draft);'''),
    ])
    patch('src/llama-context.cpp', [
        ('cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);',
         'cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, LLAMA_TAP_DISABLED);'),
        ('''void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\\n", __func__, lid, enable);''',
         '''void llama_context::set_embeddings_layer_inp(uint32_t lid, llama_input_tap source) {
    LLAMA_LOG_DEBUG("%s: lid = %u, tap = %d\\n", __func__, lid, int(source));'''),
        ('cparams.embeddings_layer_inp[lid] = enable;', 'cparams.embeddings_layer_inp[lid] = source;'),
        ('    ctx->set_embeddings_layer_inp(lid, value);',
         '    ctx->set_embeddings_layer_inp(lid, value ? LLAMA_TAP_DEFAULT : LLAMA_TAP_DISABLED);'),
        ('void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {',
         f'#include "{root}/src/dflash.inc"\n\n' +
         'void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {'),
    ])
    patch('common/speculative.cpp', [
        ('#include "speculative.h"', '#include "speculative.h"\n#include "../src/llama-ext.h"'),
        ('''        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }''', '        llama_configure_dflash_taps(ctx_tgt, model_dft);'),
    ])
    patch('src/models/qwen4exp.cpp', [
        ('''        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);''',
         '''        const auto tap = (size_t) il < cparams.embeddings_layer_inp.size()
                ? cparams.embeddings_layer_inp[il] : LLAMA_TAP_DISABLED;
        if (tap == LLAMA_TAP_DEFAULT) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);'''),
        ('''        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);''',
         '''        ggml_tensor * cur = attn_mix.cur;
        if (tap == LLAMA_TAP_QWEN4_ATTN) {
            // After the Engram injection and attention mixer, before QSA/GDN.
            res->t_layer_inp[il] = cur;
            cb(cur, "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);'''),
    ])
    patch('src/models/dflash.cpp', [
        ('#include "models.h"', '#include "models.h"\n#include "engine.hpp"'),
        ('''    ggml_tensor * inpL = model.dspark_mask_embd
        ? build_dspark_inp_block(*this, model, inp_tokens)
        : ggml_get_rows(ctx0, get_tok_embd(*this, model), inp_tokens);''',
         '''    ggml_tensor * inpL = nullptr;
    const auto * target = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    if (model.dspark_mask_embd) {
        inpL = build_dspark_inp_block(*this, model, inp_tokens);
    } else if (!model.tok_embd && target && target->q4_stream) {
        // The target's GGUF embedding tensor was skipped at load time.
        // Fetch exactly the draft block IDs, including the mask token.
        if (target->q4_stream->tokenDim != n_embd) {
            throw std::runtime_error("DFlash token width differs from streamed Qwen4");
        }
        inpL = q4::lookup(*target->q4_stream, ctx0, inp_tokens, true);
    } else {
        inpL = ggml_get_rows(ctx0, get_tok_embd(*this, model), inp_tokens);
    }'''),
    ])
