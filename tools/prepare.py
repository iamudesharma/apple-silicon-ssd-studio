"""Generate reproducible integration points against the pinned upstream source."""
import hashlib
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT/'.deps'
VERSION = 'b13098'
ARCHIVE = DEPS/('llama-'+VERSION+'.tar.gz')
LIB = DEPS/('llama.cpp-'+VERSION)
SHA = '007257e4fa1f788707dfd3d6a0ef5aeb6a9d115155d528d0dd78eee51146548f'
DEPS.mkdir(exist_ok=True)
if not ARCHIVE.exists():
    subprocess.run(['curl','-fsSL','--retry','3',
                    'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/'+VERSION,
                    '-o',ARCHIVE],check=True)
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
    raise SystemExit('llama.cpp source checksum mismatch')
tar = tarfile.open(ARCHIVE)
if not (LIB/'CMakeLists.txt').exists():
    tar.extractall(DEPS,filter='data')


def write(path,text):
    if not path.exists() or path.read_text()!=text:
        path.write_text(text)


def source_file(name):
    return tar.extractfile(LIB.name+'/'+name).read().decode()


staged = {}


def patch(name,pairs):
    # Several integrations modify the same translation unit. Start each
    # build from the pinned archive, then compose changes in memory.
    data=staged[name] if name in staged else source_file(name)
    for before,after in pairs:
        if data.count(before)!=1:
            raise RuntimeError(f'unexpected upstream source: {name}, {before}')
        data = data.replace(before,after)
    staged[name]=data


patch('src/llama-model.h', [
    ('struct llama_model {', '''namespace q4 { class Engine; }
struct llama_model {
    std::shared_ptr<q4::Engine> q4_stream;''')])
from dense_hooks import dense_graph,dense_metal
patch('src/models/qwen4exp.cpp', dense_graph(ROOT)+[
    ('#include "models.h"', '#include "models.h"\n#include "engine.hpp"'),
    ('    const int trunk_flags = nf.trunk;', '''    const int trunk_flags = nf.trunk;
    if (q4::enabled()) {
        if (hparams.ple_n_heads != 16 || hparams.ple_ngram_size != 3 || !hparams.is_ple(1)) {
            throw std::runtime_error("expected Qwen4-35B Engram layout");
        }
        q4_stream = q4::attach(ml, n_layer, n_embd, hparams.n_ff_exp(),
                              n_expert, n_expert_used, hparams.ple_head_dim);
    }'''),
    ('tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);',
     'tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, q4_stream ? TENSOR_SKIP : 0);'),
    ('{ hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);',
     '{ hparams.ple_head_dim, ple_rows }, q4_stream ? TENSOR_SKIP : TENSOR_READ_LAZY);'),
    ('{ n_ff_exp, n_embd, n_expert }, flags);',
     '{ n_ff_exp, n_embd, n_expert }, q4_stream ? flags | TENSOR_SKIP : flags);'),
    ('create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);',
     'create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, q4_stream ? flags | TENSOR_SKIP : flags);'),
    ('ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);',
     '''ggml_tensor * emb = model.q4_stream ? q4::lookup(*model.q4_stream, ctx0, rows)
                                           : ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);''')])
patch('src/llama-graph.cpp', [
    ('#include "llama-graph.h"', '#include "llama-graph.h"\n#include "engine.hpp"'),
    *[(f'ggml_get_rows(ctx0, tok_embd, inp->{t});',
       f'model.q4_stream ? q4::lookup(*model.q4_stream, ctx0, inp->{t}, true) : ggml_get_rows(ctx0, tok_embd, inp->{t});')
      for t in ('tokens','mixed_tokens')],
    ('    // benchmark only: the expert GEMMs use random ids, the router above is not changed',
     '''    if (model.q4_stream) {
        return q4::routed(*model.q4_stream, ctx0, il, cur, selected_experts, weights);
    }
    // benchmark only: the expert GEMMs use random ids, the router above is not changed''')])
metal = LIB/'ggml/src/ggml-metal'
step = (ROOT/'kernels/delta.metal').read_text()
body = (ROOT/'kernels/delta_graph.metal').read_text()
patch('ggml/src/ggml-metal/kernels/gated_delta_net.metal', [
    ('#include "common.h"','#include "common.h"\n'+step),
    ('    float ls[NSG];',body+'\n    float ls[NSG];')])
common = (metal/'kernels/common.h').read_text().replace(
    '#include "ggml-metal-impl.h"',(metal/'ggml-metal-impl.h').read_text())
dequant = (metal/'kernels/dequantize.h').read_text().replace('#include "common.h"','').replace(
    '__embed_ggml-common.h__',(metal.parent/'ggml-common.h').read_text())
from batch_hooks import group_kernels
source = ('#define GGML_METAL_EMBED_LIBRARY 1\n'+common+dequant+step+
          (ROOT/'kernels/iq.metal').read_text()+
          (ROOT/'kernels/moe.metal').read_text()+
          (ROOT/'kernels/batch.metal').read_text()+
          (ROOT/'kernels/continuation.metal').read_text()+group_kernels(ROOT)).replace('#pragma once','')
write(DEPS/'q4_kernels.hpp','static const char q4_source[] = R"Q4MSL('+source+')Q4MSL";\n')

# The queue wakes once per second. Re-enter update_slots on that thread
# to reclaim idle expert storage without touching the graph from a timer.
# The native launcher defaults to reasoning off. An explicit positive
# request effort must override that default before rendering Qwen's Jinja.
# Keep the original template and respect explicit per-request conflicts.
patch('tools/server/server-common.cpp',[
    ('    // Parse the OAI "reasoning_effort" field;', '''    if (std::getenv("Q4_STREAM") && body.contains("reasoning_effort")) {
        const auto & effort = body.at("reasoning_effort");
        if (!effort.is_string() || (effort != "off" && effort != "none" &&
                effort != "low" && effort != "high" && effort != "xhigh")) {
            throw std::invalid_argument("Expected Qwen effort none, off, low, high or xhigh");
        }
        bool thinking = effort != "none" && effort != "off";
        if (chat_template_kwargs_object.contains("enable_thinking") &&
                chat_template_kwargs_object.at("enable_thinking") != thinking) {
            throw std::invalid_argument("Conflicting enable_thinking and reasoning_effort");
        }
        inputs.enable_thinking = thinking;
        inputs.chat_template_kwargs["enable_thinking"] = thinking ? "true" : "false";
    }
    // Parse the OAI "reasoning_effort" field;'''),
    ('        if (reasoning_budget == -1) {', '''        if (std::getenv("Q4_STREAM") && body.contains("thinking_token_budget")) {
            const auto & budget = body.at("thinking_token_budget");
            const int64_t count = budget.is_number_integer() ? budget.get<int64_t>() : -1;
            if (count < 0 || count > 32768 || (reasoning_budget != -1 && count != reasoning_budget)) {
                throw std::invalid_argument("Invalid or conflicting thinking token budget");
            }
            reasoning_budget = static_cast<int>(count);
        }
        if (reasoning_budget == -1) {'''),
])
patch('tools/server/server-queue.cpp',[
    ('                // otherwise, loop again to check sleeping condition',
     '''                if (std::getenv("Q4_STREAM")) break;
                // otherwise, loop again to check sleeping condition''')])
patch('tools/server/server-context.cpp',[
    ('#include "server-context.h"', '#include "server-context.h"\nvoid q4_idle_pressure(struct llama_model *);'),
    ('                metrics_flush_idle();', '''                metrics_flush_idle();
                if (std::getenv("Q4_STREAM")) q4_idle_pressure(model_tgt);''')])
patch('ggml/src/ggml-metal/ggml-metal-ops.cpp',[
    ('    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {',
     '''    // The M3-tuned MMA branch precedes the narrow mat-vec path.
    // To compare with serial decode, bypass both for contiguous MV operands.
    const auto * verify_a = op->src[0];
    const auto * verify_b = op->src[1];
    if (verify_b->ne[1]>1 && verify_b->ne[1]<=8 && getenv("Q4_VERIFY_MV") &&
        verify_b->type==GGML_TYPE_F32 && verify_a->ne[0]%128==0 &&
        !ggml_is_transposed(verify_a) && !ggml_is_transposed(verify_b) &&
        (verify_a->type==GGML_TYPE_Q8_0 || verify_a->type==GGML_TYPE_Q4_K ||
         verify_a->type==GGML_TYPE_Q5_K || verify_a->type==GGML_TYPE_Q6_K ||
         verify_a->type==GGML_TYPE_F16 || verify_a->type==GGML_TYPE_F32)) {
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }
    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {''')])
from dflash_hooks import dflash
dflash(ROOT,patch)
from draft_policy import draft_policy
draft_policy(patch)
from scratch_hooks import scratch_hooks
scratch_hooks(patch)
from profile_hooks import hooks
hooks(ROOT, patch)
from mixer_hooks import mixer
mixer(ROOT,source_file,patch)
dense_metal(ROOT,source_file,patch)
for name,markers in [('ggml-metal-ops.cpp',['/src/dense_encode.inc']),
                     ('ggml-metal-device.cpp',['Q4_QUADS','Q4_TILE','FC_MUL_MV + 6']),
                     ('kernels/mul_mv.metal',['FC_q4_rows','q4_q8_mv<4>'])]:
    for marker in markers:
        if marker not in staged['ggml/src/ggml-metal/'+name]:
            raise RuntimeError('missing Metal graph integration: '+marker)
from verify_dense import patched
device='ggml/src/ggml-metal/ggml-metal-device.cpp'
kernel='ggml/src/ggml-metal/kernels/mul_mv.metal'
staged[device],staged[kernel]=patched(staged[device],staged[kernel])
for name,data in staged.items():
    write(LIB/name,data)
tar.close()
