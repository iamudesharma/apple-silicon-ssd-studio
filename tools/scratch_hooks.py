"""Opt-in shared Metal graph storage for a single Qwen4 / DFlash2 pair.

Reduced backport of the idea in ggml-org/llama.cpp#34202 to b13098. Each
scheduler keeps its own allocator plan. Only the MTL0 compute chunks may
alias. KV, recurrent state, inputs exported to the draft, logits, model
weights, CPU scratch and the streamed expert cache have separate owners.
"""


def scratch_hooks(patch):
    alloc_size = 'GGML_API size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id);'
    patch('ggml/include/ggml-alloc.h', [
        (alloc_size, alloc_size + '''
GGML_API bool ggml_gallocr_q4_share(ggml_gallocr_t src, int s, ggml_gallocr_t dst, int d);
GGML_API uint64_t ggml_gallocr_q4_generation(ggml_gallocr_t galloc);'''),
    ])
    # A pair holds one extra reference. The pair lock serializes allocation,
    # growth, release and submission, including scheduler replacement.
    alloc_new = 'ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {'
    patch('ggml/src/ggml-alloc.c', [
        ('    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];',
         '''    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
    bool q4_two_users;
    uint64_t q4_generation;'''),
        ('''    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);''',
         '''    if (buf->q4_two_users) {
        buf->q4_two_users = false;
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);'''),
        ('    struct vbuffer ** buffers; // [n_buffers]',
         '''    struct vbuffer ** buffers; // [n_buffers]
    int q4_slot; // one based, zero for an ordinary allocator'''),
        (alloc_new, r'''bool ggml_gallocr_q4_share(ggml_gallocr_t src, int s, ggml_gallocr_t dst, int d) {
    if (!src || !dst || src == dst || s < 0 || s >= src->n_buffers || d < 0 || d >= dst->n_buffers ||
            dst->q4_slot || dst->buffers[d] || src->bufts[s] != dst->bufts[d] ||
            strcmp(ggml_backend_buft_name(src->bufts[s]), "MTL0") != 0) {
        return false;
    }
    struct vbuffer * buf = src->buffers[s];
    if (!buf || buf->q4_two_users || ggml_vbuffer_size(buf) == 0) {
        return false;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        if (buf->chunks[i]->iface.reset ||
                ggml_backend_buffer_get_usage(buf->chunks[i]) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
    }
    src->q4_slot = s + 1;
    dst->q4_slot = d + 1;
    dst->buffers[d] = buf;
    buf->q4_two_users = true;
    return true;
}

uint64_t ggml_gallocr_q4_generation(ggml_gallocr_t galloc) {
    return galloc->q4_slot ? galloc->buffers[galloc->q4_slot - 1]->q4_generation : 0;
}

// Preserve the maximum size of each chunk across both independent plans.
// Stage all replacements first so allocation failure leaves the peer valid.
static bool q4_grow_scratch(ggml_gallocr_t galloc, int slot) {
    struct vbuffer * buf = galloc->buffers[slot];
    const struct ggml_dyn_tallocr * plan = galloc->buf_tallocs[slot];
    ggml_backend_buffer_t next[GGML_VBUFFER_MAX_CHUNKS] = { 0 };
    for (int i = 0; i < plan->n_chunks; ++i) {
        const size_t size = plan->chunks[i]->max_size;
        if (buf->chunks[i] && size <= ggml_vbuffer_chunk_size(buf, i)) {
            continue;
        }
        next[i] = ggml_backend_buft_alloc_buffer(galloc->bufts[slot], size);
        if (!next[i]) {
            for (int j = 0; j < i; ++j) {
                ggml_backend_buffer_free(next[j]);
            }
            return false;
        }
        ggml_backend_buffer_set_usage(next[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    }
    for (int i = 0; i < plan->n_chunks; ++i) {
        if (next[i]) {
            ggml_backend_buffer_free(buf->chunks[i]);
            buf->chunks[i] = next[i];
        }
    }
    ++buf->q4_generation;
    return true;
}

''' + alloc_new),
        ('''            ggml_vbuffer_free(galloc->buffers[i]);
            if (no_alloc) {''',
         '''            if (galloc->q4_slot == i + 1) {
                if (!no_alloc && !q4_grow_scratch(galloc, i)) {
                    GGML_LOG_ERROR("%s: shared MTL0 scratch growth failed\\n", __func__);
                    return false;
                }
                continue;
            }
            ggml_vbuffer_free(galloc->buffers[i]);
            if (no_alloc) {'''),
    ])

    get_size = 'ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend)'
    patch('ggml/include/ggml-backend.h', [
        (get_size + ';', get_size + ''';
    GGML_API bool ggml_backend_sched_q4_share(ggml_backend_sched_t src, ggml_backend_sched_t dst);
    GGML_API uint64_t ggml_backend_sched_q4_generation(ggml_backend_sched_t sched);'''),
    ])
    patch('ggml/src/ggml-backend.cpp', [
        ('size_t ' + get_size + ' {', r'''static int q4_metal_slot(ggml_backend_sched_t sched) {
    int slot = -1;
    for (int i = 0; i < sched->n_backends; ++i) {
        if (strcmp(ggml_backend_buft_name(sched->bufts[i]), "MTL0") == 0) {
            if (slot >= 0) {
                return -1;
            }
            slot = i;
        }
    }
    return slot;
}

bool ggml_backend_sched_q4_share(ggml_backend_sched_t src, ggml_backend_sched_t dst) {
    if (!src || !dst || src->n_copies != 1 || dst->n_copies != 1 || dst->is_alloc) {
        return false;
    }
    const int s = q4_metal_slot(src);
    const int d = q4_metal_slot(dst);
    return s >= 0 && d >= 0 &&
        ggml_backend_get_device(src->backends[s]) == ggml_backend_get_device(dst->backends[d]) &&
        ggml_gallocr_q4_share(src->galloc, s, dst->galloc, d);
}

uint64_t ggml_backend_sched_q4_generation(ggml_backend_sched_t sched) {
    return ggml_gallocr_q4_generation(sched->galloc);
}

size_t ''' + get_size + ' {'),
    ])
    _context_hooks(patch)


def _context_hooks(patch):
    patch('src/llama-context.h', [
        ('#include <array>', '#include <array>\n#include <memory>\n#include <mutex>'),
        ('    ggml_backend_sched_ptr sched;', '''    struct q4_scratch_pair {
        std::recursive_mutex mutex;
        llama_context * target = nullptr;
        llama_context * draft = nullptr;
        bool draft_active = false;
        bool linked = false;
    };
    std::shared_ptr<q4_scratch_pair> q4_scratch;
    // Declared before sched to protect its destruction if initialization throws.
    std::unique_lock<std::recursive_mutex> q4_init_lock;
    uint64_t q4_graph_generation = 0;
    std::unique_lock<std::recursive_mutex> q4_enter(bool teardown = false);
    ggml_backend_sched_ptr sched;'''),
    ])
    reserve = '''        sched_reserve();

        if (!cparams.flash_attn) {'''
    destructor = 'llama_context::~llama_context() {'
    set_callback = '    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);'
    patch('src/llama-context.cpp', [
        ('#include <cstring>', '#include <cstring>\n#include <cstdlib>'),
        (reserve, r'''        const char * share = std::getenv("Q4_SHARE_SCRATCH");
        if (share && std::strcmp(share, "1") == 0 && !model.no_alloc() &&
                !cparams.pipeline_parallel && !cparams.cb_eval && cparams.n_seq_max == 1) {
            if (model.q4_stream) {
                q4_scratch = std::make_shared<q4_scratch_pair>();
                q4_scratch->target = this;
            } else if (model.arch == LLM_ARCH_DFLASH && model.dflash_selector_hidden &&
                       cparams.ctx_other && cparams.ctx_other->q4_scratch) {
                auto pair = cparams.ctx_other->q4_scratch;
                std::unique_lock<std::recursive_mutex> lock(pair->mutex);
                if (pair->target == cparams.ctx_other && !pair->draft) {
                    q4_scratch = pair;
                    q4_init_lock = std::move(lock);
                }
            }
        }

''' + reserve),
        ('}\n\n' + destructor, r'''    if (q4_init_lock.owns_lock()) {
        q4_scratch->draft = this;
        q4_init_lock.unlock();
    }
}

// The scheduler returns before all GPU reads and output copies complete.
// Drain the outgoing context once per handoff, under a lock held through
// all allocation, input writes, command submission and output extraction.
std::unique_lock<std::recursive_mutex> llama_context::q4_enter(bool teardown) {
    if (!q4_scratch) {
        return {};
    }
    auto & pair = *q4_scratch;
    std::unique_lock<std::recursive_mutex> lock(pair.mutex);
    if (!pair.target && !teardown) {
        throw std::runtime_error("DFlash2 requires a live Qwen4 target");
    }
    const bool draft = this != pair.target;
    if (draft != pair.draft_active) {
        auto * peer = draft ? pair.target : pair.draft;
        if (peer && peer->sched) {
            ggml_backend_sched_synchronize(peer->sched.get());
        }
        pair.draft_active = draft;
    }
    return lock;
}

''' + destructor + '''
    auto q4_guard = q4_enter(true);'''),
        ('    ggml_opt_free(opt_ctx);\n}', '''    ggml_opt_free(opt_ctx);
    if (q4_scratch) {
        sched.reset();
        auto & self = q4_scratch->target == this ? q4_scratch->target : q4_scratch->draft;
        self = nullptr;
        q4_scratch->linked = false;
    }
}'''),
        (set_callback, r'''    if (q4_scratch) {
        auto * peer = q4_scratch->target == this ? q4_scratch->draft : q4_scratch->target;
        if (peer) {
            q4_scratch->linked = ggml_backend_sched_q4_share(peer->sched.get(), sched.get());
            std::fprintf(stderr,"Q4_SHARE_SCRATCH: %s\n", q4_scratch->linked ?
                    "sharing MTL0 compute chunks" : "using independent compute chunks");
        }
    }

''' + set_callback),
        *[(signature, signature + '\n    auto q4_guard = q4_enter();') for signature in [
            'void llama_context::sched_reserve() {',
            'bool llama_context::memory_update(bool optimize) {',
            'int llama_context::encode(const llama_batch_ext & batch_inp) {',
            'int llama_context::decode(const llama_batch_ext & batch_inp) {',
            'const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {',
        ]],
        # External readbacks can synchronize a scheduler without changing
        # ownership. Keep them serialized with handoff and storage growth.
        *[(signature, signature + '''
    std::unique_lock<std::recursive_mutex> q4_guard;
    if (q4_scratch) {
        q4_guard = std::unique_lock<std::recursive_mutex>(q4_scratch->mutex);
    }''') for signature in [
            'void llama_context::synchronize() {',
            'llama_memory_breakdown llama_context::memory_breakdown() const {',
        ]],
        ('    if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams)) {',
         '''    if (!graph_reuse_disable && gf_res_prev_active == res &&
            (!q4_scratch || q4_graph_generation == ggml_backend_sched_q4_generation(sched.get())) &&
            res->can_reuse(gparams)) {'''),
        ('        gf_res_prev_active = res;', '''        if (q4_scratch) {
            q4_graph_generation = ggml_backend_sched_q4_generation(sched.get());
        }
        gf_res_prev_active = res;'''),
        ('            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);',
         '''            // Charge shared storage to the target exactly once.
            if (q4_scratch && q4_scratch->linked && q4_scratch->draft == this &&
                    std::strcmp(ggml_backend_buft_name(buft), "MTL0") == 0) {
                continue;
            }
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);'''),
    ])
