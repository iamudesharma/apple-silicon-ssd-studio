// All records are written on the caller's single graph thread. GPU timestamps
// are read only after existing fences. Do not add waits for instrumentation.
#pragma once
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#ifdef __cplusplus
extern "C" {
#endif
struct q4_profile {
    double start, submit, end, cpu, metal, inputs, wait, moe, predict, adjust;
    double moe_encode, moe_commit, moe_wait, moe_gpu;
    double graph_gpu, gdn_gpu, qsa_gpu, other_gpu, blit_gpu, sync;
    unsigned cpu_splits, gpu_splits, nodes, fences, graphs, blits, gdn, qsa, other, moe_calls;
    unsigned tokens, combined;
    unsigned attempts, paired, dispatches, fusions, eliminated;
    unsigned tiled_experts, tiled_dense, quad_mixers;
    unsigned extensions, extended, cancelled;
    unsigned deferred, ready_at_commit;
    double commit_wait;
    unsigned planned_layers, planned_rows, queue_flushes, batch_handoffs, batch_handoff_rows;
    unsigned paired_dense;
};
struct q4_profile * q4_prof(void);
static inline double q4_clock_ms(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
}
#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
// Single-sequence handoff between the CPU routing operation and the next
// Metal graph. Narrow multi-row handoff requires a single consumer and
// the same one-copy scheduler as single-row decode.
struct q4_handoff {
    struct ggml_tensor * source;
    struct ggml_tensor * destination;
    void * owner;
    void (*encode)(void *,void *,void *,void *,size_t);
    void * stream;
    void (*join_reads)(void *);
    int can_delay;
};
static inline void q4_finish_reads(struct q4_handoff * hand) {
    if (hand->join_reads) {
        hand->join_reads(hand->stream);
        hand->join_reads=NULL;
    }
}
struct q4_handoff * q4_next(void);
// At most two conditional continuations on the same Metal command buffer.
// The scheduler owns the tensor references until the completion fence.
struct q4_chain {
    struct ggml_cgraph * graph;
    struct ggml_tensor * args[4];
    void * owner;
    void * grids;
    uint32_t * sizes;
    uint32_t * decision;
    unsigned count, recording, fusions, eliminated, second;
    unsigned tiled_experts, tiled_dense, quad_mixers;
    void (*encode)(struct q4_chain *,void *,void **,size_t *);
    int (*plan)(struct q4_chain *,void *,int);
    void (*routed)(struct ggml_tensor *,int,int,void *);
    void * node;
};
struct q4_chain * q4_continuation(void);
struct q4_chain * q4_extension(void);
#ifdef __cplusplus
}
#endif
