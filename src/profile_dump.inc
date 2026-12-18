    if (auto * p=q4_prof(); p && p->start && p->tokens) {
        p->end=q4_clock_ms();
        std::fprintf(stderr, "q4_profile {\"tokens\":%u,\"wall\":%.6f,\"tail\":%.6f,"
          "\"cpu\":%.6f,\"metal\":%.6f,\"inputs\":%.6f,\"wait\":%.6f,\"moe\":%.6f,"
          "\"predict\":%.6f,\"adjust\":%.6f,\"moe_encode\":%.6f,\"moe_commit\":%.6f,"
          "\"moe_wait\":%.6f,\"moe_gpu\":%.6f,\"graph_gpu\":%.6f,\"gdn_gpu\":%.6f,"
          "\"qsa_gpu\":%.6f,\"other_gpu\":%.6f,\"blit_gpu\":%.6f,\"sync\":%.6f,"
          "\"cpu_splits\":%u,\"gpu_splits\":%u,\"nodes\":%u,\"fences\":%u,\"graphs\":%u,"
          "\"blits\":%u,\"gdn\":%u,\"qsa\":%u,\"other\":%u,\"moe_calls\":%u,\"combined\":%u,"
          "\"attempts\":%u,\"paired\":%u,\"dispatches\":%u,\"fusions\":%u,\"eliminated\":%u,"
          "\"tiled_experts\":%u,\"tiled_dense\":%u,\"quad_mixers\":%u,"
          "\"extensions\":%u,\"extended\":%u,\"cancelled\":%u,"
          "\"deferred\":%u,\"ready_at_commit\":%u,\"commit_wait\":%.6f,"
          "\"planned_layers\":%u,\"planned_rows\":%u,\"queue_flushes\":%u,"
          "\"batch_handoffs\":%u,\"batch_handoff_rows\":%u,\"paired_dense\":%u}\n",
          p->tokens,p->end-p->start,p->end-p->submit,p->cpu,p->metal,p->inputs,p->wait,p->moe,
          p->predict,p->adjust,p->moe_encode,p->moe_commit,p->moe_wait,p->moe_gpu,
          p->graph_gpu,p->gdn_gpu,p->qsa_gpu,p->other_gpu,p->blit_gpu,p->sync,
          p->cpu_splits,p->gpu_splits,p->nodes,p->fences,p->graphs,p->blits,p->gdn,p->qsa,p->other,p->moe_calls,p->combined,
          p->attempts,p->paired,p->dispatches,p->fusions,p->eliminated,
          p->tiled_experts,p->tiled_dense,p->quad_mixers,p->extensions,p->extended,p->cancelled,
          p->deferred,p->ready_at_commit,p->commit_wait,
          p->planned_layers,p->planned_rows,p->queue_flushes,p->batch_handoffs,p->batch_handoff_rows,p->paired_dense);
        *p={};
    }
