        if (chain->graph && chain->count) {
            // Same fence A's CPU consumer would have required. On a hit,
            // the next CPU operation now reads B's outputs at this fence.
            double started=trace ? q4_clock_ms() : 0;
            ggml_backend_synchronize(split_backend);
            if (trace) trace->inputs+=q4_clock_ms()-started;
            for (auto * stage : {chain,extension}) {
                if (!stage->graph || !stage->count) break;
                bool hit=stage->plan(stage,stage->node,1);
                if (trace) {
                    ++trace->attempts;
                    if (stage->second) {
                        ++trace->extensions;
                        trace->extended+=unsigned(hit);
                    }
                    if (hit) {
                        ++trace->paired;
                        trace->dispatches+=stage->count-2;
                        trace->fusions+=stage->fusions;
                        trace->eliminated+=stage->eliminated;
                        trace->tiled_experts+=stage->tiled_experts;
                        trace->tiled_dense+=stage->tiled_dense;
                        trace->quad_mixers+=stage->quad_mixers;
                        ++trace->moe_calls;
                        trace->nodes+=stage->graph->n_nodes+1;
                    }
                }
                if (!hit) {
                    if (!stage->second && extension->count) {
                        GGML_ASSERT(extension->decision && !*extension->decision);
                        if (trace) ++trace->cancelled;
                    }
                    break;
                }
                split_id+=2;
            }
        }
        chain->graph=nullptr;
        extension->graph=nullptr;
