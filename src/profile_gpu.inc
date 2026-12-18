            if (trace) {
                const double ms=(cmd_buf.GPUEndTime-cmd_buf.GPUStartTime)*1000;
                if ([cmd_buf.label isEqualToString:@"q4_gdn"]) {
                    trace->gdn_gpu+=ms; trace->gdn++;
                } else if ([cmd_buf.label isEqualToString:@"q4_qsa"]) {
                    trace->qsa_gpu+=ms; trace->qsa++;
                } else if ([cmd_buf.label isEqualToString:@"q4_other"]) {
                    trace->other_gpu+=ms; trace->other++;
                } else {
                    trace->blit_gpu+=ms; trace->blits++;
                }
                trace->graph_gpu=trace->gdn_gpu+trace->qsa_gpu+trace->other_gpu;
                trace->graphs=trace->gdn+trace->qsa+trace->other;
            }
