"""Single-slot policy for a bounded DFlash2 verifier on the streamed trunk."""


def draft_policy(patch):
    # This is optional. Keep feeding the draft KV on serial steps so the next
    # request starts normally. The server owns rollback and all token choices.
    patch('tools/server/server-context.cpp', [
        ('struct server_slot {', '''struct server_slot {
    struct draft_meter {
        int64_t serial_us = 0, draft_us = 0;
        unsigned serial = 0, rounds = 0, emitted = 0;
        int cap = 0;
        bool pause = false;
        static bool enabled() {
            static const bool on = std::getenv("Q4_ADAPTIVE_DRAFT") != nullptr;
            return on;
        }
        void observe(int64_t elapsed, int proposals, int accepted) {
            if (elapsed <= 0 || !enabled()) return;
            if (proposals == 0) {
                serial_us += elapsed;
                ++serial;
                return;
            }
            draft_us += elapsed;
            ++rounds;
            emitted += accepted + 1;
            if (rounds < 4 || !serial) return;
            // Compare full per-output cost against the on-request serial sample.
            // A second slow window at reduced width turns off new proposals.
            if (draft_us*serial >= serial_us*emitted) {
                if (cap || proposals == 1) pause = true;
                else cap = std::max(1, proposals/2);
            }
            draft_us = rounds = emitted = 0;
        }
    } q4_meter;
'''),
        ('        stats = {};\n        n_accepted_per_pos.clear();',
         '        stats = {};\n        q4_meter = {};\n        n_accepted_per_pos.clear();'),
        ('        return n_draft_max;\n    }\n\n    // add sampled token',
         '''        if (draft_meter::enabled()) {
            if (q4_meter.serial < 4 || q4_meter.pause) return 0;
            if (q4_meter.cap) n_draft_max = std::min(n_draft_max, q4_meter.cap);
        }
        return n_draft_max;
    }

    // add sampled token'''),
        ('            slot.stats.n_gen += 1;\n\n            if (slot.stats.n_gen == 1)',
         '''            if (slot.stats.n_gen > 0 && slot.stats.t_gen_last > 0) {
                slot.q4_meter.observe(t_now-slot.stats.t_gen_last,0,0);
            }
            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1)'''),
        ('            slot.stats.update_gen_last();\n\n            // update how many tokens',
         '''            if (std::getenv("Q4_ROUTES")) {
                std::fprintf(stderr,"q4_verified %zu %zu\\n", n_draft, n_accepted);
            }
            slot.q4_meter.observe(ggml_time_us()-slot.stats.t_gen_last, n_draft, n_accepted);
            slot.stats.update_gen_last();

            // update how many tokens'''),
    ])
    patch('tools/server/server-common.cpp', [
        ('        base["draft_n_accepted"] = n_draft_accepted;',
         '''        base["draft_n_accepted"] = n_draft_accepted;
        base["draft_verification_steps"] = n_draft_verif_steps;'''),
    ])
    # The upstream generic limiter truncates after evaluation. Clip this causal
    # block before allocating any draft rows, including at the response limit.
    before = '''            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);'''
    patch('common/speculative.cpp', [(before, before.replace(
        'n_draft = params.n_max;', '''n_draft = std::getenv("Q4_DFLASH") && dp.n_max > 0
                    ? std::min(params.n_max, dp.n_max) : params.n_max;'''))])
