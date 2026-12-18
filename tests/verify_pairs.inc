// One resident weight tensor. Both paths see the same contiguous F32
// activations and graph, including odd tails in the last token pair.
static void verifyPairs(ggml_backend_t gpu,gguf_context * meta,ggml_context * desc,int fd) {
    struct Matrix { const char * name; ggml_type type; int cols, rows; };
    const Matrix matrices[]={
        {"blk.0.attn_qkv_gate.weight", GGML_TYPE_Q4_K,2048,12288},
        {"blk.0.hc_attn_up.weight",    GGML_TYPE_Q4_K, 256, 8192},
        {"blk.0.ssm_out.weight",       GGML_TYPE_Q6_K,4096, 2048},
        {"blk.3.attn_q.weight",        GGML_TYPE_Q6_K,2048, 8192},
        {"blk.3.attn_k.weight",        GGML_TYPE_Q6_K,2048,  512},
        {"blk.0.ssm_beta_alpha.weight",GGML_TYPE_Q8_0,2048,   64},
        {"blk.0.ffn_gate_shexp.weight",GGML_TYPE_Q8_0,2048,  512},
        {"blk.0.ffn_down_shexp.weight",GGML_TYPE_Q8_0, 512, 2048},
        {"output.weight",              GGML_TYPE_Q5_K,2048,248320},
    };
    constexpr int warmup=2, samples=12;
    const bool selective=std::getenv("Q4_TEST_SELECTIVE")!=nullptr;
    const int mask=selective ? 124 : 15;
    setenv("Q4_VERIFY_MV","1",1);
    setenv("Q4_QUADS","1",1);
    setenv("Q4_TILE","8",1);
    unsetenv("Q4_DENSE_TEST");
    auto * p=q4_prof();
    if (!p) throw std::runtime_error("missing Metal profile");
    std::mt19937 rng(85);
    std::uniform_real_distribution<float> activation(-.25f,.25f);
    for (auto m:matrices) {
        auto * t=ggml_get_tensor(desc,m.name);
        if (!t || t->type!=m.type || t->ne[0]!=m.cols || t->ne[1]!=m.rows || t->ne[2]!=1 || t->ne[3]!=1)
            throw std::runtime_error(std::string("unexpected packed matrix: ")+m.name);
        auto * weights=ggml_init({1024*1024,nullptr,true});
        auto * weight=ggml_dup_tensor(weights,t);
        auto storage=ggml_backend_alloc_ctx_tensors(weights,gpu);
        if (!storage) throw std::bad_alloc();
        upload(weight,meta,fd,m.name);
        const unsigned copies=ggml_nbytes(weight)>50000000 ? 1 : 8;
        const bool mixer=m.type==GGML_TYPE_Q4_K && m.cols==256;
        const bool tiled=selective && (m.type==GGML_TYPE_Q5_K || (m.type==GGML_TYPE_Q4_K && !mixer));
        for (int rows:{2,3,5,6,8}) {
            const std::string label=std::string(m.name)+" rows="+std::to_string(rows);
            auto * ctx=ggml_init({1024*1024,nullptr,true});
            auto * x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m.cols,rows);
            auto * graph=ggml_new_graph_custom(ctx,64,false);
            std::vector<ggml_tensor *> ys(copies);
            for (auto & y:ys) {
                y=ggml_mul_mat(ctx,weight,x);
                ggml_build_forward_expand(graph,y);
            }
            auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
            if (!buf) throw std::bad_alloc();
            const size_t n=size_t(m.rows)*rows;
            std::vector<float> input(size_t(m.cols)*rows),output[2];
            for (auto & v:output) v.resize(n*copies);
            std::vector<double> elapsed[2];
            for (int i=0;i<warmup+samples;++i) {
                for (auto & value:input) value=activation(rng);
                ggml_backend_tensor_set(x,input.data(),0,ggml_nbytes(x));
                for (int j=0;j<2;++j) {
                    const int k=(i+j)%2;
                    setenv("Q4_VERIFY_DENSE",k?std::to_string(mask).c_str():"0",1);
                    // A missed write must fail even if the previous run
                    // computed the correct value in this same allocation.
                    for (auto * y:ys) ggml_backend_tensor_memset(y,0xff,0,ggml_nbytes(y));
                    *p={};
                    if (ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS ||
                        !std::isfinite(p->graph_gpu) || p->graph_gpu<=0 || p->dispatches!=copies ||
                        p->paired_dense!=(k && !tiled ? copies : 0) ||
                        (tiled && p->tiled_dense!=(k ? copies : 0)) ||
                        p->quad_mixers!=(k && mixer ? copies : 0)) {
                        std::fprintf(stderr,"%s mask=%d dispatches=%u paired=%u quads=%u gpu_ms=%g\n",
                                     label.c_str(),k*mask,p->dispatches,p->paired_dense,p->quad_mixers,p->graph_gpu);
                        throw std::runtime_error("unexpected verification pipeline");
                    }
                    if (i>=warmup) elapsed[k].push_back(p->graph_gpu/copies);
                    for (unsigned c=0;c<copies;++c)
                        ggml_backend_tensor_get(ys[c],output[k].data()+n*c,0,n*sizeof(float));
                    if (!std::all_of(output[k].begin(),output[k].end(),[](float v){return std::isfinite(v);}))
                        throw std::runtime_error(label+" nonfinite output, mask="+std::to_string(k*mask));
                }
                const size_t bytes=output[0].size()*sizeof(float);
                if (std::memcmp(output[0].data(),output[1].data(),bytes)) {
                    size_t offset=0;
                    while (!std::memcmp(&output[0][offset],&output[1][offset],sizeof(float))) ++offset;
                    std::fprintf(stderr,"%s sample=%d token=%zu channel=%zu prior=%a paired=%a\n",
                                 label.c_str(),i,(offset%n)/m.rows,offset%m.rows,output[0][offset],output[1][offset]);
                    throw std::runtime_error("paired verification changed output");
                }
            }
            auto median=[](std::vector<double> & v) {
                std::sort(v.begin(),v.end());
                return (v[v.size()/2-1]+v[v.size()/2])*.5;
            };
            const double old_ms=median(elapsed[0]),new_ms=median(elapsed[1]);
            std::printf("{\"matrix\":\"%s\",\"type\":\"%s\",\"rows\":%d,\"cols\":%d,\"weight_rows\":%d,"
                        "\"mask\":%d,\"samples_each\":%d,\"copies\":%u,\"old_gpu_ms\":%.7f,\"new_gpu_ms\":%.7f,"
                        "\"speedup\":%.5f,\"finite\":true,\"bitwise_equal\":true}\n",
                        m.name,ggml_type_name(m.type),rows,m.cols,m.rows,mask,samples,copies,old_ms,new_ms,old_ms/new_ms);
            std::fflush(stdout);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        ggml_backend_buffer_free(storage);
        ggml_free(weights);
    }
}
