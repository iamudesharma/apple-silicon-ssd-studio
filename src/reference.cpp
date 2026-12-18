#include "engine.hpp"
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace q4 {
void expand(ggml_type type, const uint8_t * row, unsigned n, float * out) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(out,row,n*sizeof(float));
    } else {
        const auto fn = ggml_get_type_traits(type)->to_float;
        if (!fn) throw std::runtime_error("missing reference dequantizer");
        fn(row,out,n);
    }
}

namespace {
struct Host final : Memory {
    std::vector<uint8_t> v;
    explicit Host(size_t n) : v(n) { data = v.data(); }
};

// Independent FP32 reference. Never expand an entire quantized weight matrix.
void matvec(const Tensor & t, const uint8_t * base, const float * x, float * y) {
    std::vector<float> row(t.cols);
    for (unsigned j = 0; j < t.rows; ++j) {
        expand(t.type, base+j*t.rowBytes(),t.cols,row.data());
        vDSP_dotpr(row.data(),1,x,1,y+j,t.cols);
    }
}
struct Reference final : Compute {
    void enqueue(const Layer & l,const Group & b,const float * x,const Scores & w,float * y) override {
        run(l,b,x,w,y);
    }
    std::unique_ptr<Memory> allocate(size_t n) override { return std::make_unique<Host>(n); }

    void run(const Layer & l, const Group & buffers, const float * x,
             const Scores & weights, float * out) override {
        const unsigned d = l.gate.cols, h = l.gate.rows;
        std::vector<float> values(d*K);
        float * y = values.data();
        dispatch_apply(K, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t e) {
            const uint8_t * p = buffers[e]->data;
            std::vector<float> g(h), u(h);
            matvec(l.gate,p,x,g.data());
            matvec(l.up,p+l.gate.bytes(),x,u.data());
            for (unsigned i=0; i<h; ++i) g[i] = g[i]/(1.f+std::exp(-g[i]))*u[i];
            matvec(l.down,p+l.gate.bytes()+l.up.bytes(),g.data(),y+e*d);
        });
        std::fill_n(out,d,0.f);
        for (unsigned e=0; e<K; ++e)
            for (unsigned i=0; i<d; ++i) out[i] += weights[e]*values[e*d+i];
    }
};
}
std::unique_ptr<Compute> cpu() { return std::make_unique<Reference>(); }
} // namespace q4
