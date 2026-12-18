#include "engine.hpp"
#include "profile.h"
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#include <libproc.h>
#include <sys/resource.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <list>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace q4 {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
unsigned number(const char * key, unsigned def, unsigned lo, unsigned hi) {
    const char * v = std::getenv(key);
    if (!v) return def;
    char * end = nullptr;
    unsigned long parsed = std::strtoul(v,&end,10);
    if (end == v || *end || parsed < lo || parsed > hi)
        throw std::runtime_error(std::string("invalid setting ")+key);
    return unsigned(parsed);
}

struct Files {
    struct File { int fd=-1; uint64_t bytes=0; };
    std::map<int,File> descriptors;
    ~Files() { for (auto & e : descriptors) if (e.second.fd>=0) close(e.second.fd); }
    void bind(Tensor & t,unsigned copies=1) {
        if (!t.cols || !t.rows || !copies || unsigned(t.type)>=GGML_TYPE_COUNT ||
            ggml_blck_size(t.type)<=0 || t.cols % ggml_blck_size(t.type) ||
            (t.type != GGML_TYPE_F32 && !ggml_get_type_traits(t.type)->to_float))
            throw std::runtime_error("invalid shape or unsupported GGUF type");
        auto & file=descriptors[t.fd];
        if (file.fd<0) {
            file.fd = fcntl(t.fd,F_DUPFD_CLOEXEC,0);
            if (file.fd < 0) throw std::system_error(errno,std::generic_category(),"dup");
            struct stat st{};
            if (fstat(file.fd,&st)!=0)
                throw std::system_error(errno,std::generic_category(),"fstat");
            if (!S_ISREG(st.st_mode) || st.st_size<0 ||
                (st.st_size>1024*1024 && st.st_blocks*512<st.st_size-1024*1024))
                throw std::runtime_error("requires complete GGUF storage, sparse checkpoint rejected");
            file.bytes=uint64_t(st.st_size);
            if (fcntl(file.fd,F_NOCACHE,1) < 0)
                throw std::system_error(errno,std::generic_category(),"F_NOCACHE");
            fcntl(file.fd,F_RDAHEAD,0);
        }
        // Check the final expert as well as the first, without multiplying
        // untrusted dimensions into a file offset that could wrap.
        if (t.offset>file.bytes || t.rowBytes()>(file.bytes-t.offset)/t.rows/copies)
            throw std::runtime_error("streamed tensor extends past end of file");
        t.fd = file.fd;
    }
};

void readAt(int fd, uint8_t * dst, uint64_t offset, size_t n) {
    while (n) {
        ssize_t r = pread(fd,dst,n,off_t(offset));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw std::system_error(errno,std::generic_category(),"pread");
        if (r == 0) throw std::runtime_error("unexpected EOF in streamed tensor");
        offset += r;
        dst += r;
        n -= r;
    }
}

// All graph execution uses a single scheduler. Worker threads only write to
// buffers whose future has not completed. Demand reads precede speculation.
class Readers {
    std::mutex lock;
    std::condition_variable ready;
    using Job = std::packaged_task<void()>;
    std::deque<Job> queue;
    std::deque<std::pair<uint64_t,Job>> guesses;
    std::vector<std::thread> threads;
    bool done = false;
    size_t running = 0;
    Clock::time_point start;
    double busy = 0;

    void worker() {
        while (true) {
            std::unique_lock<std::mutex> guard(lock);
            ready.wait(guard,[&]{ return done || !queue.empty() || !guesses.empty(); });
            if (queue.empty() && guesses.empty()) return;
            auto job = std::move(queue.empty() ? guesses.front().second : queue.front());
            if (queue.empty()) guesses.pop_front(); else queue.pop_front();
            if (++running == 1) start = Clock::now();
            guard.unlock();
            job();
            guard.lock();
            if (--running == 0) busy += elapsed(start);
        }
    }
    void finish() {
        { std::lock_guard<std::mutex> g(lock); done = true; }
        ready.notify_all();
        for (auto & t : threads) t.join();
    }
public:
    explicit Readers(unsigned n) {
        if (!n || n>16) throw std::runtime_error("invalid reader count");
        try { for (unsigned i=0; i<n; ++i) threads.emplace_back([this]{worker();}); }
        catch (...) { finish(); throw; }
    }
    ~Readers() { finish(); }
    std::shared_future<void> push(std::function<void()> f, bool speculative = false,
                                  bool ordered = false,uint64_t tag = 0) {
        Job job(std::move(f));
        auto future = job.get_future().share();
        {
            std::lock_guard<std::mutex> g(lock);
            if (speculative) guesses.emplace_back(tag,std::move(job));
            else if (ordered) queue.emplace_back(std::move(job));
            else queue.emplace_front(std::move(job));
        }
        ready.notify_one();
        return future;
    }
    // A predicted slot can still be waiting behind demand. Promote its job
    // in row order, retaining the original future and avoiding a second read.
    void promote(uint64_t tag) {
        std::lock_guard<std::mutex> g(lock);
        for (auto it=guesses.begin();it!=guesses.end();++it) {
            if (it->first!=tag) continue;
            queue.emplace_back(std::move(it->second));
            guesses.erase(it);
            break;
        }
    }
    double seconds() {
        std::lock_guard<std::mutex> g(lock);
        return busy + (running ? elapsed(start) : 0);
    }
};

struct Sample {
    uint64_t rss, footprint, compressed, available, swapouts, peakRSS;
    int64_t swapins;
    uint64_t wired;
};
Sample memory() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS)
        throw std::runtime_error("task_info failed");
    int64_t swapins = -1;
#ifdef TASK_VM_INFO_REV6_COUNT
    if (n >= TASK_VM_INFO_REV6_COUNT) swapins = info.ledger_swapins;
#endif
    vm_statistics64_data_t v{};
    n = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    auto result = host_statistics64(host,HOST_VM_INFO64,(host_info64_t)&v,&n);
    mach_port_deallocate(mach_task_self(),host);
    if (result != KERN_SUCCESS) throw std::runtime_error("host_statistics64 failed");
    // Treat only free and reclaimable file-backed pages as available.
    uint64_t file = std::min<uint64_t>(v.external_page_count,v.inactive_count+v.speculative_count);
    return {info.resident_size,info.phys_footprint,info.compressed,
            (v.free_count+file)*uint64_t(vm_page_size),v.swapouts,info.resident_size_peak,swapins,v.wire_count*uint64_t(vm_page_size)};
}

struct Slot {
    std::unique_ptr<Memory> storage;
    size_t bytes=0;
    std::array<std::shared_future<void>,3> loaded;
    unsigned parts=0;
    bool speculative = false, pinned = false;
    uint64_t key = 0;
    bool ready() const {
        for (unsigned j=0;j<parts;++j)
            if (loaded[j].wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                return false;
        return parts>0;
    }
    void wait() const { for (unsigned j=0;j<parts;++j) loaded[j].wait(); }
    void get() const { for (unsigned j=0;j<parts;++j) loaded[j].get(); }
};
} // namespace

Config Config::environment() {
    Config c;
    c.budget  = number("Q4_MEMORY_MIB",9536,512,12397)*MiB;
    c.cache   = number("Q4_CACHE_MIB",6976,1,12397)*MiB;
    c.threads = number("Q4_READERS",6,1,16);
    c.predict = number("Q4_PREFETCH",K,0,K);
    c.context = number("Q4_CONTEXT",4096,128,32768);
    c.gpu     = number("Q4_METAL",1,0,1);
    c.splitReads = number("Q4_SPLIT_READS",0,0,1);
    c.pipeline = number("Q4_PIPELINE",0,0,1);
    c.compact = number("Q4_COMPACT",0,0,1);
    c.queueDepth = number("Q4_QUEUE_DEPTH",4,4,8);
    if (c.queueDepth!=4 && c.queueDepth!=8)
        throw std::runtime_error("Q4_QUEUE_DEPTH must be 4 or 8");
    const char * mode=std::getenv("Q4_BATCH_PROJECT");
    c.batchHandoff=mode && !std::strcmp(mode,"handoff");
    c.routePlan=number("Q4_ROUTE_PLAN",0,0,1) || c.batchHandoff;
    return c;
}
bool enabled() { return number("Q4_STREAM",0,0,1) != 0; }

struct Engine::Impl {
    Config cfg;
    Files files;
    std::vector<Layer> layers;
    Tensor ple, token;
    unsigned experts;
    size_t stride = 0, maximum = 0, capacity = 0;
    uint64_t initialSwap = 0, lastSwap = 0;
    uint64_t compressionMark = 0;
    Clock::time_point pauseGrowth{};
    std::unique_ptr<Compute> compute;
    Stats metrics;
    std::list<Slot> lru;
    using Iter = std::list<Slot>::iterator;
    std::array<Iter,PromptDepth*K> active;
    unsigned held=0;
    bool batchPending=false, batchJoined=false;
    uint64_t nextSample=0;
    std::vector<Iter> index;
    size_t charged=0;
    std::array<unsigned,40> recentMiss{};
    const bool logRoutes=std::getenv("Q4_ROUTES")!=nullptr;
    const bool overlap=std::getenv("Q4_OVERLAP")!=nullptr;
    std::array<Iter,K> pending;
    // The scheduler owns the slots throughout encoding. No GPU access is
    // possible until commit and no eviction until retirement.
    static void finishReads(void * ctx) noexcept {
        auto & e=*static_cast<Impl *>(ctx);
        auto * trace=q4_prof();
        auto begin=Clock::now();
        bool ready=true;
        try {
            const unsigned count=e.batchPending ? e.held : K;
            for (unsigned j=0;j<count;++j) {
                auto i=e.batchPending ? e.active[j] : e.pending[j];
                if (trace && !i->ready()) ready=false;
                i->get();
                if (!e.batchPending) i->pinned=false;
            }
            if (e.batchPending) e.batchJoined=true;
        } catch (const std::exception & ex) {
            std::fprintf(stderr,"q4: deferred expert read failed: %s\n",ex.what());
            std::fflush(stderr);
            std::_Exit(70);
        }
        double wait=elapsed(begin);
        e.metrics.waitSeconds+=wait;
        if (trace) {
            ++trace->deferred;
            trace->ready_at_commit+=ready;
            trace->commit_wait+=wait*1000;
            trace->wait+=wait*1000;
        }
    }
    void releaseActive() {
        while (held) active[--held]->pinned=false;
    }
    void retire() {
        if (batchPending && !batchJoined) throw std::runtime_error("deferred route reads lost");
        compute->retire();
        if (batchPending) {
            releaseActive();
            batchPending=batchJoined=false;
        }
    }
    void flush() {
        compute->flush();
        ++metrics.queueFlushes;
        if (auto * p=q4_prof()) ++p->queue_flushes;
    }
    unsigned tokenCount=0;
    void record(unsigned layer,const Route & r) const {
        if (logRoutes)
            std::fprintf(stderr,"q4_route %c %u %d %d %d %d %d %d %d %d\n",
                         tokenCount==1?'d':'p',layer,r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]);
    }
    // A transition table stores the most recent winners conditional on the
    // previous layer's top-1. Unseen transitions fall back to temporal locality.
    std::vector<Route> transitions, previous;
    int lastWinner = -1;
    Readers io; // drains pending work before buffers or descriptors are freed

    Impl(Config c, std::vector<Layer> l, Tensor table, unsigned n, Tensor embedding)
        : cfg(c), layers(std::move(l)), ple(table), token(embedding), experts(n), io(c.threads) {
        if (n<K || n>256 || layers.empty() || layers.size()>40 || c.predict>K)
            throw std::runtime_error("unsupported MoE dimensions or reader count");
        if (cfg.queueDepth!=4 && cfg.queueDepth!=PromptDepth)
            throw std::runtime_error("unsupported prompt queue depth");
        index.assign(layers.size()*n,lru.end());
        transitions.resize(layers.size()*n);
        previous.resize(layers.size());
        for (auto & r : transitions) r.fill(-1);
        for (auto & r : previous) r.fill(-1);
        files.bind(ple);
        if (token.fd >= 0) files.bind(token);
        for (auto & layer : layers) {
            files.bind(layer.gate,n);
            files.bind(layer.up,n);
            files.bind(layer.down,n);
            if (layer.gate.rows!=layer.up.rows || layer.gate.cols!=layer.up.cols ||
                layer.gate.cols!=layer.down.rows || layer.gate.rows!=layer.down.cols ||
                layer.gate.cols>2048 || layer.gate.rows>512)
                throw std::runtime_error("invalid gate/up/down shapes");
            stride = std::max(stride,layer.bytes());
        }
        stride = (stride+16383) & ~size_t(16383);
        auto m = memory();
        initialSwap = lastSwap = m.swapouts;
        // FP32 recurrent state, KV/index cells, tokenization, compute graph,
        // Metal runtime, server buffers and allocator slack are outside the LRU.
        // Include the pinned draft, its KV, target feature taps and rollback
        // storage inside the same process cap. Recheck actual usage in adjust().
        const size_t companion = std::getenv("Q4_DFLASH") ? 512*MiB + c.context*size_t(8192) : 0;
        size_t reserve = c.dense + 640*MiB + c.context*size_t(32768) + companion;
        if (c.budget < reserve + K*stride || c.cache < K*stride)
            throw std::runtime_error("insufficient memory for dense weights, context and one complete route");
        if (c.dense && m.available < c.dense + companion + 384*MiB + K*stride)
            throw std::runtime_error("insufficient reclaimable memory for swap-free startup");
        maximum = std::min(c.cache,c.budget-reserve)/stride;
        capacity = K;
        compute = c.gpu ? metal() : cpu();
        for (auto & layer : layers) compute->prepare(layer);
        adjust();
    }
    ~Impl() { compute->cancelPending(); }

    Iter victim(bool speculative,size_t preferred=0) {
        // Prefer a completed, unpinned entry. Never reuse in-flight storage.
        Iter fallback = lru.end(),oldest=lru.end();
        unsigned seen=0;
        for (auto i = lru.end(); i != lru.begin();) {
            --i;
            if (i->pinned) continue;
            if (i->ready()) {
                if (!preferred || preferred==i->bytes) return i;
                if (oldest==lru.end()) oldest=i;
                if (++seen>=32) break;
            }
            if (fallback == lru.end()) fallback = i;
        }
        if (oldest!=lru.end()) return oldest;
        return speculative ? lru.end() : fallback;
    }
    void discard(Iter i) {
        i->wait();
        index[i->key]=lru.end();
        charged-=i->bytes;
        lru.erase(i);
        ++metrics.evictions;
    }
    void abortRoute() {
        // A read or enqueue may have failed before the slot was indexed.
        // Fence GPU users first, then join all parts of every issued read.
        // Clear failed futures so that an explicit retry reads fresh bytes.
        compute->cancelPending();
        held=0;
        batchPending=batchJoined=false;
        while (!lru.empty()) discard(lru.begin());
    }
    void shrink(size_t target,bool limitCount=false) {
        target = std::clamp<size_t>(target,K,maximum);
        while (charged>target*stride || (limitCount && lru.size()>target)) {
            auto i = victim(false);
            if (i == lru.end()) throw std::runtime_error("cannot evict pinned route");
            discard(i);
        }
        capacity = std::min(maximum,target);
    }
    void adjust() {
        auto m = memory();
        metrics.peakFootprint = std::max(metrics.peakFootprint,m.footprint);
        metrics.peakRSS = std::max(metrics.peakRSS,m.peakRSS);
        metrics.peakMetal = std::max(metrics.peakMetal,compute->metalBytes());
        metrics.compressed = std::max(metrics.compressed,m.compressed);
        metrics.swapouts = m.swapouts-initialSwap;
        metrics.swapins = m.swapins;
        auto used = std::max(m.rss,m.footprint);
        int64_t room = std::min<int64_t>(int64_t(cfg.budget)-int64_t(used)-192*int64_t(MiB),
                                        int64_t(m.available)-1024*int64_t(MiB));
        int64_t usedUnits=int64_t((charged+stride-1)/stride);
        int64_t target = usedUnits + room/int64_t(stride);
        // The Metal runtime can start with over 100 MiB already compressed.
        // React to new pressure once per event, not once per layer forever.
        if (!metrics.requests || m.compressed<compressionMark) compressionMark=m.compressed;
        if (m.swapouts>lastSwap || m.compressed>compressionMark+64*MiB) {
            // A 64 MiB compression increment used to discard gigabytes of
            // hot experts even when several GiB remained reclaimable.
            // Return the new charge during mild pressure. Escalate on low
            // host headroom or any system swapout activity.
            bool severe=m.swapouts>lastSwap || m.available<1536*MiB;
            int64_t giveBack=int64_t((m.compressed-compressionMark+stride-1)/stride);
            target = std::min(target,severe ? usedUnits/2 : usedUnits-giveBack);
            compressionMark = m.compressed;
            pauseGrowth = Clock::now()+std::chrono::seconds(severe ? 5 : 1);
        }
        if (Clock::now()<pauseGrowth) target=std::min(target,usedUnits);
        lastSwap = m.swapouts;
        shrink(size_t(std::max<int64_t>(K,target)));
        if (used>cfg.budget || m.available < 128*MiB) {
            shrink(K,true);
            auto now = memory();
            if (std::max(now.footprint,now.rss)>cfg.budget || now.available<128*MiB)
                throw std::runtime_error("memory pressure after cache eviction (MiB) RSS="+
                    std::to_string(now.rss/MiB)+" footprint="+std::to_string(now.footprint/MiB)+
                    " compressed="+std::to_string(now.compressed/MiB)+" reclaimable="+
                    std::to_string(now.available/MiB));
        }
    }

    uint64_t key(unsigned il, int id) const {
        if (il >= layers.size() || unsigned(id)>=experts) throw std::out_of_range("invalid expert id");
        return uint64_t(il)*experts+unsigned(id);
    }
    Iter acquire(unsigned il, int id, bool spec, bool ordered=false) {
        uint64_t tag = key(il,id);
        auto hit = index[tag];
        if (!spec) ++metrics.requests;
        if (hit != lru.end()) {
            auto i = hit;
            if (!spec) {
                if (i->ready()) ++metrics.hits;
                else {
                    ++metrics.joined;
                    if (ordered && i->speculative) io.promote(tag);
                }
                if (i->speculative) ++metrics.useful;
                i->speculative = false;
                i->pinned = true;
                lru.splice(lru.begin(),lru,i);
            }
            return i;
        }
        // Reserve whole worst-case routes, but charge each allocated buffer
        // at its actual 16 KiB page-rounded size. Reuse a nearby LRU victim
        // of the same size before paying for a new Metal allocation.
        size_t bytes=cfg.compact ? (layers[il].bytes()+16383)&~size_t(16383) : stride;
        Iter i=lru.end();
        while (charged+bytes>capacity*stride) {
            auto v=victim(spec,bytes);
            if (v==lru.end()) {
                if (spec) return v;
                throw std::runtime_error("cache too small for a complete route");
            }
            if (v->bytes==bytes) {
                i=v;
                i->wait();
                index[i->key]=lru.end();
                ++metrics.evictions;
                lru.splice(lru.begin(),lru,i);
                break;
            }
            discard(v);
        }
        if (i==lru.end()) {
            auto storage=compute->allocate(bytes);
            lru.emplace_front();
            i=lru.begin();
            i->storage=std::move(storage);
            i->bytes=bytes;
            charged+=bytes;
            metrics.peakCache=std::max<uint64_t>(metrics.peakCache,charged);
        }
        i->key = tag;
        i->speculative = spec;
        i->pinned = !spec;
        if (spec) ++metrics.predictions;
        const Layer & layer = layers[il];
        metrics.expertBytes += layer.bytes();
        auto dst = i->storage->data;
        i->parts=0;
        if (cfg.splitReads && !spec) {
            for (auto & t : {layer.gate,layer.up,layer.down}) {
                i->loaded[i->parts++]=io.push([dst,t,id] {
                    readAt(t.fd,dst,t.offset+id*t.bytes(),t.bytes());
                },false,ordered);
                dst+=t.bytes();
            }
        } else {
            i->loaded[i->parts++]=io.push([dst,layer,id] {
                size_t cursor = 0;
                for (auto & t : {layer.gate,layer.up,layer.down}) {
                    readAt(t.fd,dst+cursor,t.offset+id*t.bytes(),t.bytes());
                    cursor += t.bytes();
                }
            },spec,ordered,tag);
        }
        index[tag]=i;
        return i;
    }

    void snapshotStart() {
        if (metrics.requests==0) {
            rusage_info_v4 u{};
            if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t *)&u))
                metrics.startupReadBytes = u.ri_diskio_bytesread;
        }
    }
    void sample(unsigned il) {
        if (!held && (metrics.requests>=nextSample || !il)) {
            adjust();
            nextSample=metrics.requests+8*K;
        }
    }
    void predict(unsigned il,const Route & r,const Route * nextToken) {
        // In layer-major prefill only the final row lines up with the saved
        // winner of the previous layer, including a cropped last FFN.
        if (!nextToken) {
            if (il && lastWinner>=0) transitions[il*experts+lastWinner] = r;
            previous[il] = r;
            lastWinner = r[0];
        }
        const unsigned next = nextToken ? il : (il+1)%layers.size();
        auto & guess = transitions[next*experts+r[0]];
        const Route & predicted = nextToken ? *nextToken : (guess[0]<0 ? previous[next] : guess);
        for (unsigned j=0; j<cfg.predict && predicted[j]>=0; ++j)
            acquire(next,predicted[j],true);
    }

    bool plan(unsigned il,const int32_t * ids,const float * scores,const float * x,
              float * out,size_t rows) {
        if (!cfg.routePlan || !cfg.pipeline || !cfg.gpu || rows<2 || rows>PromptDepth) return false;
        if (!ids || !scores || !x || !out) throw std::invalid_argument("missing route plan data");
        const auto & layer=layers.at(il);
        if (layer.gate.cols!=2048 || layer.gate.rows!=512) return false;
        retire();
        if (held) throw std::runtime_error("unfinished prompt queue before route plan");
        snapshotStart();
        auto * trace=q4_prof();
        double t0=trace ? q4_clock_ms() : 0;
        sample(il);
        // This bound includes every rank even if all rows select disjoint
        // experts. If it cannot fit, leave the regular row scheduler in charge.
        if (capacity<rows*K) {
            if (trace) trace->adjust+=q4_clock_ms()-t0;
            return false;
        }
        Group slots[PromptDepth];
        Scores weights[PromptDepth];
        Route last;
        for (size_t t=0;t<rows;++t) {
            std::copy_n(ids+t*K,K,last.begin());
            std::copy_n(scores+t*K,K,weights[t].begin());
            record(il,last);
            // An LRU hit of the last row cannot be evicted for row zero.
            for (int id:last) {
                auto i=index[key(il,id)];
                if (i!=lru.end()) i->pinned=true;
            }
        }
        if (trace) trace->adjust+=q4_clock_ms()-t0;
        auto accountWait=[&](Clock::time_point begin) {
            double dt=elapsed(begin);
            metrics.waitSeconds+=dt;
            if (trace) trace->wait+=dt*1000;
        };
        auto start=Clock::now();
        // The first occurrence allocates and indexes a slot immediately.
        // Duplicates share that slot and future but retain all ranks/scores.
        for (size_t t=0;t<rows;++t) {
            for (unsigned j=0;j<K;++j) {
                auto i=acquire(il,ids[t*K+j],false,true);
                active[held++]=i;
                slots[t][j]=i->storage.get();
            }
        }
        accountWait(start);
        if (trace) t0=q4_clock_ms();
        predict(il,last,nullptr);
        if (trace) trace->predict+=q4_clock_ms()-t0;
        start=Clock::now();
        // Final-layer snapshots must include all I/O waits. The graph hook
        // commits only after finishReads has checked every future.
        bool handed=cfg.batchHandoff && il+1<layers.size() &&
            compute->tryBatchHandoff(layer,slots,x,weights,out,unsigned(rows));
        double computeTime=elapsed(start);
        if (handed) {
            auto * hand=q4_next();
            if (!hand->encode || hand->join_reads) throw std::runtime_error("missing batch handoff");
            batchPending=true;
            hand->stream=this;
            hand->join_reads=&finishReads;
            metrics.combined+=rows;
            ++metrics.batchHandoffs;
            metrics.batchHandoffRows+=rows;
        } else {
            for (size_t t=0;t<rows;++t) {
                start=Clock::now();
                for (unsigned j=0;j<K;++j) active[t*K+j]->get();
                accountWait(start);
                start=Clock::now();
                compute->enqueue(layer,slots[t],x+t*layer.gate.cols,weights[t],out+t*layer.gate.cols);
                if ((t+1)%cfg.queueDepth==0 || t+1==rows) flush();
                computeTime+=elapsed(start);
            }
            releaseActive();
            metrics.pipelined+=rows;
        }
        metrics.computeSeconds+=computeTime;
        metrics.layerRows[il]+=rows;
        ++metrics.plannedLayers;
        metrics.plannedRows+=rows;
        if (trace) {
            trace->moe+=computeTime*1000;
            trace->moe_calls+=rows;
            ++trace->planned_layers;
            trace->planned_rows+=rows;
        }
        return true;
    }

    void forward(unsigned il, const Route & r, const Scores & w,
                 const float * x, float * out, const Route * nextToken,bool prompt,
                 const int32_t * following,size_t count) {
        retire();
        if (!x || !out || (count && !following)) throw std::invalid_argument("missing route data");
        if (held && (!prompt || active[0]->key/experts!=il))
            throw std::runtime_error("unfinished prompt queue before route");
        record(il,r);
        snapshotStart();
        auto * trace=q4_prof();
        double t0=trace ? q4_clock_ms() : 0;
        sample(il);
        std::array<Iter,K> slots;
        Group buffers;
        // Pin *all* hits before issuing misses, even if an old hit is LRU.
        unsigned missed=0;
        for (int id : r) {
            auto i = index[key(il,id)];
            if (i!=lru.end()) i->pinned = true;
            else ++missed;
        }
        if (!prompt) recentMiss[il]=missed;
        if (trace) trace->adjust+=q4_clock_ms()-t0;
        auto start = Clock::now();
        for (unsigned j=0; j<K; ++j) slots[j] = acquire(il,r[j],false);
        // Only defer a single-row route if it actually has a pending read.
        auto * hand=q4_next();
        bool defer=overlap && cfg.gpu && !prompt && il+1<layers.size() &&
            hand->source && hand->source->data==out && ggml_nelements(hand->source)==layers[il].gate.cols &&
            std::any_of(slots.begin(),slots.end(),[](const Iter & i){ return !i->ready(); });
        for (unsigned j=0; j<K; ++j) {
            if (!defer) slots[j]->get();
            buffers[j] = slots[j]->storage.get();
        }
        double waited=elapsed(start);
        metrics.waitSeconds += waited;
        if (trace) { trace->wait+=1000*waited; t0=q4_clock_ms(); }
        predict(il,r,nextToken);
        if (prompt && cfg.pipeline && capacity>=2*cfg.queueDepth*K) {
            // These exact selections are already known in the prompt graph.
            // Keep the queue bounded to the same depth as GPU work in flight.
            for (size_t t=0;t<std::min<size_t>(count,cfg.queueDepth-1);++t)
                for (unsigned j=0;j<cfg.predict;++j)
                    acquire(il,following[t*K+j],true);
        }
        if (trace) trace->predict+=q4_clock_ms()-t0;
        start = Clock::now();
        if (prompt && cfg.gpu && cfg.pipeline && capacity>=cfg.queueDepth*K) {
            // Keep every referenced slot pinned, including duplicates. Drain
            // the small queue before changing capacity or leaving this layer.
            compute->enqueue(layers[il],buffers,x,w,out);
            for (auto i:slots) active[held++]=i;
            ++metrics.pipelined;
            if (held==cfg.queueDepth*K || !nextToken) {
                flush();
                releaseActive();
            }
        } else {
            compute->run(layers[il],buffers,x,w,out);
            if (q4_next()->encode) ++metrics.combined;
            if (defer) {
                if (!hand->encode || hand->join_reads) throw std::runtime_error("missing deferred handoff");
                pending=slots;
                hand->stream=this;
                hand->join_reads=&finishReads;
            } else {
                for (auto i : slots) i->pinned=false;
            }
        }
        double computeTime=elapsed(start);
        if (trace) { trace->moe+=1000*computeTime; trace->moe_calls++; }
        metrics.computeSeconds += computeTime;
        ++metrics.layerRows[il];
    }
};

Engine::Engine(Config cfg,std::vector<Layer> l,Tensor table,unsigned n,Tensor embedding)
  : p(std::make_unique<Impl>(cfg,std::move(l),table,n,embedding)), headDim(table.cols), tokenDim(embedding.cols) {
    for (unsigned i=0; i<p->layers.size(); ++i) nodes.push_back({this,i});
}
Engine::~Engine() = default;
void Engine::moe(unsigned layer,const Route & r,const Scores & w,const float * x,float * out,
                 const Route * next,bool prompt,const int32_t * following,size_t count) {
    try { p->forward(layer,r,w,x,out,next,prompt,following,count); }
    catch (...) { p->abortRoute(); throw; }
}
bool Engine::tryPlan(unsigned layer,const int32_t * ids,const float * weights,
                     const float * x,float * out,size_t rows) {
    try { return p->plan(layer,ids,weights,x,out,rows); }
    catch (...) { p->abortRoute(); throw; }
}
// Called only on the server's inference thread between completed requests.
void Engine::idle() {
    if (p->batchPending) p->retire();
    if (p->held) { p->abortRoute(); return; }
    if (p->lru.size()<=K) return;
    p->retire();
    const auto used=p->charged;
    p->adjust();
    if (used>p->charged && std::getenv("Q4_STATS"))
        std::fprintf(stderr,"q4_idle released=%zu remaining=%zu\n",used-p->charged,p->charged);
}

void Engine::trim(size_t slots) { p->retire(); p->shrink(slots,true); }

bool Engine::continuation(q4_chain & c,unsigned il,bool completed) {
    auto & e=*p;
    if (il>=e.layers.size()) throw std::out_of_range("invalid continuation layer");
    if (!completed) {
        if (!e.cfg.gpu || il>=39 || e.held || e.experts!=256 || e.lru.size()<64 ||
            e.recentMiss[il]>=2) return false;
        // No cache mutation between this snapshot and the graph fence.
        // In-flight or failed reads cannot enter the Metal address table.
        std::array<Memory *,256> slots{};
        unsigned available=0;
        for (int id=0;id<256;++id) {
            auto hit=e.index[il*256+id];
            if (hit==e.lru.end() || !hit->ready()) continue;
            hit->get();
            slots[id]=hit->storage.get();
            ++available;
        }
        if (available<K) return false;
        return e.compute->continuation(c,e.layers[il],slots);
    }
    if (!c.decision || *c.decision>1) throw std::runtime_error("missing GPU route decision");
    ++e.metrics.attempts;
    if (!*c.decision) return false;
    Route r;
    std::memcpy(r.data(),c.decision+1,sizeof(r));
    e.record(il,r);
    for (int id:r) {
        auto it=e.index[e.key(il,id)];
        if (it==e.lru.end() || !it->ready())
            throw std::runtime_error("invalid GPU route hit");
        if (it->speculative) ++e.metrics.useful;
        it->speculative=false;
        e.lru.splice(e.lru.begin(),e.lru,it);
    }
    e.recentMiss[il]=0;
    if (il && e.lastWinner>=0) e.transitions[il*e.experts+e.lastWinner]=r;
    e.previous[il]=r;
    e.lastWinner=r[0];
    e.metrics.requests+=K;
    e.metrics.hits+=K;
    ++e.metrics.paired;
    ++e.metrics.layerRows[il];
    return true;
}

void Engine::gather(const int32_t * ids,size_t n,float * out,bool tokens) {
    if (tokens) p->tokenCount=n;
    auto t = tokens ? p->token : p->ple;
    size_t width = t.rowBytes();
    for (size_t i=0; i<n; ++i)
        if (unsigned(ids[i])>=t.rows) throw std::out_of_range("embedding row outside checkpoint");
    for (size_t b=0; b<n; b+=64) {
        size_t count = std::min<size_t>(64,n-b);
        std::vector<std::shared_future<void>> futures;
        auto scratch = std::make_shared<std::vector<uint8_t>>(width*count);
        auto begin = Clock::now();
        for (size_t i=0; i<count; ++i) {
            size_t row = ids[b+i];
            futures.emplace_back(p->io.push([t,scratch,i,width,row] {
                readAt(t.fd,scratch->data()+i*width,t.offset+row*width,width);
            }));
        }
        for (size_t i=0; i<count; ++i) {
            futures[i].get();
            expand(t.type,scratch->data()+i*width,t.cols,out+(b+i)*t.cols);
        }
        double waited=elapsed(begin);
        p->metrics.waitSeconds += waited;
        if (auto * trace=q4_prof()) {
            trace->wait+=1000*waited;
            if (tokens) trace->tokens+=count;
        }
        if (tokens) p->metrics.tokenBytes += width*count;
        else {
            p->metrics.pleBytes += width*count;
            p->metrics.rows += count;
        }
    }
}
Stats Engine::stats() {
    Stats s = p->metrics;
    auto m = memory();
    s.peakRSS = std::max(s.peakRSS,m.peakRSS);
    s.swapouts = m.swapouts-p->initialSwap;
    s.swapins = m.swapins;
    s.peakMetal = std::max(s.peakMetal,p->compute->metalBytes());
    s.available = m.available;
    s.wired = m.wired;
    s.thermal = thermalState();
    struct xsw_usage usage{};
    size_t size=sizeof(usage);
    if (!sysctlbyname("vm.swapusage",&usage,&size,nullptr,0)) s.swapUsed=usage.xsu_used;
    struct rusage cpu{};
    if (!getrusage(RUSAGE_SELF,&cpu)) {
        s.cpuUs=(cpu.ru_utime.tv_sec+cpu.ru_stime.tv_sec)*1000000ull +
                cpu.ru_utime.tv_usec+cpu.ru_stime.tv_usec;
    }
    s.compressed = std::max(s.compressed,m.compressed);
    rusage_info_v4 u{};
    if (!proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t *)&u)) {
        s.readBytes = u.ri_diskio_bytesread;
        s.peakFootprint = std::max<uint64_t>(s.peakFootprint,u.ri_lifetime_max_phys_footprint);
    }
    s.ioSeconds = p->io.seconds();
    s.capacity = p->capacity*p->stride;
    s.cache = p->charged;
    return s;
}
std::string Stats::json() const {
    std::ostringstream os;
    os << "{\"requests\":" << requests << ",\"ready_hits\":" << hits
       << ",\"inflight_hits\":" << joined << ",\"predictions\":" << predictions
       << ",\"predictions_used\":" << useful << ",\"evictions\":" << evictions
       << ",\"expert_bytes_issued\":" << expertBytes << ",\"engram_bytes\":" << pleBytes << ",\"token_bytes\":" << tokenBytes
       << ",\"engram_rows\":" << rows << ",\"cache_bytes\":" << cache
       << ",\"capacity_bytes\":" << capacity << ",\"peak_cache_bytes\":" << peakCache
       << ",\"peak_metal_allocated_bytes\":" << peakMetal << ",\"system_wired_bytes\":" << wired
       << ",\"reclaimable_bytes\":" << available << ",\"system_swap_used_bytes\":" << swapUsed
       << ",\"cpu_us\":" << cpuUs << ",\"thermal_state\":" << thermal
       << ",\"peak_rss_bytes\":" << peakRSS << ",\"peak_footprint_bytes\":" << peakFootprint
       << ",\"peak_compressed_bytes\":" << compressed << ",\"system_swapout_pages\":" << swapouts
       << ",\"task_ledger_swapins\":" << swapins
       << ",\"process_read_bytes\":" << readBytes << ",\"startup_read_bytes\":" << startupReadBytes
       << ",\"io_busy_s\":" << ioSeconds << ",\"route_wait_s\":" << waitSeconds
       << ",\"moe_compute_s\":" << computeSeconds
       << ",\"combined_rows\":" << combined << ",\"pipelined_rows\":" << pipelined
       << ",\"planned_layers\":" << plannedLayers << ",\"planned_rows\":" << plannedRows
       << ",\"queue_flushes\":" << queueFlushes << ",\"batch_handoffs\":" << batchHandoffs
       << ",\"batch_handoff_rows\":" << batchHandoffRows
       << ",\"pair_attempts\":" << attempts << ",\"paired_rows\":" << paired
       << ",\"layer_rows\":[";
    for (unsigned i=0; i<layerRows.size(); ++i) os << (i?",":"") << layerRows[i];
    os << "]}";
    return os.str();
}
} // namespace q4
