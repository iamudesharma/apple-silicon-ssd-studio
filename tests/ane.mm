// Optional Core ML probe for the first shared expert or the QKV projection.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void require(bool success,NSError * err, const char * fallback) {
    if (!success) throw std::runtime_error(err ? err.localizedDescription.UTF8String : fallback);
}
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1.e-6; }
#include "overlap.hpp"

static NSArray * placement(NSURL * compiled,MLModelConfiguration * config) {
    dispatch_semaphore_t ready=dispatch_semaphore_create(0);
    __block MLComputePlan * plan=nil;
    __block NSError * problem=nil;
    [MLComputePlan loadContentsOfURL:compiled configuration:config
        completionHandler:^(MLComputePlan * computed,NSError * error) {
            plan=computed;
            problem=error;
            dispatch_semaphore_signal(ready);
        }];
    require(dispatch_semaphore_wait(ready,dispatch_time(DISPATCH_TIME_NOW,120*NSEC_PER_SEC))==0,
            nil,"Core ML plan timed out");
    require(plan!=nil,problem,"Core ML plan failed");
    NSMutableArray * result=[NSMutableArray array];
    for (MLModelStructureProgramOperation * op in plan.modelStructure.program.functions[@"main"].block.operations) {
        if ([op.operatorName isEqualToString:@"const"]) continue;
        MLComputePlanDeviceUsage * use=[plan computeDeviceUsageForMLProgramOperation:op];
        NSMutableArray * supported=[NSMutableArray array];
        for (id device in use.supportedComputeDevices)
            [supported addObject:NSStringFromClass([device class])];
        [result addObject:@{@"op":op.operatorName,
            @"preferred":use?NSStringFromClass([use.preferredComputeDevice class]):@"unknown",
            @"supported":supported}];
    }
    require(result.count>0,nil,"empty compute plan");
    return result;
}

static void measure(NSString * name,MLComputeUnits mode,NSURL * compiled,NSString * folder,int n,
                    RoutedProbe * routed=nullptr) {
    auto config=[MLModelConfiguration new];
    config.computeUnits=mode;
    auto plan=placement(compiled,config);
    NSError * err=nil;
    auto model=[MLModel modelWithContentsOfURL:compiled configuration:config error:&err];
    require(model!=nil,err,"load failed");
    auto x=[[MLMultiArray alloc] initWithShape:@[@1,@2048,@1,@(n)]
                                     dataType:MLMultiArrayDataTypeFloat32 error:&err];
    require(x!=nil,err,"input allocation");
    NSData * raw=[NSData dataWithContentsOfFile:[folder stringByAppendingPathComponent:@"input.f32"]];
    NSData * ref=[NSData dataWithContentsOfFile:[folder stringByAppendingPathComponent:@"reference.f32"]];
    int channels=int(ref.length/(n*sizeof(float)));
    require(raw.length==2048*n*sizeof(float) && (channels==2048 || channels==12288),nil,"invalid fixture");
    std::memcpy(x.dataPointer,raw.bytes,raw.length);
    auto input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x":x} error:&err];
    require(input!=nil,err,"features failed");
    std::vector<double> times;
    double squares=0,energy=0,maxAbs=0;
    constexpr int warmups=10,samples=60;
    for (int i=0;i<warmups+samples;++i) @autoreleasepool {
        double start=now();
        id<MLFeatureProvider> output=[model predictionFromFeatures:input error:&err];
        double elapsed=now()-start;
        require(output!=nil,err,"prediction failed");
        if (i>=warmups) times.push_back(elapsed);
        if (i==warmups) {
            auto array=[output featureValueForName:output.featureNames.anyObject].multiArrayValue;
            require(array.count==n*channels,nil,"unexpected output shape");
            auto * y=static_cast<const float *>(ref.bytes);
            for (int c=0;c<channels;++c) for (int t=0;t<n;++t) {
                double v=array[@[@0,@(c),@0,@(t)]].doubleValue;
                double expected=y[c*n+t],d=v-expected;
                squares+=d*d;
                energy+=expected*expected;
                maxAbs=std::max(maxAbs,std::abs(d));
            }
            require(energy>0 && std::isfinite(squares),nil,"bad output");
        }
    }
    std::sort(times.begin(),times.end());
    NSDictionary * row=@{@"mode":name,@"tokens":@(n),@"outputs":@(channels),@"samples":@(samples),@"warmups":@(warmups),
                         @"median_ms":@((times[29]+times[30])/2),@"p95_ms":@(times[56]),
                         @"relative_l2":@(std::sqrt(squares/energy)),@"max_abs":@(maxAbs),@"plan":plan};
    if (routed) {
        require(channels==2048,nil,"overlap requires a shared expert");
        NSMutableDictionary * extended=[row mutableCopy];
        extended[@"paired"] = routed->compare(model,input,raw,n);
        row=extended;
    }
    auto json=[NSJSONSerialization dataWithJSONObject:row options:0 error:&err];
    require(json!=nil,err,"serialize failed");
    fwrite(json.bytes,1,json.length,stdout);
    puts(""); fflush(stdout);
}
int main(int argc,char ** argv) try {
    if (argc!=2 && argc!=3) throw std::runtime_error("usage: q4-ane exported-directory [first-shard.gguf]");
    auto routed=argc==3 ? std::make_unique<RoutedProbe>(argv[2]) : nullptr;
    for (int n:{1,32}) @autoreleasepool {
        auto folder=[[NSString stringWithUTF8String:argv[1]] stringByAppendingPathComponent:@(n).stringValue];
        auto url=[NSURL fileURLWithPath:[folder stringByAppendingPathComponent:@"expert.mlpackage"]];
        NSError * err=nil;
        auto compiled=[MLModel compileModelAtURL:url error:&err];
        require(compiled!=nil,err,"model compilation failed");
        @try {
            @autoreleasepool { measure(@"cpu",MLComputeUnitsCPUOnly,compiled,folder,n,routed.get()); }
            @autoreleasepool { measure(@"cpu_gpu",MLComputeUnitsCPUAndGPU,compiled,folder,n); }
            @autoreleasepool { measure(@"cpu_ane",MLComputeUnitsCPUAndNeuralEngine,compiled,folder,n,routed.get()); }
            @autoreleasepool { measure(@"all",MLComputeUnitsAll,compiled,folder,n); }
        } @finally {
            // Core ML returns a temporary, caller-owned compilation directory.
            [[NSFileManager defaultManager] removeItemAtURL:compiled error:nil];
        }
    }
    return 0;
} catch(const std::exception & e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
