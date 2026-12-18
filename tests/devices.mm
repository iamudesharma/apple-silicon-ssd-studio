// Enumerate real Core ML devices without changing power settings or loading a model.
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main() {
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            NSMutableArray * devices = [NSMutableArray array];
            NSArray * available=MLModel.availableComputeDevices;
            for (id<MLComputeDeviceProtocol> d in MLAllComputeDevices()) {
                NSMutableDictionary * info=[@{@"device":NSStringFromClass([d class]),
                                               @"available":[NSNumber numberWithBool:[available containsObject:d]]} mutableCopy];
                if ([d isKindOfClass:[MLNeuralEngineComputeDevice class]])
                    info[@"cores"]=@(((MLNeuralEngineComputeDevice *)d).totalCoreCount);
                if ([d isKindOfClass:[MLGPUComputeDevice class]])
                    info[@"name"]=((MLGPUComputeDevice *)d).metalDevice.name;
                [devices addObject:info];
            }
            NSData * json=[NSJSONSerialization dataWithJSONObject:devices options:NSJSONWritingPrettyPrinted error:nil];
            if (!json) return 1;
            fwrite(json.bytes,1,json.length,stdout);
            puts("");
            return 0;
        }
        return 2;
    }
}
