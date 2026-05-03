#pragma once

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>

#include <cstddef>
#include <vector>

namespace ane {

struct IoBinding {
    IOSurfaceRef surface = nullptr;
    NSUInteger bytes = 0;
    int k = 0;
    int m = 0;
    std::vector<float> scratch;
};

struct ProgramSpec {
    NSData * mil = nil;
    NSDictionary<NSString *, NSDictionary *> * weight_dict = nil;
    NSDictionary<NSString *, NSData *> * weight_files = nil;
    std::vector<size_t> input_bytes;
    std::vector<size_t> output_bytes;
    std::vector<int> input_k;
    std::vector<int> input_m;
    std::vector<int> output_k;
    std::vector<int> output_m;
};

struct Program {
    id model = nil;
    id request = nil;
    NSString * tmp_dir = nil;
    std::vector<IoBinding> inputs;
    std::vector<IoBinding> outputs;
};

bool load_runtime();
Program * compile_program(const ProgramSpec & spec);
bool evaluate_program(Program * program);
void free_program(Program * program);

}  // namespace ane
