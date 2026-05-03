#include "ane_runtime.h"

#import <objc/message.h>
#import <objc/runtime.h>

#include <cstdio>
#include <dlfcn.h>

namespace ane {
namespace {

constexpr const char * k_ane_framework_path =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

struct AneClasses {
    Class descriptor;
    Class model;
    Class request;
    Class io_surface_object;
};

bool resolve_classes(AneClasses * classes) {
    classes->descriptor = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    classes->model = NSClassFromString(@"_ANEInMemoryModel");
    classes->request = NSClassFromString(@"_ANERequest");
    classes->io_surface_object = NSClassFromString(@"_ANEIOSurfaceObject");
    return classes->descriptor && classes->model &&
           classes->request && classes->io_surface_object;
}

IOSurfaceRef make_byte_surface(NSUInteger bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef) @{
        (id) kIOSurfaceWidth: @(bytes),
        (id) kIOSurfaceHeight: @1,
        (id) kIOSurfaceBytesPerElement: @1,
        (id) kIOSurfaceBytesPerRow: @(bytes),
        (id) kIOSurfaceAllocSize: @(bytes),
        (id) kIOSurfacePixelFormat: @0,
    });
}

void write_model_files(NSString * tmp_dir, const ProgramSpec & spec) {
    NSFileManager * fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[tmp_dir stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES
                         attributes:nil
                              error:nil];

    [spec.mil writeToFile:[tmp_dir stringByAppendingPathComponent:@"model.mil"]
               atomically:YES];

    [spec.weight_files enumerateKeysAndObjectsUsingBlock:
        ^(NSString * path, NSData * data, BOOL * /*stop*/) {
            NSString * rel = [path hasPrefix:@"@model_path/"]
                ? [path substringFromIndex:12]
                : path;
            NSString * full = [tmp_dir stringByAppendingPathComponent:rel];
            NSString * dir = [full stringByDeletingLastPathComponent];
            [fm createDirectoryAtPath:dir
                withIntermediateDirectories:YES
                             attributes:nil
                                  error:nil];
            [data writeToFile:full atomically:YES];
        }];
}

}  // namespace

bool load_runtime() {
    static bool loaded = false;
    if (loaded) {
        return true;
    }

    void * handle = dlopen(k_ane_framework_path, RTLD_NOW);
    if (!handle) {
        std::fprintf(stderr, "ane: dlopen failed: %s\n", dlerror());
        return false;
    }

    loaded = true;
    return true;
}

Program * compile_program(const ProgramSpec & spec) {
    if (!load_runtime()) {
        return nullptr;
    }

    AneClasses classes;
    if (!resolve_classes(&classes)) {
        std::fprintf(stderr, "ane: failed to resolve private _ANEClient classes\n");
        return nullptr;
    }

    id descriptor = ((id (*)(Class, SEL, id, id, id)) objc_msgSend)(
        classes.descriptor,
        @selector(modelWithMILText:weights:optionsPlist:),
        spec.mil,
        spec.weight_dict ?: @{},
        nil);
    if (!descriptor) {
        return nullptr;
    }

    id model = ((id (*)(Class, SEL, id)) objc_msgSend)(
        classes.model,
        @selector(inMemoryModelWithDescriptor:),
        descriptor);
    if (!model) {
        return nullptr;
    }

    id hex_id = ((id (*)(id, SEL)) objc_msgSend)(
        model,
        @selector(hexStringIdentifier));
    NSString * tmp_dir = [NSTemporaryDirectory() stringByAppendingPathComponent:hex_id];
    write_model_files(tmp_dir, spec);

    NSError * error = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
        model,
        @selector(compileWithQoS:options:error:),
        21,
        @{},
        &error);
    if (!ok) {
        std::fprintf(stderr, "ane: compile failed: %s\n",
                     error ? [[error description] UTF8String] : "unknown");
        [[NSFileManager defaultManager] removeItemAtPath:tmp_dir error:nil];
        return nullptr;
    }

    ok = ((BOOL (*)(id, SEL, unsigned int, id, NSError **)) objc_msgSend)(
        model,
        @selector(loadWithQoS:options:error:),
        21,
        @{},
        &error);
    if (!ok) {
        std::fprintf(stderr, "ane: load failed: %s\n",
                     error ? [[error description] UTF8String] : "unknown");
        [[NSFileManager defaultManager] removeItemAtPath:tmp_dir error:nil];
        return nullptr;
    }

    auto * program = new Program;
    program->model = model;
    program->tmp_dir = tmp_dir;

    NSMutableArray * input_objects = [NSMutableArray arrayWithCapacity:spec.input_bytes.size()];
    NSMutableArray * input_indices = [NSMutableArray arrayWithCapacity:spec.input_bytes.size()];
    NSMutableArray * output_objects = [NSMutableArray arrayWithCapacity:spec.output_bytes.size()];
    NSMutableArray * output_indices = [NSMutableArray arrayWithCapacity:spec.output_bytes.size()];

    for (size_t i = 0; i < spec.input_bytes.size(); ++i) {
        IoBinding binding;
        binding.bytes = spec.input_bytes[i];
        binding.k = spec.input_k[i];
        binding.m = spec.input_m[i];
        binding.surface = make_byte_surface(binding.bytes);
        binding.scratch.resize(binding.bytes / sizeof(float));
        program->inputs.push_back(binding);

        [input_objects addObject:((id (*)(Class, SEL, IOSurfaceRef)) objc_msgSend)(
            classes.io_surface_object,
            @selector(objectWithIOSurface:),
            program->inputs.back().surface)];
        [input_indices addObject:@((int) i)];
    }

    for (size_t i = 0; i < spec.output_bytes.size(); ++i) {
        IoBinding binding;
        binding.bytes = spec.output_bytes[i];
        binding.k = spec.output_k[i];
        binding.m = spec.output_m[i];
        binding.surface = make_byte_surface(binding.bytes);
        binding.scratch.resize(binding.bytes / sizeof(float));
        program->outputs.push_back(binding);

        [output_objects addObject:((id (*)(Class, SEL, IOSurfaceRef)) objc_msgSend)(
            classes.io_surface_object,
            @selector(objectWithIOSurface:),
            program->outputs.back().surface)];
        [output_indices addObject:@((int) i)];
    }

    program->request = ((id (*)(Class, SEL, id, id, id, id, id, id, id)) objc_msgSend)(
        classes.request,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        input_objects,
        input_indices,
        output_objects,
        output_indices,
        nil,
        nil,
        @0);

    return program;
}

bool evaluate_program(Program * program) {
    NSError * error = nil;
    BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **)) objc_msgSend)(
        program->model,
        @selector(evaluateWithQoS:options:request:error:),
        21,
        @{},
        program->request,
        &error);

    if (!ok) {
        std::fprintf(stderr, "ane: evaluate failed: %s\n",
                     error ? [[error description] UTF8String] : "unknown");
    }

    return ok;
}

void free_program(Program * program) {
    if (!program) {
        return;
    }

    NSError * error = nil;
    if (program->model) {
        ((BOOL (*)(id, SEL, unsigned int, NSError **)) objc_msgSend)(
            program->model,
            @selector(unloadWithQoS:error:),
            21,
            &error);
    }

    for (IoBinding & binding : program->inputs) {
        if (binding.surface) {
            CFRelease(binding.surface);
        }
    }
    for (IoBinding & binding : program->outputs) {
        if (binding.surface) {
            CFRelease(binding.surface);
        }
    }

    if (program->tmp_dir) {
        [[NSFileManager defaultManager] removeItemAtPath:program->tmp_dir error:nil];
    }

    program->model = nil;
    program->request = nil;
    program->tmp_dir = nil;
    delete program;
}

}  // namespace ane
