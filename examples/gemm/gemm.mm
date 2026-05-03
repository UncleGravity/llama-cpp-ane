// Proof of concept: fp32 MxK by KxN matmul on the Apple Neural Engine,
// expressed as a 1x1 conv and submitted via the private _ANEClient APIs
// (M4 / H16G).
//
// The compute is C = A @ B with:
//   A (input, fp32) shape [M, K]    -> ANE input  tensor [1, K, 1, M]  (NCHW)
//   B (weight, fp16) shape [K, N]   -> ANE weight tensor [N, K, 1, 1]  (cout-major)
//   C (output, fp32) shape [M, N]   -> ANE output tensor [1, N, 1, M]  (NCHW)
//
// Selector signatures and weight-blob layout lifted from
//   https://github.com/maderix/ANE/blob/main/bridge/ane_bridge.m
//
// Usage:
//   ./ane_gemm                    # default sweep over llama-shaped matmuls
//   ./ane_gemm <M> <K> <N>        # benchmark a single shape

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <mach/mach_time.h>

#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>

#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

constexpr const char *k_ane_framework_path =
    "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";

constexpr const char *k_weight_path = "@model_path/weights/weight.bin";

using fp16_t = __fp16;
static_assert(sizeof(fp16_t) == 2, "expected __fp16 to be 2 bytes");

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

static mach_timebase_info_data_t g_tb;

static double ticks_to_ms(uint64_t t) {
    return (double)t * g_tb.numer / g_tb.denom / 1e6;
}

// ---------------------------------------------------------------------------
// CPU reference (fp16 round on B mirrors what ANE actually computes)
// ---------------------------------------------------------------------------

static void cpu_matmul_ref(const float *A, const float *B,
                           float *C, int M, int K, int N) {
    std::vector<float> Bq((size_t)K * N);
    for (int i = 0; i < K * N; ++i) Bq[i] = (float)(fp16_t)B[i];
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0f, A, K, Bq.data(), N, 0.0f, C, N);
}

static int count_mismatches(const float *expected, const float *actual,
                            int n, float atol, float rtol) {
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const float tol = atol + rtol * std::fabs(expected[i]);
        if (std::fabs(expected[i] - actual[i]) > tol) ++bad;
    }
    return bad;
}

// ---------------------------------------------------------------------------
// Layout helpers: A[M,K] <-> NCHW [1,K,1,M] and C[M,N] <-> NCHW [1,N,1,M]
// ---------------------------------------------------------------------------

static void pack_input_nchw(const float *A, float *dst, int M, int K) {
    for (int k = 0; k < K; ++k) {
        for (int m = 0; m < M; ++m) {
            dst[k * M + m] = A[m * K + k];
        }
    }
}

static void unpack_output_nchw(const float *src, float *C, int M, int N) {
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            C[m * N + n] = src[n * M + m];
        }
    }
}

// ---------------------------------------------------------------------------
// Weight blob: 64-byte outer header, 64-byte chunk header
// (DEADBEEF magic, u32 wsize at chunk+8, u32 data offset 128 at chunk+16),
// then fp16 data laid out as [N, K, 1, 1] cout-major.
// MIL refers to it as BLOBFILE(path, offset = uint64(64)).
// ---------------------------------------------------------------------------

static NSData *build_weight_blob_conv(const float *B, int K, int N) {
    const NSUInteger n_weights = (NSUInteger)N * (NSUInteger)K;
    const NSUInteger wsize     = n_weights * 2;
    const NSUInteger total     = 128 + wsize;
    uint8_t *buf = (uint8_t *)std::calloc(total, 1);

    buf[0] = 0x01;
    buf[4] = 0x02;

    uint8_t *chunk = buf + 64;
    chunk[0] = 0xEF; chunk[1] = 0xBE; chunk[2] = 0xAD; chunk[3] = 0xDE;
    chunk[4] = 0x01;
    *(uint32_t *)(chunk + 8)  = (uint32_t)wsize;
    *(uint32_t *)(chunk + 16) = 128;

    fp16_t *w = (fp16_t *)(buf + 128);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            w[n * K + k] = (fp16_t)B[k * N + n];
        }
    }

    return [NSData dataWithBytesNoCopy:buf length:total freeWhenDone:YES];
}

// ---------------------------------------------------------------------------
// MIL: fp32 input -> cast fp16 -> 1x1 conv -> cast fp32 output
// ---------------------------------------------------------------------------

static NSData *build_mil_matmul_as_conv(int M, int K, int N) {
    NSMutableString *m = [NSMutableString string];
    [m appendString:@"program(1.3)\n"];
    [m appendString:@"[buildInfo = dict<string, string>({})]\n"];
    [m appendString:@"{\n"];
    [m appendFormat:@"  func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n", K, M];
    [m appendString:
        @"    string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"
        @"    tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"    tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"    tensor<int32, [2]> c_dil = const()[name = string(\"c_dil\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"    int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"
        @"    string to_fp16 = const()[name = string(\"to_fp16\"), val = string(\"fp16\")];\n"];
    [m appendFormat:@"    tensor<fp16, [1, %d, 1, %d]> x16 = cast(dtype = to_fp16, x = x)[name = string(\"cast_in\")];\n", K, M];
    [m appendFormat:@"    tensor<fp16, [%d, %d, 1, 1]> W = const()[name = string(\"W\"), "
                     "val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"%s\"), offset = uint64(64)))];\n",
                     N, K, N, K, k_weight_path];
    [m appendFormat:@"    tensor<fp16, [1, %d, 1, %d]> y16 = "
                     "conv(dilations = c_dil, groups = c_groups, pad = c_pad, "
                     "pad_type = c_pad_type, strides = c_strides, weight = W, x = x16)"
                     "[name = string(\"conv\")];\n", N, M];
    [m appendString:@"    string to_fp32 = const()[name = string(\"to_fp32\"), val = string(\"fp32\")];\n"];
    [m appendFormat:@"    tensor<fp32, [1, %d, 1, %d]> y = cast(dtype = to_fp32, x = y16)[name = string(\"cast_out\")];\n", N, M];
    [m appendString:@"  } -> (y);\n"];
    [m appendString:@"}\n"];
    return [m dataUsingEncoding:NSUTF8StringEncoding];
}

// ---------------------------------------------------------------------------
// IOSurface helper (flat 1-D byte buffer)
// ---------------------------------------------------------------------------

static IOSurfaceRef make_byte_surface(NSUInteger bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:           @(bytes),
        (id)kIOSurfaceHeight:          @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow:     @(bytes),
        (id)kIOSurfaceAllocSize:       @(bytes),
        (id)kIOSurfacePixelFormat:     @0,
    });
}

// ---------------------------------------------------------------------------
// AneKernel: compiled+loaded model with bound IOSurfaces, ready to evaluate
// ---------------------------------------------------------------------------

struct AneKernel {
    id model = nil;
    id request = nil;
    NSString *tmpDir = nil;
    IOSurfaceRef ioIn = nullptr;
    IOSurfaceRef ioOut = nullptr;
    int M = 0, K = 0, N = 0;
    NSUInteger inBytes = 0, outBytes = 0;
    std::vector<float> packBuf;
    std::vector<float> unpackBuf;
};

struct AneClasses {
    Class Desc;
    Class Model;
    Class Req;
    Class IO;
};

static bool resolve_classes(AneClasses *c) {
    c->Desc  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    c->Model = NSClassFromString(@"_ANEInMemoryModel");
    c->Req   = NSClassFromString(@"_ANERequest");
    c->IO    = NSClassFromString(@"_ANEIOSurfaceObject");
    return c->Desc && c->Model && c->Req && c->IO;
}

static AneKernel *compile_ane_kernel(int M, int K, int N, const float *B) {
    AneClasses cls;
    if (!resolve_classes(&cls)) {
        std::fprintf(stderr, "ane: failed to resolve private classes\n");
        return nullptr;
    }

    NSData *milData = build_mil_matmul_as_conv(M, K, N);
    NSData *wb      = build_weight_blob_conv(B, K, N);

    NSDictionary *wdict = @{
        @(k_weight_path): @{@"offset": @0, @"data": wb}
    };
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
        cls.Desc, @selector(modelWithMILText:weights:optionsPlist:),
        milData, wdict, nil);
    if (!desc) return nullptr;
    id model = ((id(*)(Class, SEL, id))objc_msgSend)(
        cls.Model, @selector(inMemoryModelWithDescriptor:), desc);
    if (!model) return nullptr;

    id hexId = ((id(*)(id, SEL))objc_msgSend)(model, @selector(hexStringIdentifier));
    NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[tmpDir stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"]
              atomically:YES];
    [wb writeToFile:[tmpDir stringByAppendingPathComponent:@"weights/weight.bin"]
        atomically:YES];

    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(compileWithQoS:options:error:), 21, @{}, &err);
    if (!ok) {
        std::fprintf(stderr, "ane: compile failed: %s\n",
                     err ? [[err description] UTF8String] : "unknown");
        [fm removeItemAtPath:tmpDir error:nil];
        return nullptr;
    }
    ok = ((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
        model, @selector(loadWithQoS:options:error:), 21, @{}, &err);
    if (!ok) {
        std::fprintf(stderr, "ane: load failed: %s\n",
                     err ? [[err description] UTF8String] : "unknown");
        [fm removeItemAtPath:tmpDir error:nil];
        return nullptr;
    }

    AneKernel *k = new AneKernel;
    k->M = M; k->K = K; k->N = N;
    k->inBytes  = (NSUInteger)K * (NSUInteger)M * 4;
    k->outBytes = (NSUInteger)N * (NSUInteger)M * 4;
    k->ioIn  = make_byte_surface(k->inBytes);
    k->ioOut = make_byte_surface(k->outBytes);
    k->model = model;
    k->tmpDir = tmpDir;
    k->packBuf.resize((size_t)K * (size_t)M);
    k->unpackBuf.resize((size_t)N * (size_t)M);

    id wIn  = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
        cls.IO, @selector(objectWithIOSurface:), k->ioIn);
    id wOut = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
        cls.IO, @selector(objectWithIOSurface:), k->ioOut);
    k->request = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        cls.Req,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

    return k;
}

static bool eval_ane_kernel(AneKernel *k, const float *A, float *C) {
    pack_input_nchw(A, k->packBuf.data(), k->M, k->K);
    IOSurfaceLock(k->ioIn, 0, NULL);
    std::memcpy(IOSurfaceGetBaseAddress(k->ioIn), k->packBuf.data(), k->inBytes);
    IOSurfaceUnlock(k->ioIn, 0, NULL);

    NSError *err = nil;
    BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:),
        21, @{}, k->request, &err);
    if (!ok) {
        std::fprintf(stderr, "ane: evaluate failed: %s\n",
                     err ? [[err description] UTF8String] : "unknown");
        return false;
    }

    IOSurfaceLock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
    std::memcpy(k->unpackBuf.data(), IOSurfaceGetBaseAddress(k->ioOut), k->outBytes);
    IOSurfaceUnlock(k->ioOut, kIOSurfaceLockReadOnly, NULL);
    unpack_output_nchw(k->unpackBuf.data(), C, k->M, k->N);
    return true;
}

// Eval with no host-side pack/unpack — for measuring raw ANE submit cost.
// Caller is responsible for already having written input in NCHW layout.
static bool eval_ane_kernel_raw(AneKernel *k) {
    NSError *err = nil;
    return ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
        k->model, @selector(evaluateWithQoS:options:request:error:),
        21, @{}, k->request, &err);
}

static void free_ane_kernel(AneKernel *k) {
    if (!k) return;
    NSError *err = nil;
    if (k->model) {
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            k->model, @selector(unloadWithQoS:error:), 21, &err);
    }
    if (k->ioIn)  CFRelease(k->ioIn);
    if (k->ioOut) CFRelease(k->ioOut);
    if (k->tmpDir) {
        [[NSFileManager defaultManager] removeItemAtPath:k->tmpDir error:nil];
    }
    k->model = nil;
    k->request = nil;
    k->tmpDir = nil;
    delete k;
}

// ---------------------------------------------------------------------------
// Bench
// ---------------------------------------------------------------------------

struct BenchResult {
    double compile_ms = 0;
    double ane_ms_avg = 0;
    double ane_ms_min = 0;
    double ane_raw_ms_avg = 0;
    double cpu_ms_avg = 0;
    double cpu_ms_min = 0;
    int    mismatches = -1;
    int    total = 0;
    bool   ok = false;
};

static double bench_loop(int iters, std::function<void()> fn) {
    uint64_t total = 0;
    uint64_t best  = UINT64_MAX;
    for (int i = 0; i < iters; ++i) {
        uint64_t t0 = mach_absolute_time();
        fn();
        uint64_t dt = mach_absolute_time() - t0;
        total += dt;
        if (dt < best) best = dt;
    }
    (void)best;  // currently only avg is reported
    return ticks_to_ms(total) / iters;
}

static BenchResult bench_shape(int M, int K, int N, int iters) {
    BenchResult r;
    r.total = M * N;

    std::vector<float> A((size_t)M * K), B((size_t)K * N);
    std::vector<float> C_cpu((size_t)M * N), C_ane((size_t)M * N, 0.f);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto &v : A) v = dist(rng);
    for (auto &v : B) v = dist(rng);

    uint64_t t0 = mach_absolute_time();
    AneKernel *k = compile_ane_kernel(M, K, N, B.data());
    r.compile_ms = ticks_to_ms(mach_absolute_time() - t0);
    if (!k) return r;

    if (!eval_ane_kernel(k, A.data(), C_ane.data())) {
        free_ane_kernel(k);
        return r;
    }
    cpu_matmul_ref(A.data(), B.data(), C_cpu.data(), M, K, N);
    r.mismatches = count_mismatches(C_cpu.data(), C_ane.data(), r.total,
                                    /*atol=*/0.02f, /*rtol=*/0.02f);

    // Warmup
    for (int i = 0; i < 3; ++i) eval_ane_kernel(k, A.data(), C_ane.data());

    r.ane_ms_avg = bench_loop(iters, [&]() {
        eval_ane_kernel(k, A.data(), C_ane.data());
    });
    r.ane_raw_ms_avg = bench_loop(iters, [&]() {
        eval_ane_kernel_raw(k);
    });
    r.cpu_ms_avg = bench_loop(iters, [&]() {
        cpu_matmul_ref(A.data(), B.data(), C_cpu.data(), M, K, N);
    });

    free_ane_kernel(k);
    r.ok = true;
    return r;
}

static double gflops(int M, int K, int N, double ms) {
    if (ms <= 0) return 0;
    return (2.0 * M * K * N) / (ms * 1e6);
}

static void print_header() {
    std::printf("%-22s %10s %10s %10s %10s %10s %12s\n",
                "shape (M K N)", "compile", "ane",
                "ane_raw", "cpu_blas", "speedup", "match");
    std::printf("%-22s %10s %10s %10s %10s %10s %12s\n",
                "", "ms", "ms", "ms", "ms", "ane/cpu", "");
    std::puts("-----------------------------------------------------------------------------------------------");
}

static void print_row(int M, int K, int N, const BenchResult &r) {
    char shape[32];
    std::snprintf(shape, sizeof(shape), "%5d %5d %5d", M, K, N);
    if (!r.ok) {
        std::printf("%-22s %10.1f  FAIL\n", shape, r.compile_ms);
        return;
    }
    const double ane_g = gflops(M, K, N, r.ane_ms_avg);
    const double raw_g = gflops(M, K, N, r.ane_raw_ms_avg);
    const double cpu_g = gflops(M, K, N, r.cpu_ms_avg);
    const double speedup = (r.ane_ms_avg > 0) ? r.cpu_ms_avg / r.ane_ms_avg : 0;
    char match[32];
    std::snprintf(match, sizeof(match), "%d/%d", r.mismatches, r.total);
    std::printf("%-22s %10.1f %10.3f %10.3f %10.3f %10.2fx %12s\n",
                shape, r.compile_ms, r.ane_ms_avg, r.ane_raw_ms_avg,
                r.cpu_ms_avg, speedup, match);
    std::printf("%-22s %10s %10.1f %10.1f %10.1f\n",
                "  GFLOPS", "", ane_g, raw_g, cpu_g);
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (!dlopen(k_ane_framework_path, RTLD_NOW)) {
            std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
            return 1;
        }
        mach_timebase_info(&g_tb);

        struct Shape { int M, K, N; };
        std::vector<Shape> shapes;

        if (argc >= 4) {
            shapes.push_back({std::atoi(argv[1]),
                              std::atoi(argv[2]),
                              std::atoi(argv[3])});
        } else {
            // Llama-shaped sweep. K/N picked to cover Stories-110M (768),
            // Llama-3.2-1B (2048 / 8192), Llama-7B (4096 / 11008).
            shapes = {
                { 64,  256,  256},   // sanity
                { 64,  768,  768},   // stories attn
                { 64, 2048, 2048},   // llama-1B attn
                { 64, 2048, 8192},   // llama-1B ffn up
                { 64, 8192, 2048},   // llama-1B ffn down
                {128, 2048, 2048},   // larger M
            };
        }

        const int iters = 50;
        print_header();
        for (auto s : shapes) {
            BenchResult r = bench_shape(s.M, s.K, s.N, iters);
            print_row(s.M, s.K, s.N, r);
        }
        return 0;
    }
}
