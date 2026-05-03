# Research Notes

## Matmul As Conv

The fast path found so far is to express GEMM as a 1x1 convolution:

```text
A: [M, K] -> MIL input  [1, K, 1, M]
B: [K, N] -> MIL weight [N, K, 1, 1]
C: [M, N] -> MIL output [1, N, 1, M]
```

The MIL `matmul` op was slower in early tests. The 1x1 `conv` op maps better to
the ANE compiler path used here.

The in-memory compile path still needs a temporary model directory containing
`model.mil` and `weights/*.bin`. The `_ANEInMemoryModel` descriptor accepts MIL
text and weights, but the compiler reads the files from the model path while
compiling.

IOSurfaces are allocated as flat byte buffers: `width = byte_count`,
`height = 1`, and `bytesPerElement = 1`. They are not created with tensor
geometry.

## Weight Blob

Weights are passed as ANE BLOBFILE data:

```text
64-byte outer header
64-byte chunk header
fp16 payload
```

The chunk header uses the observed `DEADBEEF` magic. MIL refers to the payload
with `BLOBFILE(path=..., offset=uint64(64))`; the chunk header then points to
the fp16 data at byte offset 128.

## M4 Max Measurements

Default GEMM sweep from the standalone example:

| shape (M K N) | compile | ane | ane_raw | cpu_blas | speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 256 256 | 43 ms | 0.10 ms | 0.09 ms | 0.01 ms | 0.11x |
| 64 768 768 | 16 ms | 0.11 ms | 0.08 ms | 0.09 ms | 0.84x |
| 64 2048 2048 | 28 ms | 0.72 ms | 0.16 ms | 0.82 ms | 1.13x |
| 64 2048 8192 | 93 ms | 3.58 ms | 1.01 ms | 3.00 ms | 0.84x |
| 64 8192 2048 | 92 ms | 2.05 ms | 1.07 ms | 3.08 ms | 1.50x |
| 128 2048 2048 | 28 ms | 1.41 ms | 0.18 ms | 0.92 ms | 0.65x |

`ane` includes host pack/unpack and ANE submit. `ane_raw` measures ANE submit
with buffers already in the expected NCHW layout. CPU is Accelerate `sgemm`
with fp16-rounded weights for a fairer comparison.

## Findings

Pack/unpack dominates many shapes. The ANE submit itself is fast, but the host
layout conversion can take several times longer than evaluation. Keeping
activations in `[1, K, 1, M]` form across multiple ops is the largest obvious
lever.

Compile is expensive. Observed compile time was roughly 15 to 100 ms per shape.
The current backend caches loaded programs in process, but it does not preserve
compiled E5 bundles across runs.

`M` has a practical hardware floor. Values below 16 fail in this path with
`Program Inference error 0x1d`; values such as 16, 32, 48, and 64 work. This is
why decode (`M = 1`) is not a good target for this backend.

CPU BLAS is strong. Accelerate is very fast for common llama shapes, so the ANE
only wins when the ANE work is large enough and layout conversion is amortized.

## Fused Subgraph Experiment

An earlier version fused `MUL_MAT`, `RMS_NORM`, `MUL`, `ADD`, and `SILU` into
one MIL program per ggml scheduler subgraph. It worked end to end on a Qwen3
style Bonsai-1.7B model, but the implementation obscured the core principle and
still lost to CPU prefill in practice.

Useful lessons from that branch:

- `pow(x, -0.5)` compiled but produced bad values. `sqrt(x)` followed by
  `real_div(1, x)` worked for RMSNorm.
- `ne[1]` is not always sequence length. Post-reshape attention tensors can
  look 2D enough to pass naive checks, so the backend also requires `K >= 256`.
- An intermediate consumed inside a subgraph may still be read outside that
  subgraph later. Emitting only apparent graph leaves broke residual streams.
- `offload_op` should stay narrow. Returning true for `MUL_MAT` is enough to
  get the scheduler to place the important work without eagerly routing cheap
  standalone ops to ANE.

The current code intentionally leaves this out. Reintroduce fusion only after
the matmul path has a persistent compile cache and a cleaner way to detect real
subgraph outputs.
