# GGML ANE backend POC

Custom ggml backend for running matrix multiplication on the 
Apple Neural Engine through macOS private `_ANEClient` APIs. NOT a production backend.

The backend intercepts a subset of `GGML_OP_MUL_MAT` nodes (dense 2D, constant-weight) that fit the ANE 1x1-conv path.

## Status

- macOS only, Apple Silicon only.
- Tested on M4 / macOS 26.
- Uses private Apple framework APIs, so it can break across macOS releases.
- Backend support is intentionally narrow: `MUL_MAT` plus metadata ops.

## Quick Start With Nix (the blessed path)

```sh
# `ane-gemm` verifies ANE output against a CPU reference using fp16-rounded
# weights, then reports some benchmarks
nix run .#ane-gemm
nix run .#ane-gemm -- 64 2048 2048

# Llama.cpp inference with built-in ANE backend
nix run .#ane-llama-cli -- --list-devices
nix run .#ane-llama-cli -- \
  -m models/model.gguf \
  -p "Once upon a time" \
  -n 16 -b 64 -ub 64 --device ANE
```

## Shape Contract

The backend accepts a `MUL_MAT` when:

- weight is a constant ggml leaf tensor shaped `[K, N, 1, 1]`
- input is dense fp32 shaped `[K, M, 1, 1]`
- output is dense fp32 shaped `[N, M, 1, 1]`
- `M` is a multiple of 16
- `K >= 256`

Everything else falls back to the other ggml backends selected by llama.cpp (eg. CPU, Metal, etc)

## Debugging

```sh
ANE_TRACE_MATMUL=1 ANE_TRACE_LIMIT=8 nix run .#ane-llama-cli -- ...
ANE_DUMP_MIL=1 nix run .#ane-llama-cli -- ...
ANE_CACHE_CAP=32 nix run .#ane-llama-cli -- ...
```

`ANE_TRACE_MATMUL` prints the first accepted subgraphs. `ANE_DUMP_MIL` prints
the generated MIL text before compile. `ANE_CACHE_CAP` controls the in-process
LRU cache of loaded ANE programs.

## References

- https://maderix.substack.com/p/inside-the-m4-apple-neural-engine
- https://github.com/maderix/ANE
- https://github.com/hollance/neural-engine
- https://github.com/allbilly/ane
- https://github.com/eiln/ane
