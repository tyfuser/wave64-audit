# wave64-audit

[![CI](https://github.com/tyfuser/wave64-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/wave64-audit/actions/workflows/ci.yml)
[![Interactive Playground](https://img.shields.io/badge/wave64--sim-Interactive%20Playground-orange)](https://tyfuser.github.io/wave64-audit/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Try [`wave64-sim` Interactive Debugger →](https://tyfuser.github.io/wave64-audit/)** — Toggle **NVIDIA Warp-32** vs **AMD ROCm / Hygon DCU Wavefront-64** live in your browser to visualize dropped lanes, 64-bit ballot truncation, LDS 32-bank conflicts, and 50% SIMD lane waste.

Zero-dependency static linter for **NVIDIA CUDA (Warp-32) → AMD ROCm / Hygon DCU (Wavefront-64)** GPU kernel porting bugs.

When CUDA kernels are hipified or ported to Wavefront-64 hardware (AMD MI250X/MI300X, Hygon DCU), the code often compiles and runs without errors while silently corrupting reductions, truncating lane bitmasks, or leaving 50% of SIMD lanes idle. `wave64-audit` scans `.cu`, `.cuh`, `.hip`, `.h`, and `.hpp` kernel files (plus `.cpp`/`.cc` host files for `W64-008` collective sync issues) in milliseconds, respects upstream HIP/ROCm preprocessor guards (`__HIP_PLATFORM_AMD__`, `__HIP__`, `USE_ROCM`, `ROCM_VERSION`, `GGML_USE_HIP`), and reports exact `file:line:col` locations with concrete Wavefront-64 fixes.

## Install & Quick Start

Requires Python 3.9+ with **zero runtime dependencies**.

```bash
pip install git+https://github.com/tyfuser/wave64-audit.git
# or run directly from a checkout:
PYTHONPATH=src python3 -m wave64_audit examples/
```

Run against the bundled examples (`buggy_warp32_attn.cu` vs `portable_wave64_attn.cu`):

```text
$ wave64-audit examples/ --no-color
wave64-audit — CUDA (Warp-32) -> ROCm/DCU (Wavefront-64) Static Linter
--------------------------------------------------------------------------
examples/buggy_warp32_attn.cu:17:1  [ERROR] W64-005: Hardcoded WARP_SIZE = 32 without __HIP_PLATFORM_AMD__ guard
  | constexpr int WARP_SIZE = 32;
  Why: Defining WARP_SIZE / kWarpSize / WARP_THREADS as 32 without an `#ifdef __HIP_PLATFORM_AMD__` branch breaks wavefront sizing across ROCm and Hygon DCU kernels.
  Fix: Guard the definition:
         #if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)
         constexpr int WARP_SIZE = 64;
         #else
         constexpr int WARP_SIZE = 32;
         #endif

examples/buggy_warp32_attn.cu:22:5  [ERROR] W64-002: Warp-32 butterfly reduction missing offset=32 step
  | for (int offset = 16; offset > 0; offset >>= 1) {
  Why: Starting a shuffle/butterfly reduction loop at offset=16 (or stride=16) only reduces within 32 lanes. On Wavefront-64, lanes 0..31 and 32..63 never exchange values, silently producing wrong sums/maxima.
  Fix: Start the butterfly loop at warpSize / 2 (e.g. `for (int offset = warpSize >> 1; offset > 0; offset >>= 1)`) or use a platform-guarded WARP_SIZE / 2.

examples/buggy_warp32_attn.cu:24:16  [ERROR] W64-001: Hardcoded 32-bit active lane mask in warp collective
  | val += __shfl_xor_sync(0xffffffffu, val, offset);
  ...
--------------------------------------------------------------------------
Summary:
  Files scanned : 2
  Errors        : 7
  Warnings      : 3
  Total findings: 10

  Rule       Severity   Count  Title
  ---------- ---------- ------ ------------------------------------------
  W64-001    ERROR      2      Hardcoded 32-bit active lane mask in warp collective
  W64-002    ERROR      1      Warp-32 butterfly reduction missing offset=32 step
  W64-003    ERROR      1      32-bit integer truncates 64-bit Wavefront-64 ballot/activemask
  W64-004    ERROR      2      Hardcoded Warp-32 bitshift or modulo on thread/lane index
  W64-005    ERROR      1      Hardcoded WARP_SIZE = 32 without __HIP_PLATFORM_AMD__ guard
  W64-006    WARNING    1      Unpadded power-of-two 2D shared memory risks LDS bank conflicts
  W64-007    WARNING    1      Hardcoded lane * 4 stride assumes 32 lanes for HEAD_DIM=128
  W64-008    WARNING    1      Multi-GPU collective without nearby stream synchronization or guard
```

`examples/portable_wave64_attn.cu` reports **0 findings** because the scanner tracks `#if defined(__HIP_PLATFORM_AMD__) ... #else ... #endif` preprocessor branches and ignores properly guarded CUDA-only fallbacks.

## Detection Rules

| Rule | Severity | Pattern Detected | Wavefront-64 Failure Mode |
| --- | --- | --- | --- |
| `W64-001` | `ERROR` | `0xffffffff` / `0xffffffffu` in `__shfl_*_sync`, `__ballot_sync`, `__any_sync`, `__all_sync` | Silently drops lanes 32..63 |
| `W64-002` | `ERROR` | Butterfly reduction starting at `offset = 16` / `stride = 16` | Upper and lower 32-lane halves never reduce together |
| `W64-003` | `ERROR` | `unsigned int` / `uint32_t` capturing `__ballot`, `__ballot_sync`, `__activemask` | Truncates upper 32 lane bits (requires `uint64_t`) |
| `W64-004` | `ERROR` | `>> 5`, `& 31`, `/ 32`, `% 32` on `threadIdx.x` / `tid` / `lane_id` | Miscomputes warp IDs by 2x and wraps lane IDs at 31 |
| `W64-005` | `ERROR` | `WARP_SIZE = 32` / `#define WARP_SIZE 32` without `__HIP_PLATFORM_AMD__` guard | Wrong compile-time wavefront geometry |
| `W64-006` | `WARNING` | Unpadded 2D `__shared__ T buf[...][32]` or `[...][64]` | 32-bank / LDS bank conflicts under column accesses |
| `W64-007` | `WARNING` | Hardcoded `lane * 4` stride assuming 32 lanes for `HEAD_DIM = 128` | Leaves 50% of Wavefront-64 SIMD lanes idle or OOB |
| `W64-008` | `WARNING` | `ncclAllReduce` / `rcclAllReduce` / `ncclAllToAll` without nearby stream sync or guard | Races against downstream reads on heterogeneous streams |
| `W64-009` | `ERROR` | Unguarded CUDA-only PTX (`cp.async`, `ldmatrix`, `mma.sync`) or `tiled_partition<32>` | Fails to compile on ROCm/DCU or hardcodes 32-lane partition |
| `W64-010` | `ERROR` | Hardcoded `HEAD_DIM / 32`, `<<<..., 32>>>` / `dim3(32)` launch, or unguarded `float4`/`uint2` with `WARP_SIZE`-derived `ELEMS_PER_LANE` | Leaves half of Wavefront-64 idle or misaligns vector loads |
| `W64-011` | `WARNING` | 32-bit `__popc` / `__ffs` / `__clz` on a `__ballot` / lane mask variable | Truncates upper 32 lanes (requires `__popcll` / `__ffsll` / `__clzll`) |

## MCP Server (Cursor / Claude Code / Antigravity)

Run `wave64-audit` as a zero-dependency JSON-RPC 2.0 stdio MCP server (`audit_wave64` tool) to lint CUDA/HIP kernels live inside your AI coding assistant:

```json
{
  "mcpServers": {
    "wave64-audit": {
      "command": "wave64-audit",
      "args": ["--mcp"]
    }
  }
}
```

Or invoke directly via `python3 -m wave64_audit.mcp_server`.

## CLI Reference

```bash
wave64-audit <paths...> \
  [--format text|json|sarif|markdown] \
  [--fail-on error|warning|none] \
  [--select W64-001,W64-002] \
  [--ignore W64-008] \
  [--output report.sarif] \
  [--no-color]
```

Inline suppressions are supported for intentional exceptions:

```cpp
constexpr int WARP_SIZE = 32; // wave64-audit: ignore[W64-005]
// wave64-audit: ignore
int lane = threadIdx.x & 31;
```

## GitHub Action & Code Scanning (SARIF v2.1.0)

```yaml
name: Wavefront-64 Audit
on: [push, pull_request]

jobs:
  wave64-audit:
    runs-on: ubuntu-latest
    permissions:
      security-events: write
    steps:
      - uses: actions/checkout@v4
      - uses: tyfuser/wave64-audit@main
        with:
          paths: "csrc/ cuda/"
          format: "sarif"
          output: "wave64-audit.sarif"
          fail-on: "error"
      - uses: github/codeql-action/upload-sarif@v3
        if: always()
        with:
          sarif_file: wave64-audit.sarif
```

## Development

```bash
pip install --no-deps -e .
pytest -v
```

## License

MIT — Copyright (c) 2026 Yifan Tang.
