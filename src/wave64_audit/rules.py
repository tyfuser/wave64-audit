"""Rule definitions for wave64-audit (W64-001 through W64-011)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Tuple


class Severity(str, Enum):
    ERROR = "ERROR"
    WARNING = "WARNING"


@dataclass(frozen=True)
class Rule:
    rule_id: str
    name: str
    severity: Severity
    title: str
    explanation: str
    suggestion: str
    respects_cuda_guard: bool = True


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: Severity
    file: str
    line: int
    col: int
    snippet: str
    title: str
    explanation: str
    suggestion: str


RULES: dict[str, Rule] = {
    "W64-001": Rule(
        rule_id="W64-001",
        name="hardcoded-32bit-lane-mask",
        severity=Severity.ERROR,
        title="Hardcoded 32-bit active lane mask in warp collective",
        explanation=(
            "Using a 32-bit mask (0xffffffff / 0xffffffffu) in __shfl_*_sync, "
            "__ballot_sync, __any_sync, or __all_sync silently drops lanes 32..63 "
            "on Wavefront-64 hardware (AMD ROCm / Hygon DCU), corrupting reductions "
            "and predicates."
        ),
        suggestion=(
            "Guard with #ifdef __HIP_PLATFORM_AMD__ and use 64-bit mask "
            "0xffffffffffffffffULL (or maskless HIP __shfl_xor / __ballot) on ROCm/DCU."
        ),
        respects_cuda_guard=True,
    ),
    "W64-002": Rule(
        rule_id="W64-002",
        name="warp32-butterfly-reduction",
        severity=Severity.ERROR,
        title="Warp-32 butterfly reduction missing offset=32 step",
        explanation=(
            "Starting a shuffle/butterfly reduction loop at offset=16 (or stride=16) "
            "only reduces within 32 lanes. On Wavefront-64, lanes 0..31 and 32..63 "
            "never exchange values, silently producing wrong sums/maxima."
        ),
        suggestion=(
            "Start the butterfly loop at warpSize / 2 (e.g. `for (int offset = warpSize >> 1; "
            "offset > 0; offset >>= 1)`) or use a platform-guarded WARP_SIZE / 2."
        ),
        respects_cuda_guard=True,
    ),
    "W64-003": Rule(
        rule_id="W64-003",
        name="narrow-ballot-mask-type",
        severity=Severity.ERROR,
        title="32-bit integer truncates 64-bit Wavefront-64 ballot/activemask",
        explanation=(
            "Storing the result of __ballot, __ballot_sync, or __activemask in a "
            "32-bit type (unsigned int / uint32_t) truncates the upper 32 lane bits "
            "on Wavefront-64 architectures."
        ),
        suggestion=(
            "Use `uint64_t` or `unsigned long long` (and `__popcll` / `__ffsll` instead "
            "of `__popc` / `__ffs`) for ballot and active lane bitmasks."
        ),
        respects_cuda_guard=True,
    ),
    "W64-004": Rule(
        rule_id="W64-004",
        name="hardcoded-warp32-bitshift",
        severity=Severity.ERROR,
        title="Hardcoded Warp-32 bitshift or modulo on thread/lane index",
        explanation=(
            "Computing warp_id or lane_id with `>> 5`, `& 31`, `/ 32`, or `% 32` "
            "assumes 32 threads per warp. On Wavefront-64, this miscomputes warp IDs "
            "by 2x and wraps lane IDs at 31 instead of 63."
        ),
        suggestion=(
            "Parameterize with `warpSize` (or a guarded WARP_SIZE macro): "
            "`lane_id = threadIdx.x & (warpSize - 1)` and `warp_id = threadIdx.x / warpSize`."
        ),
        respects_cuda_guard=True,
    ),
    "W64-005": Rule(
        rule_id="W64-005",
        name="unguarded-warp-size-32",
        severity=Severity.ERROR,
        title="Hardcoded WARP_SIZE = 32 without __HIP_PLATFORM_AMD__ guard",
        explanation=(
            "Defining WARP_SIZE / kWarpSize / WARP_THREADS as 32 without an "
            "`#ifdef __HIP_PLATFORM_AMD__` branch breaks wavefront sizing across "
            "ROCm and Hygon DCU kernels."
        ),
        suggestion=(
            "Guard the definition:\n"
            "  #if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_HCC__)\n"
            "  constexpr int WARP_SIZE = 64;\n"
            "  #else\n"
            "  constexpr int WARP_SIZE = 32;\n"
            "  #endif"
        ),
        respects_cuda_guard=True,
    ),
    "W64-006": Rule(
        rule_id="W64-006",
        name="unpadded-pow2-shared-mem",
        severity=Severity.WARNING,
        title="Unpadded power-of-two 2D shared memory risks LDS bank conflicts",
        explanation=(
            "Declaring 2D __shared__ arrays with an inner dimension of 32 or 64 "
            "(e.g. `smem[N][32]` or `smem[N][64]`) causes severe 32-bank shared memory "
            "/ LDS bank conflicts under strided column accesses."
        ),
        suggestion=(
            "Add +1 padding to the inner dimension (e.g. `smem[N][32 + 1]` or "
            "`smem[N][64 + 1]`) or use XOR swizzling to eliminate bank conflicts."
        ),
        respects_cuda_guard=False,
    ),
    "W64-007": Rule(
        rule_id="W64-007",
        name="warp32-head-dim-stride",
        severity=Severity.WARNING,
        title="Hardcoded lane * 4 stride assumes 32 lanes for HEAD_DIM=128",
        explanation=(
            "Indexing attention head dimensions with `lane * 4` (or `lane_id * 4`) "
            "maps 32 lanes * 4 elements = 128. On Wavefront-64, lanes 32..63 either "
            "go out-of-bounds or sit idle, wasting 50% of SIMD lane throughput."
        ),
        suggestion=(
            "Compute elements per lane from WARP_SIZE (e.g. `constexpr int ELEMS_PER_LANE = "
            "HEAD_DIM / WARP_SIZE;` -> 2 on Wavefront-64, 4 on Warp-32) or use strided "
            "`for (int d = lane; d < HEAD_DIM; d += WARP_SIZE)`."
        ),
        respects_cuda_guard=True,
    ),
    "W64-008": Rule(
        rule_id="W64-008",
        name="unsynchronized-collective",
        severity=Severity.WARNING,
        title="Multi-GPU collective without nearby stream synchronization or guard",
        explanation=(
            "Invoking ncclAllReduce / rcclAllReduce / ncclAllToAll without a visible "
            "stream synchronization (hipStreamSynchronize / cudaStreamSynchronize / "
            "event record / ncclGroupEnd) or explicit stream-guard annotation risks "
            "reading partially reduced buffers across heterogeneous streams."
        ),
        suggestion=(
            "Synchronize the collective stream (`hipStreamSynchronize(stream)` / "
            "`cudaStreamSynchronize(stream)` or `cudaStreamWaitEvent`), or document "
            "intentional async ordering with a `// stream-guarded` comment."
        ),
        respects_cuda_guard=False,
    ),
    "W64-009": Rule(
        rule_id="W64-009",
        name="unguarded-cuda-ptx-warp32-primitive",
        severity=Severity.ERROR,
        title="Unguarded CUDA-only PTX or Warp-32 cooperative_groups primitive",
        explanation=(
            "Using NVIDIA PTX instructions (`cp.async`, `ldmatrix`, `mma.sync`) or "
            "`cooperative_groups::tiled_partition<32>` without a `#ifdef __HIP_PLATFORM_AMD__` "
            "/ `USE_ROCM` / `__CUDA_ARCH__` guard fails to compile on ROCm/DCU or "
            "hardcodes a 32-lane partition on Wavefront-64 hardware."
        ),
        suggestion=(
            "Guard CUDA-only PTX and 32-lane partitions with `#if defined(__CUDA_ARCH__)` "
            "or `#ifndef __HIP_PLATFORM_AMD__` and provide a Wavefront-64 / MFMA / "
            "`tiled_partition<64>` fallback for ROCm/DCU."
        ),
        respects_cuda_guard=True,
    ),
    "W64-010": Rule(
        rule_id="W64-010",
        name="warp32-head-dim-or-launch-mismatch",
        severity=Severity.ERROR,
        title="Hardcoded Warp-32 head-dim divisor, 32-thread launch, or vector-width mismatch",
        explanation=(
            "Dividing `HEAD_DIM` by 32, launching a single-warp kernel with 32 threads "
            "(`<<<..., 32>>>` / `dim3(32)`), or issuing unguarded `float4`/`uint2` vector "
            "loads when `ELEMS_PER_LANE` scales with `WARP_SIZE`/`warpSize` breaks memory "
            "alignment or leaves half of a Wavefront-64 wavefront inactive/out-of-bounds."
        ),
        suggestion=(
            "Compute `HEAD_DIM / WARP_SIZE`, launch with `WARP_SIZE` threads, and guard "
            "vector load widths (`float4` on Warp-32 vs `float2` on Wavefront-64) with "
            "`#ifdef __HIP_PLATFORM_AMD__` or `if constexpr (ELEMS_PER_LANE == 4)`."
        ),
        respects_cuda_guard=True,
    ),
    "W64-011": Rule(
        rule_id="W64-011",
        name="narrow-32bit-bitop-on-ballot-mask",
        severity=Severity.WARNING,
        title="32-bit bit intrinsic (__popc/__ffs/__clz) applied to Wavefront-64 ballot mask",
        explanation=(
            "Applying 32-bit `__popc`, `__ffs`, or `__clz` to a `__ballot` / lane mask "
            "variable silently truncates the upper 32 lanes (lanes 32..63) on Wavefront-64 "
            "hardware."
        ),
        suggestion=(
            "Use the 64-bit intrinsics `__popcll`, `__ffsll`, or `__clzll` on 64-bit "
            "Wavefront-64 ballot masks (or guard with `#ifdef __HIP_PLATFORM_AMD__`)."
        ),
        respects_cuda_guard=True,
    ),
}

# Compiled regex matchers per rule.
# Each pattern is applied to comment-stripped code (preserving column indices).

_RE_W64_001 = re.compile(
    r"\b__(?:shfl(?:_up|_down|_xor)?_sync|ballot_sync|any_sync|all_sync|match_(?:any|all)_sync)\s*\(\s*"
    r"(?:0x[fF]{8}[uU]?|4294967295[uU]?|~0[uU])\b"
)

_RE_W64_002_LOOP = re.compile(
    r"\bfor\s*\([^;]*\b(?:offset|off|stride|delta|mask|step|i|s|k)\s*=\s*16\b"
    r"[^;]*;[^;]*(?:>\s*0|>=\s*1)[^;]*;[^)]*(?:>>=\s*1|/=\s*2)"
)
_RE_W64_002_DIRECT = re.compile(
    r"\b__(?:shfl_xor|shfl_down)(?:_sync)?\s*\([^;]*,\s*16\s*(?:,|\))"
)

_RE_W64_003_DECL = re.compile(
    r"\b(?:unsigned\s+int|uint32_t|unsigned(?!\s+long))\b[^;=\n]*=\s*"
    r"(?:static_cast\s*<\s*(?:unsigned\s+int|uint32_t)\s*>\s*\(\s*)?"
    r"\b__(?:ballot(?:_sync)?|activemask)\s*\("
)
_RE_W64_003_CAST = re.compile(
    r"\(\s*(?:unsigned\s+int|uint32_t)\s*\)\s*__(?:ballot(?:_sync)?|activemask)\s*\("
)

_RE_W64_004 = re.compile(
    r"\b(?:threadIdx\.x|tid|lane_id|laneId|lane|local_tid|flat_tid)\b"
    r"\s*(?:>>\s*5\b|&\s*(?:31|0x1[fF])\b|/\s*32\b|%\s*32\b)"
)

_RE_W64_005_DEFINE = re.compile(
    r"^\s*#\s*define\s+[A-Z0-9_]*WARP(?:_?SIZE|_?THREADS|_?WIDTH)\b\s+\(?\s*32[uU]?\s*\)?"
)
_RE_W64_005_CONST = re.compile(
    r"\b(?:constexpr|static\s+constexpr|const|static\s+const)\s+"
    r"(?:int|unsigned(?:\s+int)?|uint32_t|size_t)\s+"
    r"(?:[A-Za-z0-9_]*[Ww]arp[Ss]ize|[A-Z0-9_]*WARP_?SIZE|kWarpSize|WARP_THREADS)\s*=\s*32[uU]?\b"
)

_RE_W64_006 = re.compile(
    r"\b__shared__\s+[A-Za-z_][A-Za-z0-9_:<>\s\*]*\b[A-Za-z_][A-Za-z0-9_]*\s*"
    r"\[[^\]]+\]\s*\[\s*(?:32|64)\s*\]"
)

_RE_W64_007 = re.compile(
    r"\b(?:lane_id|laneId|lane)\s*\*\s*4\b"
    r"|\(\s*threadIdx\.x\s*(?:%\s*32|&\s*31)\s*\)\s*\*\s*4\b"
)

_RE_W64_008_CALL = re.compile(
    r"\b(?:nccl|rccl)(?:AllReduce|AllToAll|AllGather|ReduceScatter|Broadcast|Reduce)\s*\("
)
_RE_W64_008_SYNC = re.compile(
    r"\b(?:cudaStreamSynchronize|hipStreamSynchronize|cudaDeviceSynchronize|"
    r"hipDeviceSynchronize|cudaEventRecord|hipEventRecord|cudaStreamWaitEvent|"
    r"hipStreamWaitEvent|ncclGroupEnd|rcclGroupEnd)\s*\("
)
_RE_W64_008_GUARD_COMMENT = re.compile(
    r"(?:stream[-_\s]?guard|stream[-_\s]?sync|async[-_\s]?collective|nccl[-_\s]?sync)",
    re.IGNORECASE,
)

_RE_W64_009 = re.compile(
    r"\b(?:cp\.async|ldmatrix|mma\.sync)\b"
    r"|\btiled_partition\s*<\s*32\s*>"
)

_RE_W64_010_HEAD_DIV = re.compile(
    r"\b(?:HEAD_DIM|head_dim|kHeadDim|HEAD_SIZE|head_size)\s*/\s*32\b"
)
_RE_W64_010_LAUNCH = re.compile(
    r"<<<[^>\n]*,\s*32\s*(?:,[^>\n]*)?>>>"
    r"|\bdim3\s*(?:[A-Za-z_][A-Za-z0-9_]*\s*)?\(\s*32\s*(?:,\s*1\s*(?:,\s*1\s*)?)?\)"
)
_RE_W64_010_ELEMS_DERIVED = re.compile(
    r"\b(?:ELEMS_PER_LANE|elems_per_lane)\b[^;\n]*=[^;\n]*"
    r"\b(?:WARP_SIZE|warpSize|VLLM_WARP_SIZE|GGML_CUDA_WARP_SIZE|kWarpSize)\b"
)
_RE_W64_010_VEC_LOAD = re.compile(
    r"\b(?:float4|uint2)\b"
)
_RE_W64_010_ELEMS_GUARD = re.compile(
    r"\bif\s*(?:constexpr\s*)?\(\s*[^)]*\b(?:ELEMS_PER_LANE|elems_per_lane)\s*==\s*4\b"
)
_RE_FUNC_BOUNDARY = re.compile(
    r"^(?:\}|\s*(?:__global__|__device__|template\s*<))"
)

_RE_W64_011 = re.compile(
    r"\b__(?:popc|ffs|clz)\s*\(\s*[^)\n]*(?:__ballot|__activemask|\b[A-Za-z0-9_]*(?:mask|ballot)[A-Za-z0-9_]*\b)",
    re.IGNORECASE,
)


def match_line_rules(
    code_line: str,
    raw_lines: List[str],
    code_lines: List[str],
    line_idx: int,
) -> List[Tuple[str, int]]:
    """Return list of (rule_id, 1-based col) matches for a single line."""
    matches: List[Tuple[str, int]] = []

    # W64-001
    m = _RE_W64_001.search(code_line)
    if m:
        matches.append(("W64-001", m.start() + 1))

    # W64-002
    m = _RE_W64_002_LOOP.search(code_line)
    if m:
        matches.append(("W64-002", m.start() + 1))
    else:
        m_dir = _RE_W64_002_DIRECT.search(code_line)
        if m_dir:
            # Check if a 32-offset shuffle appears within the preceding 3 lines
            window_start = max(0, line_idx - 3)
            preceding = "\n".join(code_lines[window_start:line_idx])
            if not re.search(r"\b__(?:shfl_xor|shfl_down)(?:_sync)?\s*\([^;]*,\s*32\s*(?:,|\))", preceding):
                matches.append(("W64-002", m_dir.start() + 1))

    # W64-003
    m = _RE_W64_003_DECL.search(code_line) or _RE_W64_003_CAST.search(code_line)
    if m:
        matches.append(("W64-003", m.start() + 1))

    # W64-004
    m = _RE_W64_004.search(code_line)
    if m:
        matches.append(("W64-004", m.start() + 1))

    # W64-005
    m = _RE_W64_005_DEFINE.search(code_line) or _RE_W64_005_CONST.search(code_line)
    if m:
        matches.append(("W64-005", m.start() + 1))

    # W64-006
    m = _RE_W64_006.search(code_line)
    if m:
        matches.append(("W64-006", m.start() + 1))

    # W64-007
    m = _RE_W64_007.search(code_line)
    if m:
        matches.append(("W64-007", m.start() + 1))

    # W64-008
    m = _RE_W64_008_CALL.search(code_line)
    if m:
        # Look for a nearby sync call (next 6 lines) or stream-guard comment (prev 2 .. next 2 lines)
        sync_window = "\n".join(code_lines[line_idx : min(len(code_lines), line_idx + 7)])
        comment_window = "\n".join(
            raw_lines[max(0, line_idx - 2) : min(len(raw_lines), line_idx + 3)]
        )
        if not _RE_W64_008_SYNC.search(sync_window) and not _RE_W64_008_GUARD_COMMENT.search(
            comment_window
        ):
            matches.append(("W64-008", m.start() + 1))

    # W64-009
    m = _RE_W64_009.search(code_line)
    if m:
        matches.append(("W64-009", m.start() + 1))

    # W64-010
    m = _RE_W64_010_HEAD_DIV.search(code_line) or _RE_W64_010_LAUNCH.search(code_line)
    if m:
        matches.append(("W64-010", m.start() + 1))
    else:
        m_vec = _RE_W64_010_VEC_LOAD.search(code_line)
        if m_vec:
            # Scope check locally (up to 25 preceding lines within the same function body)
            # instead of file-wide, avoiding false positives in unrelated kernels.
            local_derived = False
            local_guarded = False
            window_start = max(0, line_idx - 25)
            for j in range(line_idx - 1, window_start - 1, -1):
                prev_ln = code_lines[j]
                if _RE_W64_010_ELEMS_GUARD.search(prev_ln):
                    local_guarded = True
                if _RE_W64_010_ELEMS_DERIVED.search(prev_ln):
                    local_derived = True
                    break
                if _RE_FUNC_BOUNDARY.match(prev_ln):
                    break
            if local_derived and not local_guarded:
                matches.append(("W64-010", m_vec.start() + 1))

    # W64-011
    m = _RE_W64_011.search(code_line)
    if m:
        matches.append(("W64-011", m.start() + 1))

    return matches
