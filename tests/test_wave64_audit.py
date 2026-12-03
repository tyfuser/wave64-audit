"""Comprehensive pytest suite for wave64-audit."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from wave64_audit.cli import main
from wave64_audit.mcp_server import audit_wave64, handle_request, run_mcp_server
from wave64_audit.report import format_json, format_markdown, format_sarif, format_text
from wave64_audit.rules import RULES, Severity
from wave64_audit.scanner import scan_file, scan_paths, scan_source

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def _rule_ids(source: str) -> list[str]:
    return [f.rule_id for f in scan_source(source, "test.cu")]


# --- Individual Rule Tests (W64-001 through W64-008) ---


def test_w64_001_hardcoded_32bit_lane_mask() -> None:
    bad = "val += __shfl_xor_sync(0xffffffffu, val, offset);\n"
    assert _rule_ids(bad) == ["W64-001"]

    bad_ballot = "uint64_t m = __ballot_sync(0xFFFFFFFF, pred);\n"
    assert _rule_ids(bad_ballot) == ["W64-001"]

    good = "val += __shfl_xor(val, offset, warpSize);\n"
    assert _rule_ids(good) == []


def test_w64_002_warp32_butterfly_reduction() -> None:
    bad = "for (int offset = 16; offset > 0; offset >>= 1) { v += __shfl_xor(v, offset); }\n"
    assert _rule_ids(bad) == ["W64-002"]

    bad_short = "for (int off = 16; off > 0; off /= 2) { v += __shfl_down(v, off); }\n"
    assert _rule_ids(bad_short) == ["W64-002"]

    bad_unrolled = "v += __shfl_xor(v, 16);\nv += __shfl_xor(v, 8);\n"
    assert _rule_ids(bad_unrolled) == ["W64-002"]

    good_unrolled = "v += __shfl_xor(v, 32);\nv += __shfl_xor(v, 16);\n"
    assert _rule_ids(good_unrolled) == []

    good_loop = "for (int offset = warpSize >> 1; offset > 0; offset >>= 1) { v += __shfl_xor(v, offset); }\n"
    assert _rule_ids(good_loop) == []


def test_w64_003_narrow_ballot_mask_type() -> None:
    bad = "unsigned int mask = __ballot(pred);\n"
    assert _rule_ids(bad) == ["W64-003"]

    bad_u32 = "uint32_t active = __activemask();\n"
    assert _rule_ids(bad_u32) == ["W64-003"]

    good = "uint64_t mask = __ballot(pred);\n"
    assert _rule_ids(good) == []

    good_ull = "unsigned long long mask = __ballot(pred);\n"
    assert _rule_ids(good_ull) == []


def test_w64_004_hardcoded_warp32_bitshift() -> None:
    bad = (
        "int warp_id = threadIdx.x >> 5;\n"
        "int lane_id = threadIdx.x & 31;\n"
        "int w2 = tid / 32;\n"
        "int l2 = tid % 32;\n"
    )
    assert _rule_ids(bad) == ["W64-004", "W64-004", "W64-004", "W64-004"]

    good = (
        "int warp_id = threadIdx.x / warpSize;\n"
        "int lane_id = threadIdx.x & (warpSize - 1);\n"
    )
    assert _rule_ids(good) == []


def test_w64_005_unguarded_warp_size_32() -> None:
    bad_const = "constexpr int WARP_SIZE = 32;\n"
    assert _rule_ids(bad_const) == ["W64-005"]

    bad_macro = "#define MY_WARP_SIZE 32\n"
    assert _rule_ids(bad_macro) == ["W64-005"]

    good_guarded = (
        "#if defined(__HIP_PLATFORM_AMD__)\n"
        "constexpr int WARP_SIZE = 64;\n"
        "#else\n"
        "constexpr int WARP_SIZE = 32;\n"
        "#endif\n"
    )
    assert _rule_ids(good_guarded) == []


def test_w64_006_unpadded_pow2_shared_mem() -> None:
    bad_32 = "__shared__ float tile[16][32];\n"
    assert _rule_ids(bad_32) == ["W64-006"]

    bad_64 = "__shared__ half smem[8][64];\n"
    assert _rule_ids(bad_64) == ["W64-006"]

    good_padded = "__shared__ float tile[16][33];\n__shared__ float tile2[16][32 + 1];\n"
    assert _rule_ids(good_padded) == []


def test_w64_007_warp32_head_dim_stride() -> None:
    bad = "int d_off = lane * 4;\n"
    assert _rule_ids(bad) == ["W64-007"]

    bad_lane_id = "float* ptr = q + lane_id * 4;\n"
    assert _rule_ids(bad_lane_id) == ["W64-007"]

    good = "for (int d = lane; d < HEAD_DIM; d += WARP_SIZE) {}\n"
    assert _rule_ids(good) == []


def test_w64_008_unsynchronized_collective() -> None:
    bad = (
        "void sync_grads(float* a, float* b, size_t n, ncclComm_t c, cudaStream_t s) {\n"
        "    ncclAllReduce(a, b, n, ncclFloat, ncclSum, c, s);\n"
        "}\n"
    )
    assert _rule_ids(bad) == ["W64-008"]

    good_sync = (
        "void sync_grads(float* a, float* b, size_t n, ncclComm_t c, cudaStream_t s) {\n"
        "    rcclAllReduce(a, b, n, ncclFloat, ncclSum, c, s);\n"
        "    hipStreamSynchronize(s);\n"
        "}\n"
    )
    assert _rule_ids(good_sync) == []

    good_comment = (
        "// stream-guarded by caller event\n"
        "ncclAllToAll(a, b, n, ncclFloat, c, s);\n"
    )
    assert _rule_ids(good_comment) == []


def test_w64_009_unguarded_cuda_ptx_and_tiled_partition() -> None:
    bad_ptx = (
        'asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem), "l"(gmem));\n'
        'asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0}, [%1];\\n" : "=r"(r) : "r"(p));\n'
        'asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 ...");\n'
        "auto g = cooperative_groups::tiled_partition<32>(tb);\n"
    )
    assert _rule_ids(bad_ptx) == ["W64-009", "W64-009", "W64-009", "W64-009"]

    good_guarded = (
        "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800\n"
        'asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem), "l"(gmem));\n'
        "auto g = cooperative_groups::tiled_partition<32>(tb);\n"
        "#endif\n"
        "#ifndef __HIP_PLATFORM_AMD__\n"
        'asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16");\n'
        "#endif\n"
        "#if !defined(USE_ROCM)\n"
        'asm volatile("mma.sync.aligned.m16n8k16");\n'
        "#endif\n"
    )
    assert _rule_ids(good_guarded) == []


def test_w64_010_warp32_head_dim_launch_and_vec_width() -> None:
    bad_div = "constexpr int elems = HEAD_DIM / 32;\n"
    assert _rule_ids(bad_div) == ["W64-010"]

    bad_lower_div = "int n = head_dim / 32;\n"
    assert _rule_ids(bad_lower_div) == ["W64-010"]

    bad_launch = "my_kernel<<<grid, 32>>>(ptr);\n"
    assert _rule_ids(bad_launch) == ["W64-010"]

    bad_dim3 = "dim3 block(32);\n"
    assert _rule_ids(bad_dim3) == ["W64-010"]

    bad_vec_mismatch = (
        "constexpr int ELEMS_PER_LANE = HEAD_DIM / WARP_SIZE;\n"
        "float4 v = reinterpret_cast<const float4*>(q)[lane_id];\n"
    )
    assert _rule_ids(bad_vec_mismatch) == ["W64-010"]

    good_guarded_vec = (
        "constexpr int ELEMS_PER_LANE = HEAD_DIM / WARP_SIZE;\n"
        "#ifndef __HIP_PLATFORM_AMD__\n"
        "float4 v = reinterpret_cast<const float4*>(q)[lane_id];\n"
        "#endif\n"
    )
    assert _rule_ids(good_guarded_vec) == []


def test_w64_011_narrow_32bit_bitops_on_ballot_mask() -> None:
    bad = (
        "int cnt = __popc(active_mask);\n"
        "int first = __ffs(lane_mask);\n"
        "int lead = __clz(__ballot(pred));\n"
    )
    assert _rule_ids(bad) == ["W64-011", "W64-011", "W64-011"]

    good_64bit = (
        "int cnt = __popcll(active_mask);\n"
        "int first = __ffsll(lane_mask);\n"
        "int lead = __clzll(__ballot(pred));\n"
    )
    assert _rule_ids(good_64bit) == []

    good_non_mask = "int bits = __popc(flag_bits);\n"
    assert _rule_ids(good_non_mask) == []


# --- Comment Stripping, Preprocessor Guards, and Suppressions ---


def test_comments_are_ignored() -> None:
    src = (
        "// constexpr int WARP_SIZE = 32;\n"
        "/*\n"
        " * __shfl_xor_sync(0xffffffffu, v, 16);\n"
        " * int lane = threadIdx.x & 31;\n"
        " */\n"
        "int ok = threadIdx.x;\n"
    )
    assert _rule_ids(src) == []


def test_inline_suppression_comment() -> None:
    src = (
        "constexpr int WARP_SIZE = 32; // wave64-audit: ignore[W64-005]\n"
        "// wave64-audit: ignore\n"
        "int lane = threadIdx.x & 31;\n"
    )
    assert _rule_ids(src) == []


def test_cuda_only_ifdef_branch_is_respected() -> None:
    src = (
        "#ifdef __HIP_PLATFORM_AMD__\n"
        "#define SHFL_XOR(v, o) __shfl_xor((v), (o), 64)\n"
        "#else\n"
        "#define SHFL_XOR(v, o) __shfl_xor_sync(0xffffffffu, (v), (o), 32)\n"
        "#endif\n"
    )
    assert _rule_ids(src) == []


@pytest.mark.parametrize(
    "macro",
    ["USE_ROCM", "ROCM_VERSION", "__HIP__", "GGML_USE_HIP"],
)
def test_upstream_hip_macro_guards_suppress_cuda_fallback(macro: str) -> None:
    src_ifdef = (
        f"#ifdef {macro}\n"
        "constexpr int WARP_SIZE = 64;\n"
        "#else\n"
        "constexpr int WARP_SIZE = 32;\n"
        "val += __shfl_xor_sync(0xffffffffu, val, 16);\n"
        "#endif\n"
    )
    assert _rule_ids(src_ifdef) == []

    src_ifndef = (
        f"#ifndef {macro}\n"
        "constexpr int WARP_SIZE = 32;\n"
        "int lane = threadIdx.x & 31;\n"
        "#endif\n"
    )
    assert _rule_ids(src_ifndef) == []

    src_if_defined = (
        f"#if defined({macro})\n"
        "uint64_t m = __ballot(pred);\n"
        "#else\n"
        "uint32_t m = __ballot_sync(0xffffffffu, pred);\n"
        "#endif\n"
    )
    assert _rule_ids(src_if_defined) == []

    src_if_not_defined = (
        f"#if !defined({macro})\n"
        "constexpr int WARP_SIZE = 32;\n"
        "#endif\n"
    )
    assert _rule_ids(src_if_not_defined) == []


def test_if_bare_use_rocm_and_ggml_use_hip_guards() -> None:
    src = (
        "#if USE_ROCM\n"
        "constexpr int WARP_SIZE = 64;\n"
        "#else\n"
        "constexpr int WARP_SIZE = 32;\n"
        "#endif\n"
        "#if !GGML_USE_HIP\n"
        "int lane = threadIdx.x & 31;\n"
        "#endif\n"
    )
    assert _rule_ids(src) == []


def test_cpp_and_cc_files_scanned_only_for_w64_008(tmp_path: Path) -> None:
    cpp_file = tmp_path / "comm.cpp"
    cpp_file.write_text(
        "void run_allreduce(float* a, float* b, size_t n, ncclComm_t c, cudaStream_t s) {\n"
        "    constexpr int WARP_SIZE = 32;\n"
        "    int lane = tid & 31;\n"
        "    ncclAllReduce(a, b, n, ncclFloat, ncclSum, c, s);\n"
        "}\n",
        encoding="utf-8",
    )
    cc_file = tmp_path / "comm_sync.cc"
    cc_file.write_text(
        "void run_sync(float* a, float* b, size_t n, ncclComm_t c, cudaStream_t s) {\n"
        "    rcclAllReduce(a, b, n, ncclFloat, ncclSum, c, s);\n"
        "    hipStreamSynchronize(s);\n"
        "}\n",
        encoding="utf-8",
    )

    res = scan_paths([tmp_path])
    assert len(res.files_scanned) == 2
    assert [f.rule_id for f in res.findings] == ["W64-008"]
    assert res.findings[0].file.endswith("comm.cpp")


# --- Example Files Verification ---


def test_buggy_example_triggers_all_11_rules() -> None:
    findings = scan_file(EXAMPLES_DIR / "buggy_warp32_attn.cu")
    found_ids = {f.rule_id for f in findings}
    assert found_ids == set(RULES.keys())


def test_portable_example_has_zero_false_positives() -> None:
    findings = scan_file(EXAMPLES_DIR / "portable_wave64_attn.cu")
    assert findings == []


# --- Output Formats & SARIF v2.1.0 Validation ---


def test_output_formats_and_sarif_schema() -> None:
    res = scan_paths([EXAMPLES_DIR / "buggy_warp32_attn.cu"])

    # Text
    txt = format_text(res, no_color=True)
    assert "W64-001" in txt
    assert "Summary:" in txt

    # JSON
    parsed_json = json.loads(format_json(res))
    assert parsed_json["tool"] == "wave64-audit"
    assert parsed_json["summary"]["errors"] > 0
    assert parsed_json["summary"]["warnings"] > 0
    assert len(parsed_json["findings"]) == len(res.findings)

    # SARIF v2.1.0
    sarif = json.loads(format_sarif(res))
    assert sarif["version"] == "2.1.0"
    assert "sarif-schema-2.1.0.json" in sarif["$schema"]
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "wave64-audit"
    assert len(run["tool"]["driver"]["rules"]) == len(RULES) == 11
    assert len(run["results"]) == len(res.findings)
    first_res = run["results"][0]
    assert first_res["ruleId"].startswith("W64-")
    loc = first_res["locations"][0]["physicalLocation"]
    assert loc["region"]["startLine"] >= 1
    assert loc["region"]["startColumn"] >= 1

    # Markdown
    md = format_markdown(res)
    assert "## wave64-audit Scorecard" in md
    assert "| `W64-001` |" in md


# --- CLI Exit Codes ---


def test_cli_exit_codes(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    # Clean file -> exit 0
    rc_clean = main([str(EXAMPLES_DIR / "portable_wave64_attn.cu"), "--no-color"])
    assert rc_clean == 0

    # Buggy file with default --fail-on error -> exit 1
    rc_err = main([str(EXAMPLES_DIR / "buggy_warp32_attn.cu"), "--no-color"])
    assert rc_err == 1

    # Buggy file with --fail-on none -> exit 0
    rc_none = main([str(EXAMPLES_DIR / "buggy_warp32_attn.cu"), "--fail-on", "none", "--no-color"])
    assert rc_none == 0

    # Warning-only file: passes --fail-on error, fails --fail-on warning
    warn_file = tmp_path / "warn_only.cu"
    warn_file.write_text("__shared__ float smem[8][32];\n", encoding="utf-8")
    assert main([str(warn_file), "--fail-on", "error", "--no-color"]) == 0
    assert main([str(warn_file), "--fail-on", "warning", "--no-color"]) == 1

    # SARIF output to file
    sarif_out = tmp_path / "out.sarif"
    rc_sarif = main(
        [
            str(EXAMPLES_DIR / "buggy_warp32_attn.cu"),
            "--format",
            "sarif",
            "--fail-on",
            "none",
            "--output",
            str(sarif_out),
        ]
    )
    assert rc_sarif == 0
    data = json.loads(sarif_out.read_text(encoding="utf-8"))
    assert data["version"] == "2.1.0"
    _ = capsys.readouterr()


# --- MCP JSON-RPC 2.0 Server Tests ---


def test_mcp_initialize_and_tools_list() -> None:
    init_resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "wave64-audit"

    notif_resp = handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_resp is None

    list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    tools = list_resp["result"]["tools"]
    assert len(tools) == 1
    assert tools[0]["name"] == "audit_wave64"
    assert "code_or_path" in tools[0]["inputSchema"]["properties"]


def test_mcp_tools_call_inline_and_path() -> None:
    # Inline buggy snippet
    resp_inline = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "audit_wave64",
                "arguments": {
                    "code_or_path": "int c = __popc(active_mask);\nauto t = tiled_partition<32>(tb);\n",
                    "fail_on": "error",
                },
            },
        }
    )
    assert resp_inline is not None
    assert resp_inline["result"]["isError"] is False
    payload = json.loads(resp_inline["result"]["content"][0]["text"])
    assert payload["mode"] == "inline"
    assert payload["passed"] is False
    rule_ids = [f["rule_id"] for f in payload["findings"]]
    assert "W64-009" in rule_ids
    assert "W64-011" in rule_ids

    # File path (portable clean example)
    resp_path = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "audit_wave64",
                "arguments": {
                    "code_or_path": str(EXAMPLES_DIR / "portable_wave64_attn.cu"),
                    "fail_on": "warning",
                },
            },
        }
    )
    assert resp_path is not None
    payload_path = json.loads(resp_path["result"]["content"][0]["text"])
    assert payload_path["mode"] == "path"
    assert payload_path["passed"] is True
    assert payload_path["summary"]["total_findings"] == 0


def test_mcp_stdio_loop() -> None:
    reqs = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {
                        "name": "audit_wave64",
                        "arguments": {"code_or_path": "constexpr int x = HEAD_DIM / 32;"},
                    },
                }
            ),
        ]
    ) + "\n"
    out = io.StringIO()
    rc = run_mcp_server(stdin=io.StringIO(reqs), stdout=out)
    assert rc == 0
    lines = [json.loads(ln) for ln in out.getvalue().strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["id"] == 10
    assert lines[1]["id"] == 11
    payload = json.loads(lines[1]["result"]["content"][0]["text"])
    assert [f["rule_id"] for f in payload["findings"]] == ["W64-010"]


# --- Round 4 P0.1 & P1.1 Tests: MCP Workspace Scoping, #elif ROCm, Upstream Macros, Local W64-010 ---


def test_mcp_workspace_path_traversal_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    inside = workspace / "kernel.cu"
    inside.write_text("constexpr int WARP_SIZE = 32;\n", encoding="utf-8")

    outside = tmp_path / "secret.cu"
    outside.write_text("constexpr int WARP_SIZE = 32;\n", encoding="utf-8")

    monkeypatch.setenv("WAVE64_AUDIT_ROOT", str(workspace))

    # Inside workspace succeeds
    ok = audit_wave64(path=str(inside))
    assert ok["mode"] == "path"
    assert ok["summary"]["errors"] == 1

    # Relative path traversal outside root is rejected
    with pytest.raises(ValueError, match="outside allowed workspace root"):
        audit_wave64(path="../secret.cu")

    # Absolute path outside root is rejected
    with pytest.raises(ValueError, match="outside allowed workspace root"):
        audit_wave64(path=str(outside))

    # JSON-RPC MCP call returns clean isError=True response
    resp = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "audit_wave64",
                "arguments": {"code_or_path": "../../etc/passwd"},
            },
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is True
    err_payload = json.loads(resp["result"]["content"][0]["text"])
    assert "outside allowed workspace root" in err_payload["error"]


def test_elif_defined_use_rocm_and_hip_platform_amd() -> None:
    src = (
        "#if defined(USE_CPU)\n"
        "int x = 0;\n"
        "#elif defined(USE_ROCM)\n"
        "constexpr int WARP_SIZE = 64;\n"
        "val += __shfl_xor(val, 32);\n"
        "#else\n"
        "constexpr int WARP_SIZE = 32;\n"
        "val += __shfl_xor_sync(0xffffffffu, val, 16);\n"
        "#endif\n"
        "#if defined(__CUDA_ARCH__)\n"
        "int lane = threadIdx.x & 31;\n"
        "#elif defined(__HIP_PLATFORM_AMD__)\n"
        "int lane = threadIdx.x & 63;\n"
        "#endif\n"
    )
    assert _rule_ids(src) == []

    # Buggy code INSIDE #elif defined(USE_ROCM) must still be caught!
    buggy_in_rocm = (
        "#if defined(__CUDA_ARCH__)\n"
        "int lane = threadIdx.x & 31;\n"
        "#elif defined(USE_ROCM)\n"
        "int lane = threadIdx.x & 31;\n"
        "#endif\n"
    )
    assert _rule_ids(buggy_in_rocm) == ["W64-004"]


def test_upstream_warp_size_macros_suppress_false_positives() -> None:
    src = (
        "#if VLLM_WARP_SIZE == 32\n"
        "val += __shfl_xor_sync(0xffffffffu, val, 16);\n"
        "#endif\n"
        "if constexpr (GGML_CUDA_WARP_SIZE == 32) {\n"
        "    int lane = threadIdx.x & 31;\n"
        "    val += __shfl_xor_sync(0xffffffffu, val, 16);\n"
        "}\n"
        "if (kWarpSize == 32) {\n"
        "    int w = threadIdx.x >> 5;\n"
        "}\n"
    )
    assert _rule_ids(src) == []


def test_w64_010_vector_width_scoped_locally_not_file_wide() -> None:
    src = (
        "__global__ void attn_kernel(const float* q) {\n"
        "    constexpr int ELEMS_PER_LANE = HEAD_DIM / VLLM_WARP_SIZE;\n"
        "    if constexpr (ELEMS_PER_LANE == 4) {\n"
        "        float4 v = reinterpret_cast<const float4*>(q)[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "__global__ void unrelated_copy_kernel(const float4* src, float4* dst) {\n"
        "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
        "    dst[i] = src[i];\n"
        "}\n"
    )
    assert _rule_ids(src) == []
