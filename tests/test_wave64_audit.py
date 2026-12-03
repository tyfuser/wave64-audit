"""Comprehensive pytest suite for wave64-audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wave64_audit.cli import main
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


def test_buggy_example_triggers_all_8_rules() -> None:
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
    assert len(run["tool"]["driver"]["rules"]) == 8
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
