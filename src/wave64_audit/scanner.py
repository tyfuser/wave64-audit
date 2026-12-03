"""Static source scanner with comment stripping and HIP/CUDA preprocessor guard tracking."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple

from wave64_audit.rules import RULES, Finding, Severity, match_line_rules

GPU_EXTENSIONS: Set[str] = {".cu", ".cuh", ".hip", ".h", ".hpp"}
HOST_COLLECTIVE_EXTENSIONS: Set[str] = {".cpp", ".cc"}
HOST_COLLECTIVE_RULES: Set[str] = {"W64-008"}
SCANNABLE_EXTENSIONS: Set[str] = GPU_EXTENSIONS | HOST_COLLECTIVE_EXTENSIONS
IGNORED_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".venv",
    "venv",
    ".pytest_cache",
}

_HIP_MACROS = (
    r"(?:__HIP_PLATFORM_AMD__|__HIP_PLATFORM_HCC__|__HIPCC__|__HIP__"
    r"|USE_ROCM|ROCM_VERSION|GGML_USE_HIP)"
)
_WARP_SIZE_MACROS = r"(?:VLLM_WARP_SIZE|GGML_CUDA_WARP_SIZE|WARP_SIZE|kWarpSize)"

_RE_IF_HIP = re.compile(
    rf"^\s*#\s*(?:ifdef\s+{_HIP_MACROS}\b"
    rf"|if\s+.*(?<!\!)\bdefined\s*\(?\s*{_HIP_MACROS}\b"
    rf"|if\s+(?!.*!\s*(?:defined\s*\(?\s*)?{_HIP_MACROS}\b){_HIP_MACROS}\b"
    rf"|if\s+.*\b{_WARP_SIZE_MACROS}\s*==\s*64\b)"
)
_RE_IF_NOT_HIP = re.compile(
    rf"^\s*#\s*(?:ifndef\s+{_HIP_MACROS}\b"
    rf"|if\s+.*!\s*defined\s*\(?\s*{_HIP_MACROS}\b"
    rf"|if\s+!\s*{_HIP_MACROS}\b"
    rf"|if\s+.*\b{_WARP_SIZE_MACROS}\s*==\s*32\b"
    r"|ifdef\s+__CUDA_ARCH__\b"
    r"|if\s+(?!.*!\s*(?:defined\s*\(?\s*)?__CUDA_ARCH__\b).*\b__CUDA_ARCH__\b)"
)
_RE_IF_ANY = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef)\b")
_RE_ELIF = re.compile(r"^\s*#\s*elif\b")
_RE_ELIF_HIP = re.compile(
    rf"^\s*#\s*elif\s+(?:.*(?<!\!)\bdefined\s*\(?\s*{_HIP_MACROS}\b"
    rf"|(?!.*!\s*(?:defined\s*\(?\s*)?{_HIP_MACROS}\b){_HIP_MACROS}\b"
    rf"|.*\b{_WARP_SIZE_MACROS}\s*==\s*64\b)"
)
_RE_ELIF_CUDA = re.compile(
    rf"^\s*#\s*elif\s+.*(?:__CUDA_ARCH__|__CUDACC__"
    rf"|!\s*(?:defined\s*\(?\s*)?{_HIP_MACROS}\b"
    rf"|\b{_WARP_SIZE_MACROS}\s*==\s*32\b)"
)
_RE_ELSE = re.compile(r"^\s*#\s*else\b")
_RE_ENDIF = re.compile(r"^\s*#\s*endif\b")
_RE_WARP32_RUNTIME_GUARD = re.compile(
    rf"\b(?:if\s*(?:constexpr\s*)?\(\s*[^)]*\b{_WARP_SIZE_MACROS}\s*==\s*32\b"
    rf"|\b{_WARP_SIZE_MACROS}\s*==\s*32\s*\?)"
)

_RE_IGNORE = re.compile(
    r"wave64-audit:\s*ignore(?:\s*\[\s*([A-Za-z0-9_,\s-]+)\s*\])?",
    re.IGNORECASE,
)


@dataclass
class ScanResult:
    files_scanned: List[str] = field(default_factory=list)
    findings: List[Finding] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.WARNING)


def strip_comments_preserve_layout(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving line numbers and column offsets."""
    out: List[str] = []
    i = 0
    n = len(source)
    in_string = False
    in_char = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue

        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue

        if ch == "/" and nxt == "*":
            in_block_comment = True
            out.append("  ")
            i += 2
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "'":
            in_char = True
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _parse_line_suppressions(raw_line: str) -> Optional[Set[str]]:
    """Return None if no suppression, empty set for suppress-all, or set of rule IDs."""
    m = _RE_IGNORE.search(raw_line)
    if not m:
        return None
    rule_list = m.group(1)
    if not rule_list:
        return set()
    return {tok.strip().upper() for tok in rule_list.split(",") if tok.strip()}


def _is_suppressed(rule_id: str, raw_lines: List[str], line_idx: int) -> bool:
    for idx in (line_idx, line_idx - 1):
        if idx < 0:
            continue
        # Only check preceding line if it is a pure comment line
        if idx == line_idx - 1 and not raw_lines[idx].lstrip().startswith(("//", "/*")):
            continue
        sup = _parse_line_suppressions(raw_lines[idx])
        if sup is not None:
            if len(sup) == 0 or rule_id in sup:
                return True
    return False


def _update_pp_stack(stack: List[Tuple[str, bool]], line: str) -> None:
    """Track preprocessor conditionals to identify CUDA-only guarded branches."""
    if _RE_IF_NOT_HIP.match(line):
        stack.append(("cuda_guard", True))
    elif _RE_IF_HIP.match(line):
        stack.append(("hip_guard", False))
    elif _RE_IF_ANY.match(line):
        stack.append(("other", False))
    elif _RE_ELIF.match(line):
        if stack:
            kind, _ = stack[-1]
            if _RE_ELIF_HIP.match(line):
                # Entering an AMD ROCm / HIP / Wave64 branch: never CUDA-only.
                # If we came from a cuda_guard (#if __CUDA_ARCH__ ... #elif defined(USE_ROCM)),
                # a later #else is a generic fallback rather than CUDA-only.
                next_kind = "cuda_then_hip" if kind == "cuda_guard" else "hip_guard"
                stack[-1] = (next_kind, False)
            elif _RE_ELIF_CUDA.match(line):
                next_kind = "hip_guard" if kind == "hip_guard" else "cuda_guard"
                stack[-1] = (next_kind, True)
            elif kind == "cuda_guard":
                stack[-1] = ("cuda_guard", False)
            elif kind == "hip_guard":
                stack[-1] = ("hip_guard", False)
    elif _RE_ELSE.match(line):
        if stack:
            kind, is_cuda = stack[-1]
            if kind in ("hip_guard", "cuda_guard"):
                stack[-1] = (kind, not is_cuda)
            elif kind == "cuda_then_hip":
                stack[-1] = (kind, False)
    elif _RE_ENDIF.match(line):
        if stack:
            stack.pop()


def _in_warp32_runtime_guard(code_lines: List[str], line_idx: int) -> bool:
    """Return True if `line_idx` is guarded by `if [constexpr] (VLLM_WARP_SIZE == 32)` etc."""
    if _RE_WARP32_RUNTIME_GUARD.search(code_lines[line_idx]):
        return True
    # Walk backwards up to 12 lines tracking brace depth to see if we are inside a warp32 if-block.
    depth = 0
    for j in range(line_idx - 1, max(-1, line_idx - 13), -1):
        ln = code_lines[j]
        depth += ln.count("}") - ln.count("{")
        if depth < 0:
            if _RE_WARP32_RUNTIME_GUARD.search(ln):
                return True
            depth = 0
    return False


def scan_source(
    source: str,
    file_path: str = "<memory>",
    selected_rules: Optional[Set[str]] = None,
    ignored_rules: Optional[Set[str]] = None,
) -> List[Finding]:
    """Scan a CUDA/HIP source string and return all findings."""
    raw_lines = source.splitlines()
    stripped = strip_comments_preserve_layout(source)
    code_lines = stripped.splitlines()

    # Keep lengths aligned if trailing newline behaves differently
    while len(code_lines) < len(raw_lines):
        code_lines.append("")

    pp_stack: List[Tuple[str, bool]] = []
    findings: List[Finding] = []

    for idx, code_line in enumerate(code_lines):
        raw_line = raw_lines[idx]
        _update_pp_stack(pp_stack, code_line)
        in_cuda_only = any(is_cuda for _, is_cuda in pp_stack) or _in_warp32_runtime_guard(
            code_lines, idx
        )

        if not code_line.strip():
            continue

        matches = match_line_rules(code_line, raw_lines, code_lines, idx)
        for rule_id, col in matches:
            if selected_rules is not None and rule_id not in selected_rules:
                continue
            if ignored_rules is not None and rule_id in ignored_rules:
                continue

            rule = RULES[rule_id]
            if rule.respects_cuda_guard and in_cuda_only:
                continue
            if _is_suppressed(rule_id, raw_lines, idx):
                continue

            findings.append(
                Finding(
                    rule_id=rule.rule_id,
                    severity=rule.severity,
                    file=file_path,
                    line=idx + 1,
                    col=col,
                    snippet=raw_line.rstrip(),
                    title=rule.title,
                    explanation=rule.explanation,
                    suggestion=rule.suggestion,
                )
            )

    return findings


def discover_files(paths: Sequence[str | Path]) -> List[Path]:
    """Discover GPU kernel source files from a list of file or directory paths."""
    discovered: List[Path] = []
    seen: Set[Path] = set()

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {raw}")
        if p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(p)
        elif p.is_dir():
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
                for fname in sorted(files):
                    fpath = Path(root) / fname
                    if fpath.suffix.lower() in SCANNABLE_EXTENSIONS:
                        resolved = fpath.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            discovered.append(fpath)

    return discovered


def scan_file(
    path: str | Path,
    selected_rules: Optional[Set[str]] = None,
    ignored_rules: Optional[Set[str]] = None,
) -> List[Finding]:
    """Read and scan a single source file."""
    p = Path(path)
    effective_selected = selected_rules
    if p.suffix.lower() in HOST_COLLECTIVE_EXTENSIONS:
        effective_selected = (
            set(HOST_COLLECTIVE_RULES)
            if selected_rules is None
            else (selected_rules & HOST_COLLECTIVE_RULES)
        )
    source = p.read_text(encoding="utf-8", errors="replace")
    return scan_source(
        source,
        file_path=str(p),
        selected_rules=effective_selected,
        ignored_rules=ignored_rules,
    )


def scan_paths(
    paths: Sequence[str | Path],
    selected_rules: Optional[Set[str]] = None,
    ignored_rules: Optional[Set[str]] = None,
) -> ScanResult:
    """Scan all discovered GPU kernel files under the given paths."""
    files = discover_files(paths)
    result = ScanResult()
    for fpath in files:
        result.files_scanned.append(str(fpath))
        result.findings.extend(
            scan_file(fpath, selected_rules=selected_rules, ignored_rules=ignored_rules)
        )
    return result
