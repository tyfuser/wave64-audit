"""Output formatters for wave64-audit: text, json, sarif (v2.1.0), and markdown."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List

from wave64_audit.rules import RULES, Finding, Severity
from wave64_audit.scanner import ScanResult

SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/"
    "sarif-2.1/schema/sarif-schema-2.1.0.json"
)


class _Ansi:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    YELLOW = "\033[33m"
    GREEN = "\033[32m"
    CYAN = "\033[36m"
    MAGENTA = "\033[35m"


def _use_color(no_color: bool) -> bool:
    if no_color or os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def format_text(result: ScanResult, no_color: bool = False) -> str:
    """Render findings as a colored terminal report with summary scorecard."""
    color = _use_color(no_color)

    def c(code: str, text: str) -> str:
        return f"{code}{text}{_Ansi.RESET}" if color else text

    lines: List[str] = []
    header = c(_Ansi.BOLD + _Ansi.CYAN, "wave64-audit") + c(
        _Ansi.DIM, " — CUDA (Warp-32) -> ROCm/DCU (Wavefront-64) Static Linter"
    )
    lines.append(header)
    lines.append("-" * 74)

    if not result.findings:
        lines.append(
            c(
                _Ansi.BOLD + _Ansi.GREEN,
                f"PASS: 0 issues across {len(result.files_scanned)} file(s). "
                "Wavefront-64 clean!",
            )
        )
        return "\n".join(lines) + "\n"

    for f in result.findings:
        sev_color = _Ansi.RED if f.severity == Severity.ERROR else _Ansi.YELLOW
        sev_badge = c(_Ansi.BOLD + sev_color, f"[{f.severity.value}]")
        rule_tag = c(_Ansi.BOLD + _Ansi.MAGENTA, f.rule_id)
        loc = c(_Ansi.BOLD, f"{f.file}:{f.line}:{f.col}")
        lines.append(f"{loc}  {sev_badge} {rule_tag}: {f.title}")
        lines.append(f"  {c(_Ansi.DIM, '|')} {f.snippet.strip()}")
        lines.append(f"  {c(_Ansi.CYAN, 'Why:')} {f.explanation}")
        fix_first, *fix_rest = f.suggestion.splitlines()
        lines.append(f"  {c(_Ansi.GREEN, 'Fix:')} {fix_first}")
        for extra in fix_rest:
            lines.append(f"       {extra}")
        lines.append("")

    # Summary table by rule
    counts_by_rule: Dict[str, int] = {}
    for f in result.findings:
        counts_by_rule[f.rule_id] = counts_by_rule.get(f.rule_id, 0) + 1

    lines.append("-" * 74)
    lines.append(c(_Ansi.BOLD, "Summary:"))
    lines.append(
        f"  Files scanned : {len(result.files_scanned)}\n"
        f"  Errors        : {c(_Ansi.RED, str(result.error_count))}\n"
        f"  Warnings      : {c(_Ansi.YELLOW, str(result.warning_count))}\n"
        f"  Total findings: {len(result.findings)}"
    )
    lines.append("")
    lines.append(f"  {'Rule':<10} {'Severity':<10} {'Count':<6} Title")
    lines.append(f"  {'-' * 10} {'-' * 10} {'-' * 6} {'-' * 42}")
    for rule_id in sorted(counts_by_rule):
        rule = RULES[rule_id]
        lines.append(
            f"  {rule_id:<10} {rule.severity.value:<10} {counts_by_rule[rule_id]:<6} {rule.title}"
        )

    return "\n".join(lines) + "\n"


def format_json(result: ScanResult, version: str = "0.1.0") -> str:
    """Render findings as machine-readable JSON."""
    payload = {
        "tool": "wave64-audit",
        "version": version,
        "summary": {
            "files_scanned": len(result.files_scanned),
            "errors": result.error_count,
            "warnings": result.warning_count,
            "total": len(result.findings),
        },
        "files": result.files_scanned,
        "findings": [
            {
                "rule_id": f.rule_id,
                "severity": f.severity.value,
                "file": f.file,
                "line": f.line,
                "col": f.col,
                "snippet": f.snippet.strip(),
                "title": f.title,
                "explanation": f.explanation,
                "suggestion": f.suggestion,
            }
            for f in result.findings
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def _normalize_sarif_uri(file_path: str) -> str:
    p = Path(file_path)
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
        return rel.as_posix()
    except ValueError:
        return p.as_posix()


def format_sarif(result: ScanResult, version: str = "0.1.0") -> str:
    """Render findings as SARIF v2.1.0 for GitHub Code Scanning."""
    rules_spec = []
    for rule_id in sorted(RULES):
        rule = RULES[rule_id]
        level = "error" if rule.severity == Severity.ERROR else "warning"
        rules_spec.append(
            {
                "id": rule.rule_id,
                "name": rule.name,
                "shortDescription": {"text": rule.title},
                "fullDescription": {"text": rule.explanation},
                "help": {
                    "text": f"{rule.explanation}\n\nFix: {rule.suggestion}",
                    "markdown": f"**Why:** {rule.explanation}\n\n**Fix:**\n```\n{rule.suggestion}\n```",
                },
                "defaultConfiguration": {"level": level},
                "properties": {
                    "tags": ["gpu", "cuda", "rocm", "hip", "wavefront64"],
                    "precision": "high",
                },
            }
        )

    sarif_results = []
    for f in result.findings:
        level = "error" if f.severity == Severity.ERROR else "warning"
        sarif_results.append(
            {
                "ruleId": f.rule_id,
                "level": level,
                "message": {
                    "text": f"{f.title}. {f.suggestion}",
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {
                                "uri": _normalize_sarif_uri(f.file),
                            },
                            "region": {
                                "startLine": f.line,
                                "startColumn": f.col,
                                "snippet": {"text": f.snippet.strip()},
                            },
                        }
                    }
                ],
            }
        )

    sarif_doc = {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "wave64-audit",
                        "version": version,
                        "informationUri": "https://github.com/tyfuser/wave64-audit",
                        "rules": rules_spec,
                    }
                },
                "results": sarif_results,
            }
        ],
    }
    return json.dumps(sarif_doc, indent=2) + "\n"


def format_markdown(result: ScanResult) -> str:
    """Render findings as a Markdown scorecard suitable for PR comments."""
    status = "PASS" if result.error_count == 0 and result.warning_count == 0 else (
        "FAIL" if result.error_count > 0 else "WARN"
    )
    lines: List[str] = [
        "## wave64-audit Scorecard",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Status | **{status}** |",
        f"| Files Scanned | {len(result.files_scanned)} |",
        f"| Errors | {result.error_count} |",
        f"| Warnings | {result.warning_count} |",
        f"| Total Findings | {len(result.findings)} |",
        "",
    ]

    if not result.findings:
        lines.append("No Warp-32 -> Wavefront-64 porting issues detected.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "### Findings",
            "",
            "| Rule | Severity | Location | Issue | Fix |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for f in result.findings:
        fix_inline = " ".join(f.suggestion.splitlines()).replace("|", "\\|")
        title_inline = f.title.replace("|", "\\|")
        lines.append(
            f"| `{f.rule_id}` | **{f.severity.value}** | `{f.file}:{f.line}:{f.col}` "
            f"| {title_inline} | {fix_inline} |"
        )

    return "\n".join(lines) + "\n"
