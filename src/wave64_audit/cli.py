"""Command-line interface for wave64-audit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence, Set

from wave64_audit import __version__
from wave64_audit.mcp_server import run_mcp_server
from wave64_audit.report import format_json, format_markdown, format_sarif, format_text
from wave64_audit.rules import RULES
from wave64_audit.scanner import scan_paths


def _parse_rule_set(raw: Optional[str]) -> Optional[Set[str]]:
    if not raw:
        return None
    rules = {tok.strip().upper() for tok in raw.split(",") if tok.strip()}
    unknown = rules - set(RULES.keys())
    if unknown:
        raise ValueError(f"Unknown rule ID(s): {', '.join(sorted(unknown))}")
    return rules


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wave64-audit",
        description=(
            "Static linter for NVIDIA CUDA (Warp-32) -> AMD ROCm / Hygon DCU "
            "(Wavefront-64) GPU kernel porting bugs."
        ),
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="File(s) or directory(ies) to scan (.cu, .cuh, .hip, .h, .hpp).",
    )
    parser.add_argument(
        "--mcp",
        action="store_true",
        help="Run as a zero-dependency JSON-RPC 2.0 stdio MCP server.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json", "sarif", "markdown"],
        default="text",
        help="Output format (default: text).",
    )
    parser.add_argument(
        "--fail-on",
        choices=["error", "warning", "none"],
        default="error",
        help="Minimum severity that causes a non-zero exit code (default: error).",
    )
    parser.add_argument(
        "--select",
        default=None,
        help="Comma-separated rule IDs to enable (e.g. W64-001,W64-002).",
    )
    parser.add_argument(
        "--ignore",
        default=None,
        help="Comma-separated rule IDs to ignore (e.g. W64-006,W64-008).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Write report output to a file instead of stdout.",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color codes in text output.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mcp:
        return run_mcp_server()

    if not args.paths:
        parser.error("the following arguments are required: paths (unless --mcp is specified)")

    try:
        selected = _parse_rule_set(args.select)
        ignored = _parse_rule_set(args.ignore)
        result = scan_paths(args.paths, selected_rules=selected, ignored_rules=ignored)
    except (FileNotFoundError, ValueError) as exc:
        print(f"wave64-audit: error: {exc}", file=sys.stderr)
        return 2

    if args.format == "text":
        rendered = format_text(result, no_color=args.no_color)
    elif args.format == "json":
        rendered = format_json(result, version=__version__)
    elif args.format == "sarif":
        rendered = format_sarif(result, version=__version__)
    elif args.format == "markdown":
        rendered = format_markdown(result)
    else:
        print(f"wave64-audit: error: unsupported format {args.format}", file=sys.stderr)
        return 2

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    if args.fail_on == "none":
        return 0
    if args.fail_on == "warning" and (result.error_count > 0 or result.warning_count > 0):
        return 1
    if args.fail_on == "error" and result.error_count > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
