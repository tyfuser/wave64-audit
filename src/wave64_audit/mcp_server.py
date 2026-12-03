"""Zero-dependency JSON-RPC 2.0 stdio MCP server for wave64-audit.

Run via:
    wave64-audit --mcp
    python -m wave64_audit.mcp_server
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

from wave64_audit import __version__
from wave64_audit.rules import Severity
from wave64_audit.scanner import ScanResult, scan_paths, scan_source

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "audit_wave64",
        "description": (
            "Static linter for NVIDIA CUDA (Warp-32) -> AMD ROCm / Hygon DCU "
            "(Wavefront-64) GPU kernel porting bugs (rules W64-001 through W64-011). "
            "Accepts either inline CUDA/HIP source code or a file/directory path."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code_or_path": {
                    "type": "string",
                    "description": (
                        "Inline CUDA/HIP source snippet OR a local file/directory path to scan."
                    ),
                },
                "fail_on": {
                    "type": "string",
                    "enum": ["error", "warning", "none"],
                    "default": "error",
                    "description": "Minimum severity that fails the audit (default: error).",
                },
            },
            "required": ["code_or_path"],
        },
    }
]


def audit_wave64(code_or_path: str, fail_on: str = "error") -> Dict[str, Any]:
    """Run wave64-audit on an inline code snippet or a filesystem path."""
    if fail_on not in ("error", "warning", "none"):
        raise ValueError(f"Invalid fail_on value: {fail_on!r} (expected error, warning, or none)")

    is_path = False
    if "\n" not in code_or_path and code_or_path.strip():
        candidate = Path(code_or_path.strip())
        if candidate.exists():
            is_path = True

    if is_path:
        result = scan_paths([code_or_path.strip()])
        mode = "path"
    else:
        findings = scan_source(code_or_path, file_path="<inline>.cu")
        result = ScanResult(files_scanned=["<inline>.cu"], findings=findings)
        mode = "inline"

    if fail_on == "none":
        passed = True
    elif fail_on == "warning":
        passed = result.error_count == 0 and result.warning_count == 0
    else:
        passed = result.error_count == 0

    return {
        "tool": "wave64-audit",
        "version": __version__,
        "mode": mode,
        "fail_on": fail_on,
        "passed": passed,
        "summary": {
            "files_scanned": len(result.files_scanned),
            "errors": result.error_count,
            "warnings": result.warning_count,
            "total_findings": len(result.findings),
        },
        "findings": [
            {
                "rule_id": f.rule_id,
                "severity": f.severity.value if isinstance(f.severity, Severity) else str(f.severity),
                "file": f.file,
                "line": f.line,
                "col": f.col,
                "snippet": f.snippet,
                "title": f.title,
                "explanation": f.explanation,
                "suggestion": f.suggestion,
            }
            for f in result.findings
        ],
    }


def _jsonrpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle_request(request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Process a single JSON-RPC 2.0 MCP request and return a response dict (or None for notifications)."""
    if not isinstance(request, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params") or {}

    if not isinstance(method, str):
        return _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")

    # Notifications have no 'id' and must not elicit a response.
    if req_id is None and method.startswith("notifications/"):
        return None

    if method == "initialize":
        return _jsonrpc_result(
            req_id,
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {
                    "name": "wave64-audit",
                    "version": __version__,
                },
            },
        )

    if method == "ping":
        return _jsonrpc_result(req_id, {})

    if method == "tools/list":
        return _jsonrpc_result(req_id, {"tools": TOOLS})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments") or {}
        if tool_name != "audit_wave64":
            return _jsonrpc_error(req_id, -32602, f"Unknown tool: {tool_name!r}")
        if not isinstance(arguments, dict) or "code_or_path" not in arguments:
            return _jsonrpc_error(
                req_id, -32602, "Missing required argument 'code_or_path' for audit_wave64"
            )
        try:
            payload = audit_wave64(
                code_or_path=str(arguments["code_or_path"]),
                fail_on=str(arguments.get("fail_on", "error")),
            )
        except (ValueError, FileNotFoundError) as exc:
            return _jsonrpc_result(
                req_id,
                {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            )
        return _jsonrpc_result(
            req_id,
            {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            },
        )

    if req_id is None:
        return None
    return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def run_mcp_server(
    stdin: Optional[TextIO] = None,
    stdout: Optional[TextIO] = None,
) -> int:
    """Run the stdio JSON-RPC 2.0 MCP server loop until EOF."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: Optional[Dict[str, Any]] = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            resp = handle_request(request)

        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()

    return 0


if __name__ == "__main__":
    sys.exit(run_mcp_server())
