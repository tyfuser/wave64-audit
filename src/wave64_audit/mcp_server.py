"""Zero-dependency JSON-RPC 2.0 stdio MCP server for wave64-audit.

Run via:
    wave64-audit --mcp
    python -m wave64_audit.mcp_server
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union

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


def _get_workspace_root(workspace_root: Optional[Union[str, Path]] = None) -> Path:
    if workspace_root is not None:
        return Path(workspace_root).resolve()
    env_root = os.environ.get("WAVE64_AUDIT_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    return Path(os.getcwd()).resolve()


def _resolve_scoped_path(raw_path: str, root: Path) -> Path:
    """Resolve a user-provided path and ensure it stays within `root`."""
    expanded = Path(raw_path).expanduser()
    resolved = (root / expanded).resolve() if not expanded.is_absolute() else expanded.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"Access denied: path {raw_path!r} resolves outside allowed workspace root {str(root)!r}"
        ) from exc
    return resolved


def _is_path_candidate(raw: str, root: Path) -> bool:
    """Return True if a single-line input looks like a filesystem path (including traversal attempts)."""
    if not raw or "\n" in raw:
        return False
    p = Path(raw)
    if p.exists() or (root / p).exists():
        return True
    has_code_syntax = any(ch in raw for ch in (";", "(", ")", "{", "}", "="))
    if not has_code_syntax:
        if ".." in p.parts or raw.startswith(("/", "~")):
            return True
    return False


def audit_wave64(
    code_or_path: Optional[str] = None,
    fail_on: str = "error",
    *,
    path: Optional[str] = None,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run wave64-audit on an inline code snippet or a workspace-scoped filesystem path."""
    if fail_on not in ("error", "warning", "none"):
        raise ValueError(f"Invalid fail_on value: {fail_on!r} (expected error, warning, or none)")

    root = _get_workspace_root(workspace_root)

    if path is not None:
        raw_target = path.strip()
        scoped = _resolve_scoped_path(raw_target, root)
        if not scoped.exists():
            raise FileNotFoundError(f"Path not found: {raw_target}")
        result = scan_paths([scoped])
        mode = "path"
    else:
        if code_or_path is None:
            raise ValueError("Either 'code_or_path' or 'path' must be provided.")
        stripped = code_or_path.strip()
        if _is_path_candidate(stripped, root):
            scoped = _resolve_scoped_path(stripped, root)
            if not scoped.exists():
                raise FileNotFoundError(f"Path not found: {stripped}")
            result = scan_paths([scoped])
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
        if not isinstance(arguments, dict) or (
            "code_or_path" not in arguments and "path" not in arguments
        ):
            return _jsonrpc_error(
                req_id, -32602, "Missing required argument 'code_or_path' for audit_wave64"
            )
        try:
            payload = audit_wave64(
                code_or_path=(
                    str(arguments["code_or_path"])
                    if "code_or_path" in arguments
                    else None
                ),
                path=str(arguments["path"]) if "path" in arguments else None,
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
