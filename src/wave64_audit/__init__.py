"""wave64-audit: Static linter for CUDA (Warp-32) to ROCm/HIP (Wavefront-64) kernel porting bugs."""

from wave64_audit.rules import RULES, Finding, Rule, Severity
from wave64_audit.scanner import ScanResult, scan_file, scan_paths, scan_source

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RULES",
    "Finding",
    "Rule",
    "Severity",
    "ScanResult",
    "scan_file",
    "scan_paths",
    "scan_source",
]
