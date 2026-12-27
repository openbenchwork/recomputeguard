"""RecomputeGuard: numerical parity, localization and verified repair.

Public API for comparing ordinary PyTorch execution against activation
checkpointed execution on CPU.
"""

from .compare import DEFAULT_ATOL, DEFAULT_RTOL
from .config import CheckpointConfig
from .engine import Case, ParityReport, compare_executions, evaluate_case
from .localize import LocalizationReport, RegionScore, localize_graph
from .repair import (
    RejectedCandidate,
    RepairReport,
    VerificationReport,
    search_repairs,
    verify_alternative,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_ATOL",
    "DEFAULT_RTOL",
    "Case",
    "CheckpointConfig",
    "LocalizationReport",
    "ParityReport",
    "RegionScore",
    "RepairReport",
    "RejectedCandidate",
    "VerificationReport",
    "compare_executions",
    "evaluate_case",
    "localize_graph",
    "search_repairs",
    "verify_alternative",
    "__version__",
]
