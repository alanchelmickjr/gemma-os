"""Desktop Gemma: Cooperative Dual-Model & Proprioceptive Salience Graph Engine."""

from .config import DesktopGemmaConfig
from .gates import (
    ArchitectReadOnlyGate,
    GateViolationError,
    StorageBoundaryGate,
    SubagentWorkOrder,
    SubagentWorkOrderGate,
    WriteLease,
)
from .memory_graph import SalienceMemoryGraph
from .proprioception import ProprioceptiveSensor, ProprioceptiveSnapshot
from .salience import SalienceSignals

__all__ = [
    "ArchitectReadOnlyGate",
    "DesktopGemmaConfig",
    "GateViolationError",
    "ProprioceptiveSensor",
    "ProprioceptiveSnapshot",
    "SalienceMemoryGraph",
    "SalienceSignals",
    "StorageBoundaryGate",
    "SubagentWorkOrder",
    "SubagentWorkOrderGate",
    "WriteLease",
]
