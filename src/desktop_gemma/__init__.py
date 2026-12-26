"""Desktop Gemma: Cooperative Dual-Model & Proprioceptive Salience Graph Engine."""

from .config import DesktopGemmaConfig
from .frontier_subagent import FrontierSubagentRunner
from .gates import (
    ArchitectReadOnlyGate,
    GateViolationError,
    StorageBoundaryGate,
    SubagentWorkOrder,
    SubagentWorkOrderGate,
    WriteLease,
)
from .mcp_server import DesktopGemmaMcpServer
from .memory_graph import SalienceMemoryGraph
from .proprioception import ProprioceptiveSensor, ProprioceptiveSnapshot
from .salience import SalienceSignals
from .socket_bridge import BridgeClient, DesktopGemmaService, UnixSocketDaemon

__all__ = [
    "ArchitectReadOnlyGate",
    "BridgeClient",
    "DesktopGemmaConfig",
    "DesktopGemmaMcpServer",
    "DesktopGemmaService",
    "FrontierSubagentRunner",
    "GateViolationError",
    "ProprioceptiveSensor",
    "ProprioceptiveSnapshot",
    "SalienceMemoryGraph",
    "SalienceSignals",
    "StorageBoundaryGate",
    "SubagentWorkOrder",
    "SubagentWorkOrderGate",
    "UnixSocketDaemon",
    "WriteLease",
]
