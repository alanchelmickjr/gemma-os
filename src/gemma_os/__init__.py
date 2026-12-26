"""GemmaOS: Cooperative Dual-Model & Proprioceptive Salience Graph Engine."""

from .config import GemmaOSConfig
from .frontier_subagent import FrontierSubagentRunner
from .gates import (
    ArchitectReadOnlyGate,
    GateViolationError,
    StorageBoundaryGate,
    SubagentWorkOrder,
    SubagentWorkOrderGate,
    WriteLease,
)
from .mcp_server import GemmaOSMcpServer
from .memory_graph import SalienceMemoryGraph
from .proprioception import ProprioceptiveSensor, ProprioceptiveSnapshot
from .realtime_trainer import OnlinePlasticityEngine, weighted_cosine_similarity
from .salience import SalienceSignals
from .socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon

__all__ = [
    "ArchitectReadOnlyGate",
    "BridgeClient",
    "FrontierSubagentRunner",
    "GateViolationError",
    "GemmaOSConfig",
    "GemmaOSMcpServer",
    "GemmaOSService",
    "OnlinePlasticityEngine",
    "ProprioceptiveSensor",
    "ProprioceptiveSnapshot",
    "SalienceMemoryGraph",
    "SalienceSignals",
    "StorageBoundaryGate",
    "SubagentWorkOrder",
    "SubagentWorkOrderGate",
    "UnixSocketDaemon",
    "WriteLease",
    "weighted_cosine_similarity",
]
