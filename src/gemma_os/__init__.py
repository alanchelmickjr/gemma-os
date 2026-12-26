"""GemmaOS: Cooperative Dual-Model & Proprioceptive Salience Graph Engine."""

from .chat_session import ConversationalSession
from .config import GemmaOSConfig
from .dashboard import (
    DashboardStateController,
    GemmaOSDashboardServer,
    XavierHardwareTelemetryProbe,
)
from .duplex_audio import (
    POWERCONF_LED_MASKS,
    PowerConfLedController,
    VoiceDaemonManager,
    discover_powerconf_hidraw,
    discover_powerconf_mute_sysfs,
)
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
from .memory_graph import PRIORITY_TIERS, SalienceMemoryGraph
from .orchestrator import LongTermConsolidationWorker, MasterOrchestrator
from .proprioception import ProprioceptiveSensor, ProprioceptiveSnapshot
from .realtime_trainer import OnlinePlasticityEngine, weighted_cosine_similarity
from .salience import SalienceSignals
from .socket_bridge import BridgeClient, GemmaOSService, UnixSocketDaemon
from .vault import EncryptedVault, VaultIntegrityError, scrub_potential_secrets

__all__ = [
    "ArchitectReadOnlyGate",
    "BridgeClient",
    "ConversationalSession",
    "DashboardStateController",
    "EncryptedVault",
    "FrontierSubagentRunner",
    "GateViolationError",
    "GemmaOSConfig",
    "GemmaOSDashboardServer",
    "GemmaOSMcpServer",
    "GemmaOSService",
    "LongTermConsolidationWorker",
    "MasterOrchestrator",
    "OnlinePlasticityEngine",
    "POWERCONF_LED_MASKS",
    "PRIORITY_TIERS",
    "PowerConfLedController",
    "ProprioceptiveSensor",
    "ProprioceptiveSnapshot",
    "SalienceMemoryGraph",
    "SalienceSignals",
    "StorageBoundaryGate",
    "SubagentWorkOrder",
    "SubagentWorkOrderGate",
    "UnixSocketDaemon",
    "VaultIntegrityError",
    "VoiceDaemonManager",
    "WriteLease",
    "XavierHardwareTelemetryProbe",
    "discover_powerconf_hidraw",
    "discover_powerconf_mute_sysfs",
    "scrub_potential_secrets",
    "weighted_cosine_similarity",
]
