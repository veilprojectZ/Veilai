# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""VEIL infrastructure services (stdlib-only, additive compatibility layer)."""
from .contracts import (
    ComponentState,
    ErrorCode,
    ErrorInfo,
    HealthCheck,
    HealthReport,
    HealthStatus,
    OperationResult,
    RequestContext,
    error_from_exception,
    json_safe,
)
from .diagnostics import AuditFinding, AuditReport, FindingSeverity, ProjectAuditor
from .health import HttpProbe, RuntimeHealthService, check_loopback_port
from .integration import InfrastructureHub, InstrumentedVEIL
from .lifecycle import (
    ComponentShutdownError,
    ComponentStartupError,
    LifecycleError,
    LifecycleManager,
    LifecycleStateError,
    LifecycleStep,
)
from .observability import (
    Event,
    EventJournal,
    JsonLogFormatter,
    MetricsRegistry,
    SecretRedactionFilter,
    configure_logging,
    current_request_context,
    request_scope,
)

__all__ = [
    "ComponentState", "ErrorCode", "ErrorInfo", "HealthCheck", "HealthReport",
    "HealthStatus", "OperationResult", "RequestContext", "error_from_exception",
    "json_safe", "AuditFinding", "AuditReport", "FindingSeverity", "ProjectAuditor",
    "HttpProbe", "RuntimeHealthService", "check_loopback_port", "InfrastructureHub", "InstrumentedVEIL",
    "ComponentShutdownError", "ComponentStartupError", "LifecycleError",
    "LifecycleManager", "LifecycleStateError", "LifecycleStep", "Event", "EventJournal",
    "JsonLogFormatter", "MetricsRegistry", "SecretRedactionFilter", "configure_logging",
    "current_request_context", "request_scope",
]
