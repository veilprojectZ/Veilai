"""
========================================================
                    VEIL AI SDK
              Public Python Package API
========================================================

Main package entry point.

Provides access to:
    - VEIL API
    - Configuration
    - Conversation Memory
    - Prompt Management
    - Response Processing
    - Reasoning Engine
    - Safety Engine
    - Token Utilities

Version: 0.1.0
"""

# ======================================================
# CORE API
# ======================================================

from .api import (
    VEIL,
    VEILError,
    VEILNotStartedError,
    VEILStartupError,
)


# ======================================================
# CONFIGURATION
# ======================================================

from .config import (
    AppConfig,
    ModelConfig,
    ServerConfig,
    StorageConfig,
)


# ======================================================
# MEMORY
# ======================================================

from .memory.manager import (
    ConversationResponse,
)


# ======================================================
# PROMPT MANAGEMENT
# ======================================================

from .core.prompts import (
    PromptConfig,
    PromptManager,
    PromptTemplate,
    PromptError,
    InvalidPromptError,
)


# ======================================================
# RESPONSE ENGINE
# ======================================================

from .core.response import (
    VEILResponse,
    TokenUsage,
    StreamChunk,
    ResponseBuilder,
    ResponseFormatter,
    ResponseError,
    InvalidResponseError,
)


# ======================================================
# REASONING ENGINE
# ======================================================

from .core.reasoning import (
    ReasoningEngine,
    TaskClassifier,
    TaskPlanner,
    TaskPlan,
    TaskType,
    TaskStatus,
    CoreResult,
    ReasoningError,
)


# ======================================================
# SAFETY ENGINE
# ======================================================

from .core.safety import (
    SafetyEngine,
    SafetyRule,
    SafetyResult,
    SafetyAction,
    SafetyError,
    RiskLevel,
)


# ======================================================
# TOKEN UTILITIES
# ======================================================

from .core.token_utils import (
    TokenEstimator,
    TokenEstimate,
    ContextManager,
    ContextBudget,
    TokenError,
)


# ======================================================
# PACKAGE INFORMATION
# ======================================================

__version__ = "0.1.0"

__author__ = "VEIL AI Development Team"

__license__ = "MIT"


# ======================================================
# PUBLIC SDK EXPORTS
# ======================================================

__all__ = [

    # API
    "VEIL",
    "VEILError",
    "VEILNotStartedError",
    "VEILStartupError",

    # Configuration
    "AppConfig",
    "ModelConfig",
    "ServerConfig",
    "StorageConfig",

    # Memory
    "ConversationResponse",

    # Prompts
    "PromptConfig",
    "PromptManager",
    "PromptTemplate",
    "PromptError",
    "InvalidPromptError",

    # Responses
    "VEILResponse",
    "TokenUsage",
    "StreamChunk",
    "ResponseBuilder",
    "ResponseFormatter",
    "ResponseError",
    "InvalidResponseError",

    # Reasoning
    "ReasoningEngine",
    "TaskClassifier",
    "TaskPlanner",
    "TaskPlan",
    "TaskType",
    "TaskStatus",
    "CoreResult",
    "ReasoningError",

    # Safety
    "SafetyEngine",
    "SafetyRule",
    "SafetyResult",
    "SafetyAction",
    "SafetyError",
    "RiskLevel",

    # Token Utilities
    "TokenEstimator",
    "TokenEstimate",
    "ContextManager",
    "ContextBudget",
    "TokenError",

    # Metadata
    "__version__",
    "__author__",
    "__license__",
]

# VEIL_INFRASTRUCTURE_EXPORTS_V021
from .infrastructure import (
    InfrastructureHub, InstrumentedVEIL, LifecycleManager, LifecycleStep,
    ProjectAuditor, RuntimeHealthService, MetricsRegistry,
    EventJournal, RequestContext, OperationResult, HealthReport,
)
__all__.extend([
    'InfrastructureHub', 'InstrumentedVEIL', 'LifecycleManager', 'LifecycleStep',
    'ProjectAuditor', 'RuntimeHealthService', 'MetricsRegistry',
    'EventJournal', 'RequestContext', 'OperationResult', 'HealthReport',
])
