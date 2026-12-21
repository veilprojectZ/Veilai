# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""Shared, dependency-free contracts used by VEIL infrastructure services.

The module deliberately does not import the application API, model manager,
SQLite layer, or model runtime.  It is a low-level contract module and can be
imported by every layer without creating circular imports.
"""
from __future__ import annotations

import json
import math
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TypeAlias

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def utc_timestamp() -> str:
    """Return an RFC 3339 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ComponentState(str, Enum):
    """Lifecycle state shared by runtime components."""

    NEW = "new"
    STARTING = "starting"
    READY = "ready"
    DEGRADED = "degraded"
    STOPPING = "stopping"
    STOPPED = "stopped"
    FAILED = "failed"


class HealthStatus(str, Enum):
    """Normalized outcome of a health check."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class ErrorCode(str, Enum):
    """Stable error identifiers suitable for logs and SDK responses."""

    UNKNOWN = "VEIL-0000"
    CONFIGURATION = "VEIL-1000"
    CONFIGURATION_MISSING = "VEIL-1001"
    CONFIGURATION_INVALID = "VEIL-1002"
    FILE_NOT_FOUND = "VEIL-2000"
    FILE_INVALID = "VEIL-2001"
    MODEL_MISSING = "VEIL-2100"
    MODEL_INVALID = "VEIL-2101"
    SERVER_NOT_FOUND = "VEIL-2200"
    SERVER_START_FAILED = "VEIL-2201"
    SERVER_NOT_READY = "VEIL-2202"
    SERVER_CONFLICT = "VEIL-2203"
    CONNECTION = "VEIL-3000"
    REQUEST_INVALID = "VEIL-3001"
    RESPONSE_INVALID = "VEIL-3002"
    TIMEOUT = "VEIL-3003"
    DATABASE = "VEIL-4000"
    DATABASE_SCHEMA = "VEIL-4001"
    MEMORY = "VEIL-4100"
    LIFECYCLE = "VEIL-5000"
    COMPONENT_START = "VEIL-5001"
    COMPONENT_STOP = "VEIL-5002"
    DIAGNOSTIC = "VEIL-6000"
    INTERNAL = "VEIL-9000"


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Correlation data propagated through a single VEIL operation."""

    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    session_id: str | None = None
    user_id: str | None = None
    source: str = "sdk"
    started_at: float = field(default_factory=time.monotonic)
    attributes: Mapping[str, JsonValue] = field(default_factory=dict)

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def with_session(self, session_id: str | None) -> "RequestContext":
        return RequestContext(
            request_id=self.request_id,
            session_id=session_id,
            user_id=self.user_id,
            source=self.source,
            started_at=self.started_at,
            attributes=dict(self.attributes),
        )

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "source": self.source,
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "attributes": json_safe(dict(self.attributes)),
        }


@dataclass(frozen=True, slots=True)
class ErrorInfo:
    """Structured error description that does not expose tracebacks by default."""

    code: ErrorCode
    message: str
    category: str = "general"
    retryable: bool = False
    details: Mapping[str, JsonValue] = field(default_factory=dict)
    exception_type: str | None = None
    timestamp: str = field(default_factory=utc_timestamp)
    traceback_text: str | None = None

    def to_dict(self, *, include_traceback: bool = False) -> dict[str, JsonValue]:
        data: dict[str, JsonValue] = {
            "code": self.code.value,
            "message": self.message,
            "category": self.category,
            "retryable": self.retryable,
            "details": json_safe(dict(self.details)),
            "exception_type": self.exception_type,
            "timestamp": self.timestamp,
        }
        if include_traceback and self.traceback_text:
            data["traceback"] = self.traceback_text
        return data


@dataclass(frozen=True, slots=True)
class OperationResult:
    """Consistent result envelope for diagnostics and maintenance operations."""

    ok: bool
    data: Mapping[str, Any] = field(default_factory=dict)
    error: ErrorInfo | None = None
    warnings: tuple[str, ...] = ()
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    duration_seconds: float = 0.0

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("A successful result cannot contain an error.")
        if not self.ok and self.error is None:
            raise ValueError("A failed result must contain an ErrorInfo.")
        if self.duration_seconds < 0:
            raise ValueError("duration_seconds cannot be negative.")

    @classmethod
    def success(
        cls,
        data: Mapping[str, Any] | None = None,
        *,
        warnings: tuple[str, ...] = (),
        request_id: str | None = None,
        duration_seconds: float = 0.0,
    ) -> "OperationResult":
        return cls(
            ok=True,
            data=dict(data or {}),
            warnings=tuple(warnings),
            request_id=request_id or uuid.uuid4().hex,
            duration_seconds=duration_seconds,
        )

    @classmethod
    def failure(
        cls,
        error: ErrorInfo,
        *,
        request_id: str | None = None,
        duration_seconds: float = 0.0,
        warnings: tuple[str, ...] = (),
    ) -> "OperationResult":
        return cls(
            ok=False,
            error=error,
            request_id=request_id or uuid.uuid4().hex,
            duration_seconds=duration_seconds,
            warnings=tuple(warnings),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "data": json_safe(dict(self.data)),
            "error": self.error.to_dict() if self.error else None,
            "warnings": list(self.warnings),
            "request_id": self.request_id,
            "duration_seconds": round(self.duration_seconds, 6),
        }


@dataclass(frozen=True, slots=True)
class HealthCheck:
    """One named health observation."""

    name: str
    status: HealthStatus
    message: str
    duration_seconds: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)
    checked_at: str = field(default_factory=utc_timestamp)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Health check name cannot be empty.")
        if self.duration_seconds < 0:
            raise ValueError("Health-check duration cannot be negative.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "duration_seconds": round(self.duration_seconds, 6),
            "details": json_safe(dict(self.details)),
            "checked_at": self.checked_at,
        }


@dataclass(frozen=True, slots=True)
class HealthReport:
    """Aggregate health state for the complete VEIL installation."""

    status: HealthStatus
    checks: tuple[HealthCheck, ...]
    generated_at: str = field(default_factory=utc_timestamp)
    version: str = "unknown"
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @classmethod
    def from_checks(
        cls,
        checks: list[HealthCheck] | tuple[HealthCheck, ...],
        *,
        version: str = "unknown",
        request_id: str | None = None,
    ) -> "HealthReport":
        values = tuple(checks)
        statuses = {item.status for item in values}
        if not values or HealthStatus.UNHEALTHY in statuses:
            status = HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses or HealthStatus.UNKNOWN in statuses:
            status = HealthStatus.DEGRADED
        else:
            status = HealthStatus.HEALTHY
        return cls(
            status=status,
            checks=values,
            version=version,
            request_id=request_id or uuid.uuid4().hex,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "version": self.version,
            "generated_at": self.generated_at,
            "request_id": self.request_id,
            "checks": [item.to_dict() for item in self.checks],
            "summary": {
                state.value: sum(item.status == state for item in self.checks)
                for state in HealthStatus
            },
        }


def utc_timestamp() -> str:
    """Return an RFC 3339 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def json_safe(value: Any, *, max_depth: int = 12) -> JsonValue:
    """Convert common Python values into bounded JSON-compatible data."""

    def convert(item: Any, depth: int) -> JsonValue:
        if depth > max_depth:
            return "<max-depth>"
        if item is None or isinstance(item, (str, bool, int)):
            return item
        if isinstance(item, float):
            return item if math.isfinite(item) else str(item)
        if isinstance(item, Enum):
            return str(item.value)
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, Mapping):
            return {
                str(key): convert(child, depth + 1)
                for key, child in list(item.items())[:500]
            }
        if isinstance(item, (list, tuple, set, frozenset)):
            return [convert(child, depth + 1) for child in list(item)[:500]]
        if hasattr(item, "to_dict") and callable(item.to_dict):
            try:
                return convert(item.to_dict(), depth + 1)
            except Exception:
                return repr(item)[:500]
        return repr(item)[:500]

    return convert(value, 0)


def error_from_exception(
    exc: BaseException,
    *,
    code: ErrorCode = ErrorCode.UNKNOWN,
    category: str = "general",
    retryable: bool = False,
    details: Mapping[str, JsonValue] | None = None,
    include_traceback: bool = False,
) -> ErrorInfo:
    """Normalize an exception without requiring it to inherit VEIL's errors."""

    trace = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return ErrorInfo(
        code=code,
        message=str(exc) or type(exc).__name__,
        category=category,
        retryable=retryable,
        details=dict(details or {}),
        exception_type=type(exc).__name__,
        traceback_text="".join(trace) if include_traceback else None,
    )


def ensure_json_serializable(value: Any) -> str:
    """Serialize arbitrary diagnostic data using the shared safe converter."""

    return json.dumps(json_safe(value), ensure_ascii=False, sort_keys=True)
