# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""Structured observability for VEIL: logs, request context, events and metrics."""
from __future__ import annotations

import contextvars
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from .contracts import RequestContext, json_safe, utc_timestamp

_current_request: contextvars.ContextVar[RequestContext | None] = contextvars.ContextVar(
    "veil_request_context", default=None
)


@dataclass(frozen=True, slots=True)
class Event:
    """A structured operational event stored in the in-memory journal."""

    name: str
    component: str
    level: str = "INFO"
    message: str = ""
    timestamp: str = field(default_factory=utc_timestamp)
    request_id: str | None = None
    data: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "component": self.component,
            "level": self.level,
            "message": self.message,
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "data": json_safe(dict(self.data)),
        }


class EventJournal:
    """Thread-safe bounded event journal; it is diagnostic, not persistence."""

    def __init__(self, capacity: int = 1000) -> None:
        if capacity < 1:
            raise ValueError("Event journal capacity must be positive.")
        self._events: deque[Event] = deque(maxlen=capacity)
        self._lock = threading.RLock()

    def append(self, event: Event) -> None:
        with self._lock:
            self._events.append(event)

    def emit(
        self,
        name: str,
        *,
        component: str = "runtime",
        level: str = "INFO",
        message: str = "",
        data: Mapping[str, Any] | None = None,
    ) -> Event:
        context = current_request_context()
        event = Event(
            name=name,
            component=component,
            level=level.upper(),
            message=message,
            request_id=context.request_id if context else None,
            data=dict(data or {}),
        )
        self.append(event)
        return event

    def snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            values = list(self._events)
        if limit is not None:
            if limit < 0:
                raise ValueError("limit cannot be negative.")
            values = values[-limit:] if limit else []
        return [item.to_dict() for item in values]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


@dataclass(frozen=True, slots=True)
class MetricSample:
    name: str
    kind: str
    value: float
    labels: Mapping[str, str] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "value": self.value,
            "labels": dict(self.labels),
            "timestamp": self.timestamp,
        }


class MetricsRegistry:
    """Small bounded metrics registry with counters, gauges and distributions."""

    def __init__(self, sample_capacity: int = 10000) -> None:
        if sample_capacity < 1:
            raise ValueError("sample_capacity must be positive.")
        self._capacity = sample_capacity
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._observations: dict[
            tuple[str, tuple[tuple[str, str], ...]], deque[float]
        ] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _key(name: str, labels: Mapping[str, Any] | None) -> tuple[str, tuple[tuple[str, str], ...]]:
        normalized_name = name.strip()
        if not normalized_name:
            raise ValueError("Metric name cannot be empty.")
        normalized_labels = tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))
        if len(normalized_labels) > 16:
            raise ValueError("A metric can have at most 16 labels.")
        return normalized_name, normalized_labels

    @staticmethod
    def _finite(value: float) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Metric values must be finite numbers.")
        return number

    def increment(
        self,
        name: str,
        amount: float = 1.0,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> float:
        amount = self._finite(amount)
        if amount < 0:
            raise ValueError("Counters cannot be decremented.")
        key = self._key(name, labels)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + amount
            return self._counters[key]

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> float:
        number = self._finite(value)
        key = self._key(name, labels)
        with self._lock:
            self._gauges[key] = number
        return number

    def observe(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> None:
        number = self._finite(value)
        if number < 0:
            raise ValueError("Duration/observation values cannot be negative.")
        key = self._key(name, labels)
        with self._lock:
            values = self._observations.get(key)
            if values is None:
                values = deque(maxlen=self._capacity)
                self._observations[key] = values
            values.append(number)

    @contextmanager
    def measure(
        self,
        name: str,
        *,
        labels: Mapping[str, Any] | None = None,
    ) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - started, labels=labels)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            observations = {key: list(value) for key, value in self._observations.items()}
        return {
            "counters": [self._entry(key, value) for key, value in counters.items()],
            "gauges": [self._entry(key, value) for key, value in gauges.items()],
            "observations": [
                {
                    **self._entry(key, float(len(values))),
                    "count": len(values),
                    "min": min(values) if values else None,
                    "max": max(values) if values else None,
                    "mean": sum(values) / len(values) if values else None,
                    "last": values[-1] if values else None,
                }
                for key, values in observations.items()
            ],
        }

    @staticmethod
    def _entry(key: tuple[str, tuple[tuple[str, str], ...]], value: float) -> dict[str, Any]:
        return {
            "name": key[0],
            "value": value,
            "labels": dict(key[1]),
        }

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._observations.clear()


class JsonLogFormatter(logging.Formatter):
    """Format a standard LogRecord as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        context = current_request_context()
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "thread": record.threadName,
        }
        if context is not None:
            payload["request_id"] = context.request_id
            if context.session_id:
                payload["session_id"] = context.session_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        extra = getattr(record, "veil_data", None)
        if isinstance(extra, Mapping):
            payload["data"] = json_safe(dict(extra))
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class SecretRedactionFilter(logging.Filter):
    """Redact obvious credential patterns before records reach a handler."""

    _patterns = (
        re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._~+/-]+=*"),
        re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;]+"),
        re.compile(r"(?i)(password\s*[:=]\s*)[^\s,;]+"),
        re.compile(r"(?i)(token\s*[:=]\s*)[^\s,;]+"),
    )

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
            for pattern in self._patterns:
                message = pattern.sub(r"\1[REDACTED]", message)
            record.msg = message
            record.args = ()
            return True
        except Exception:
            record.msg = "[VEIL log message redaction failed]"
            record.args = ()
            return True


@contextmanager
def request_scope(context: RequestContext | None = None, **kwargs: Any) -> Iterator[RequestContext]:
    """Bind a request context for logs and nested operations."""

    value = context or RequestContext(**kwargs)
    token = _current_request.set(value)
    try:
        yield value
    finally:
        _current_request.reset(token)


def current_request_context() -> RequestContext | None:
    return _current_request.get()


def get_logger(name: str, *, component: str | None = None) -> logging.LoggerAdapter:
    logger = logging.getLogger(name)
    return logging.LoggerAdapter(logger, {"component": component or name})


def configure_logging(
    log_dir: str | Path,
    *,
    level: int | str = logging.INFO,
    filename: str = "veil.jsonl",
    console: bool = False,
) -> logging.Logger:
    """Configure the VEIL root logger without duplicating handlers."""

    directory = Path(log_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    logger = logging.getLogger("veilai")
    logger.setLevel(level)
    logger.propagate = False
    resolved = str(path.resolve())
    has_file = any(
        isinstance(handler, logging.FileHandler)
        and str(Path(handler.baseFilename).resolve()) == resolved
        for handler in logger.handlers
    )
    if not has_file:
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(JsonLogFormatter())
        handler.addFilter(SecretRedactionFilter())
        logger.addHandler(handler)
    if console and not any(getattr(h, "_veil_console", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(SecretRedactionFilter())
        setattr(handler, "_veil_console", True)
        logger.addHandler(handler)
    return logger


def emit_metric(
    registry: MetricsRegistry,
    name: str,
    *,
    amount: float = 1.0,
    labels: Mapping[str, Any] | None = None,
) -> None:
    """Small adapter used by call sites that only need a counter."""

    registry.increment(name, amount, labels=labels)
