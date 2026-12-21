# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""High-level adapter that connects the new infrastructure services to VEIL."""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from .contracts import OperationResult, RequestContext
from .diagnostics import ProjectAuditor
from .health import RuntimeHealthService
from .lifecycle import LifecycleManager, LifecycleStep
from .observability import EventJournal, MetricsRegistry, configure_logging, request_scope


class InfrastructureHub:
    """A single entry point for diagnostics, health and observability.

    The hub is intentionally an adapter: it does not take ownership of an
    existing VEIL instance, model manager, database, or inference process.
    Closing the hub therefore never shuts down the user's model server.
    """

    def __init__(
        self,
        *,
        config: Any,
        model_manager: Any | None = None,
        engine: Any | None = None,
        memory: Any | None = None,
        project_root: str | Path | None = None,
        version: str = "unknown",
        logger: logging.Logger | None = None,
    ) -> None:
        self.config = config
        self.model_manager = model_manager
        self.engine = engine
        self.memory = memory
        self.project_root = Path(project_root).expanduser().resolve() if project_root else None
        self.version = version
        self.events = EventJournal(capacity=2000)
        self.metrics = MetricsRegistry(sample_capacity=5000)
        self.logger = logger or logging.getLogger("veilai.infrastructure")
        self.health = RuntimeHealthService(
            config,
            model_manager=model_manager,
            engine=engine,
            memory=memory,
            version=version,
        )
        self.auditor = ProjectAuditor(self.project_root) if self.project_root else None
        self._closed = False

    @classmethod
    def from_veil(cls, veil: Any, *, project_root: str | Path | None = None) -> "InfrastructureHub":
        """Attach to an initialized VEIL SDK object without changing its state."""

        config = getattr(veil, "config", None)
        if config is None:
            raise ValueError("The supplied object does not expose VEIL configuration.")
        package = type(veil).__module__.split(".", 1)[0]
        version = "unknown"
        try:
            import importlib
            version = str(getattr(importlib.import_module(package), "__version__", "unknown"))
        except Exception as exc:
            logging.getLogger("veilai.infrastructure").debug(
                "Could not resolve VEIL package version: %s",
                exc,
                exc_info=True,
            )
        return cls(
            config=config,
            model_manager=getattr(veil, "_model_manager", None),
            engine=getattr(veil, "_engine", None),
            memory=getattr(veil, "_memory", None),
            project_root=project_root,
            version=version,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    def configure_logs(self, *, console: bool = False) -> logging.Logger:
        if self._closed:
            raise RuntimeError("InfrastructureHub is closed.")
        storage = getattr(self.config, "storage", None)
        log_dir = getattr(storage, "log_dir", Path.home() / ".veil" / "logs")
        configured = configure_logging(log_dir, console=console)
        self.logger = configured.getChild("infrastructure")
        self.events.emit("logging.configured", component="infrastructure", data={"log_dir": str(log_dir)})
        return configured

    @contextmanager
    def operation(
        self,
        name: str,
        *,
        session_id: str | None = None,
        source: str = "sdk",
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[RequestContext]:
        """Create a trace context and record operation duration/failure."""

        if self._closed:
            raise RuntimeError("InfrastructureHub is closed.")
        context = RequestContext(
            session_id=session_id,
            source=source,
            attributes=dict(attributes or {}),
        )
        started = time.perf_counter()
        self.metrics.increment("veil.operations.started", labels={"operation": name})
        with request_scope(context):
            try:
                self.events.emit("operation.started", component="infrastructure", data={"operation": name})
                yield context
            except Exception as exc:
                self.metrics.increment("veil.operations.failed", labels={"operation": name})
                self.events.emit(
                    "operation.failed",
                    component="infrastructure",
                    level="ERROR",
                    message=str(exc),
                    data={"operation": name, "exception": type(exc).__name__},
                )
                raise
            else:
                self.metrics.increment("veil.operations.succeeded", labels={"operation": name})
                self.events.emit("operation.succeeded", component="infrastructure", data={"operation": name})
            finally:
                elapsed = time.perf_counter() - started
                self.metrics.observe("veil.operations.duration_seconds", elapsed, labels={"operation": name})

    def health_report(self, *, require_server: bool = True) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("InfrastructureHub is closed.")
        with self.metrics.measure("veil.health.duration_seconds"):
            report = self.health.run(require_server=require_server)
        self.metrics.increment("veil.health.checks", labels={"status": report.status.value})
        self.events.emit(
            "health.reported",
            component="infrastructure",
            data={"status": report.status.value, "checks": len(report.checks)},
        )
        return report.to_dict()

    def project_report(self, *, runtime_tests: bool = False) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("InfrastructureHub is closed.")
        if self.auditor is None:
            raise RuntimeError("No project_root was provided to InfrastructureHub.")
        report = self.auditor.scan()
        output = {"static_audit": report.to_dict(), "environment": self.auditor.environment_report()}
        if runtime_tests:
            output["runtime_import"] = self.auditor.runtime_import_test().to_dict()
            output["sdk_initialization"] = self.auditor.sdk_initialization_test().to_dict()
        self.metrics.increment("veil.project_audits", labels={"status": "pass" if report.passed else "fail"})
        return output

    def metrics_snapshot(self) -> dict[str, Any]:
        return self.metrics.snapshot()

    def events_snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:
        return self.events.snapshot(limit=limit)

    def close(self) -> None:
        """Close only hub-owned in-memory services; never stops VEIL components."""

        if self._closed:
            return
        self._closed = True
        self.events.emit("infrastructure.closed", component="infrastructure")

    def __enter__(self) -> "InfrastructureHub":
        if self._closed:
            raise RuntimeError("InfrastructureHub is closed.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class InstrumentedVEIL:
    """Opt-in proxy that records chat/stream operations without editing VEIL.

    The proxy delegates every unwrapped attribute to the original SDK object.
    It owns only the InfrastructureHub it creates itself.  The underlying
    VEIL instance is not closed unless ``close_underlying=True`` is requested.
    """

    def __init__(
        self,
        veil: Any,
        *,
        hub: InfrastructureHub | None = None,
        project_root: str | Path | None = None,
        close_underlying: bool = False,
    ) -> None:
        self._veil = veil
        self._owns_hub = hub is None
        self.hub = hub or InfrastructureHub.from_veil(veil, project_root=project_root)
        self._close_underlying = bool(close_underlying)
        self._closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._veil, name)

    def _session_id(self) -> str | None:
        memory = getattr(self._veil, "_memory", None)
        return getattr(memory, "active_session_id", None) if memory is not None else None

    def _invoke(self, operation: str, method_name: str, *args: Any, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("InstrumentedVEIL is closed.")
        method = getattr(self._veil, method_name)
        with self.hub.operation(operation, session_id=self._session_id(), source="instrumented_sdk"):
            return method(*args, **kwargs)

    def chat(self, prompt: str, *args: Any, **kwargs: Any) -> Any:
        return self._invoke("chat", "chat", prompt, *args, **kwargs)

    def ask(self, question: str, *args: Any, **kwargs: Any) -> Any:
        return self._invoke("ask", "ask", question, *args, **kwargs)

    def stream(self, prompt: str, *args: Any, **kwargs: Any):
        if self._closed:
            raise RuntimeError("InstrumentedVEIL is closed.")
        method = getattr(self._veil, "stream")
        with self.hub.operation("stream", session_id=self._session_id(), source="instrumented_sdk"):
            yield from method(prompt, *args, **kwargs)

    def ask_stream(self, question: str, *args: Any, **kwargs: Any):
        if self._closed:
            raise RuntimeError("InstrumentedVEIL is closed.")
        method = getattr(self._veil, "ask_stream")
        with self.hub.operation("ask_stream", session_id=self._session_id(), source="instrumented_sdk"):
            yield from method(question, *args, **kwargs)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._close_underlying:
            close = getattr(self._veil, "close", None)
            if callable(close):
                close()
        if self._owns_hub:
            self.hub.close()

    def __enter__(self) -> "InstrumentedVEIL":
        if self._closed:
            raise RuntimeError("InstrumentedVEIL is closed.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
