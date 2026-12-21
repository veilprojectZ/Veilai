# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""Transactional lifecycle coordination with reverse-order cleanup."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .contracts import ComponentState, ErrorCode, ErrorInfo, OperationResult, utc_timestamp
from .observability import EventJournal


class LifecycleError(RuntimeError):
    """Base error raised by the infrastructure lifecycle coordinator."""


class LifecycleStateError(LifecycleError):
    """Raised when a state transition is not valid."""


class ComponentStartupError(LifecycleError):
    """Raised when a component fails to start."""


class ComponentShutdownError(LifecycleError):
    """Raised when one or more components fail to shut down."""


@dataclass(slots=True)
class LifecycleStep:
    """A named start/stop pair participating in one transaction."""

    name: str
    start: Callable[[], Any]
    stop: Callable[[], Any]
    critical: bool = True
    started: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    started_at: float | None = None
    stopped_at: float | None = None

    @classmethod
    def from_component(
        cls,
        name: str,
        component: Any,
        *,
        start_method: str = "start",
        stop_method: str | None = None,
        critical: bool = True,
    ) -> "LifecycleStep":
        starter = getattr(component, start_method, None)
        if not callable(starter):
            raise TypeError(f"Component {name!r} has no callable {start_method!r} method.")
        stop_name = stop_method or ("stop" if callable(getattr(component, "stop", None)) else "close")
        stopper = getattr(component, stop_name, None)
        if not callable(stopper):
            raise TypeError(f"Component {name!r} has no callable cleanup method.")
        return cls(name=name, start=starter, stop=stopper, critical=critical)

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "critical": self.critical,
            "started": self.started,
            "started_at": self.started_at,
            "stopped_at": self.stopped_at,
            "metadata": dict(self.metadata),
        }


class LifecycleManager:
    """Starts a sequence of resources and rolls back partial startup safely.

    Start callbacks run in registration order.  Stop callbacks run in reverse
    order, matching normal resource dependency rules (consumer before provider).
    A failed critical step aborts startup and rolls back every started step.
    A failed optional step is recorded and startup continues.
    """

    def __init__(
        self,
        *,
        name: str = "veil-runtime",
        events: EventJournal | None = None,
    ) -> None:
        self.name = name
        self.events = events or EventJournal(256)
        self._steps: list[LifecycleStep] = []
        self._state = ComponentState.NEW
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._last_error: str | None = None
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._optional_failures: list[dict[str, str]] = []

    @property
    def state(self) -> ComponentState:
        with self._lock:
            return self._state

    @property
    def is_ready(self) -> bool:
        return self.state == ComponentState.READY

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def register(self, step: LifecycleStep) -> None:
        if not step.name.strip():
            raise ValueError("Lifecycle step name cannot be empty.")
        with self._lock:
            if self._state not in {ComponentState.NEW, ComponentState.STOPPED}:
                raise LifecycleStateError(
                    f"Cannot register components while lifecycle is {self._state.value}."
                )
            if any(existing.name == step.name for existing in self._steps):
                raise ValueError(f"Lifecycle component already registered: {step.name}")
            self._steps.append(step)

    def register_component(
        self,
        name: str,
        component: Any,
        *,
        start_method: str = "start",
        stop_method: str | None = None,
        critical: bool = True,
    ) -> None:
        self.register(
            LifecycleStep.from_component(
                name,
                component,
                start_method=start_method,
                stop_method=stop_method,
                critical=critical,
            )
        )

    def start(self) -> OperationResult:
        with self._condition:
            if self._state == ComponentState.READY:
                return OperationResult.success({"state": self._state.value, "already_started": True})
            if self._state in {ComponentState.STARTING, ComponentState.STOPPING}:
                raise LifecycleStateError(f"Lifecycle is busy: {self._state.value}.")
            if self._state == ComponentState.FAILED:
                raise LifecycleStateError("Failed lifecycle must be reset before restart.")
            self._state = ComponentState.STARTING
            self._last_error = None
            self._optional_failures.clear()
            self._condition.notify_all()
        self.events.emit("lifecycle.start", component=self.name, message="Startup transaction started")

        started_this_round: list[LifecycleStep] = []
        for step in self._steps:
            try:
                step.start()
                step.started = True
                step.started_at = time.monotonic()
                step.stopped_at = None
                started_this_round.append(step)
                self.events.emit(
                    "component.started",
                    component=step.name,
                    message="Component started",
                    data={"critical": step.critical},
                )
            except Exception as exc:
                self.events.emit(
                    "component.start_failed",
                    component=step.name,
                    level="ERROR",
                    message=str(exc),
                    data={"critical": step.critical, "exception": type(exc).__name__},
                )
                if step.critical:
                    # A start callback can fail after allocating resources.
                    # Include the failing step itself in rollback so its stop
                    # callback gets a chance to release partial allocations.
                    self._rollback([*started_this_round, step])
                    with self._condition:
                        self._state = ComponentState.FAILED
                        self._last_error = f"{step.name}: {exc}"
                        self._condition.notify_all()
                    raise ComponentStartupError(
                        f"Critical component {step.name!r} failed to start: {exc}"
                    ) from exc
                try:
                    step.stop()
                except Exception as cleanup_exc:
                    self._optional_failures.append({
                        "component": step.name,
                        "error": str(exc),
                        "cleanup_error": str(cleanup_exc),
                    })
                else:
                    self._optional_failures.append({"component": step.name, "error": str(exc)})

        with self._condition:
            self._state = ComponentState.READY
            self._started_at = time.monotonic()
            self._condition.notify_all()
        self.events.emit("lifecycle.ready", component=self.name, message="Startup transaction committed")
        return OperationResult.success(
            {
                "state": ComponentState.READY.value,
                "started_components": [step.name for step in started_this_round],
                "optional_failures": list(self._optional_failures),
            }
        )

    def _rollback(self, started_steps: Iterable[LifecycleStep]) -> list[str]:
        errors: list[str] = []
        for step in reversed(list(started_steps)):
            try:
                step.stop()
                step.started = False
                step.stopped_at = time.monotonic()
                self.events.emit("component.rolled_back", component=step.name, message="Startup rollback completed")
            except Exception as exc:
                errors.append(f"{step.name}: {exc}")
                self.events.emit(
                    "component.rollback_failed",
                    component=step.name,
                    level="ERROR",
                    message=str(exc),
                )
        return errors

    def stop(self, *, raise_on_error: bool = True) -> OperationResult:
        with self._condition:
            if self._state in {ComponentState.NEW, ComponentState.STOPPED}:
                self._state = ComponentState.STOPPED
                self._condition.notify_all()
                return OperationResult.success({"state": ComponentState.STOPPED.value, "already_stopped": True})
            if self._state == ComponentState.STOPPING:
                return OperationResult.success({"state": ComponentState.STOPPING.value, "already_stopping": True})
            if self._state == ComponentState.STARTING:
                raise LifecycleStateError("Cannot stop while startup is still running.")
            self._state = ComponentState.STOPPING
            self._condition.notify_all()

        failures: list[str] = []
        self.events.emit("lifecycle.stop", component=self.name, message="Shutdown started")
        for step in reversed(self._steps):
            if not step.started:
                continue
            try:
                step.stop()
                step.started = False
                step.stopped_at = time.monotonic()
                self.events.emit("component.stopped", component=step.name, message="Component stopped")
            except Exception as exc:
                failures.append(f"{step.name}: {exc}")
                self.events.emit(
                    "component.stop_failed",
                    component=step.name,
                    level="ERROR",
                    message=str(exc),
                )

        with self._condition:
            self._state = ComponentState.FAILED if failures else ComponentState.STOPPED
            self._stopped_at = time.monotonic()
            self._last_error = "; ".join(failures) if failures else None
            self._condition.notify_all()
        if failures and raise_on_error:
            raise ComponentShutdownError("One or more components failed to stop: " + "; ".join(failures))
        return OperationResult.success(
            {"state": self._state.value, "failures": failures},
            warnings=tuple(failures),
        )

    def wait_for_state(self, state: ComponentState, timeout: float | None = None) -> bool:
        if timeout is not None and timeout < 0:
            raise ValueError("timeout cannot be negative.")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while self._state != state:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def reset(self) -> None:
        with self._lock:
            if self._state not in {ComponentState.FAILED, ComponentState.STOPPED, ComponentState.NEW}:
                raise LifecycleStateError("Only a stopped or failed lifecycle can be reset.")
            if any(step.started for step in self._steps):
                raise LifecycleStateError("Cannot reset while registered components remain started.")
            self._state = ComponentState.NEW
            self._last_error = None
            self._started_at = None
            self._stopped_at = None
            self._optional_failures.clear()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "last_error": self._last_error,
                "started_at_monotonic": self._started_at,
                "stopped_at_monotonic": self._stopped_at,
                "optional_failures": list(self._optional_failures),
                "components": [step.snapshot() for step in self._steps],
                "generated_at": utc_timestamp(),
            }

    def close(self) -> None:
        self.stop(raise_on_error=False)

    def __enter__(self) -> "LifecycleManager":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop(raise_on_error=exc is None)
