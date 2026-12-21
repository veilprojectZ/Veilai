# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""Runtime health probes for model files, llama-server and VEIL components."""
from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .contracts import HealthCheck, HealthReport, HealthStatus


class ProbeError(RuntimeError):
    """Raised only for invalid probe configuration, not a failed health check."""


class HttpProbe:
    """Minimal HTTP probe using Python's standard library."""

    def __init__(self, *, timeout: float = 1.5, max_response_bytes: int = 1_000_000) -> None:
        if timeout <= 0:
            raise ValueError("HTTP probe timeout must be positive.")
        if max_response_bytes < 1:
            raise ValueError("max_response_bytes must be positive.")
        self.timeout = float(timeout)
        self.max_response_bytes = int(max_response_bytes)

    def request(self, url: str, *, method: str = "GET") -> tuple[int, dict[str, str], bytes]:
        request = Request(url, method=method, headers={"User-Agent": "VEIL-Health/1.0"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read(self.max_response_bytes + 1)
                if len(body) > self.max_response_bytes:
                    raise ProbeError(f"Response from {url} exceeded the configured size limit.")
                return int(response.status), dict(response.headers.items()), body
        except HTTPError as exc:
            body = exc.read(self.max_response_bytes + 1)
            return int(exc.code), dict(exc.headers.items()), body[: self.max_response_bytes]

    def json(self, url: str) -> tuple[int, Any]:
        status, _, body = self.request(url)
        try:
            payload = json.loads(body.decode("utf-8")) if body else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None
        return status, payload

    def check(self, url: str) -> HealthCheck:
        started = time.perf_counter()
        try:
            status, headers, body = self.request(url)
            elapsed = time.perf_counter() - started
            healthy = 200 <= status < 300
            return HealthCheck(
                name="http",
                status=HealthStatus.HEALTHY if healthy else HealthStatus.UNHEALTHY,
                message=f"HTTP {status}" if healthy else f"Endpoint returned HTTP {status}",
                duration_seconds=elapsed,
                details={
                    "url": url,
                    "status_code": status,
                    "content_type": headers.get("Content-Type", ""),
                    "response_bytes": len(body),
                },
            )
        except (URLError, OSError, TimeoutError, ProbeError) as exc:
            return HealthCheck(
                name="http",
                status=HealthStatus.UNHEALTHY,
                message=f"Endpoint is unreachable: {exc}",
                duration_seconds=time.perf_counter() - started,
                details={"url": url, "exception": type(exc).__name__},
            )


class RuntimeHealthService:
    """Collect a consistent health report without starting or stopping VEIL."""

    def __init__(
        self,
        config: Any,
        *,
        model_manager: Any | None = None,
        engine: Any | None = None,
        memory: Any | None = None,
        probe: HttpProbe | None = None,
        version: str = "unknown",
    ) -> None:
        self.config = config
        self.model_manager = model_manager
        self.engine = engine
        self.memory = memory
        self.probe = probe or HttpProbe()
        self.version = version

    def _model_check(self) -> HealthCheck:
        started = time.perf_counter()
        try:
            path = Path(self.config.model.path).expanduser()
            if not path.exists():
                return HealthCheck(
                    "model_file", HealthStatus.UNHEALTHY,
                    "Configured GGUF model does not exist.",
                    time.perf_counter() - started,
                    {"path": str(path)},
                )
            if not path.is_file():
                return HealthCheck(
                    "model_file", HealthStatus.UNHEALTHY,
                    "Configured model path is not a regular file.",
                    time.perf_counter() - started,
                    {"path": str(path)},
                )
            size = path.stat().st_size
            if path.suffix.lower() != ".gguf" or size <= 0:
                return HealthCheck(
                    "model_file", HealthStatus.UNHEALTHY,
                    "Model file is empty or does not have a .gguf extension.",
                    time.perf_counter() - started,
                    {"path": str(path), "size_bytes": size},
                )
            return HealthCheck(
                "model_file", HealthStatus.HEALTHY,
                "GGUF model file is present.",
                time.perf_counter() - started,
                {"path": str(path), "size_bytes": size},
            )
        except (OSError, AttributeError, TypeError) as exc:
            return HealthCheck(
                "model_file", HealthStatus.UNHEALTHY,
                f"Could not inspect configured model: {exc}",
                time.perf_counter() - started,
                {"exception": type(exc).__name__},
            )

    def _binary_check(self) -> HealthCheck:
        started = time.perf_counter()
        if self.model_manager is None:
            return HealthCheck(
                "llama_server_binary", HealthStatus.UNKNOWN,
                "No model manager was attached to the health service.",
                time.perf_counter() - started,
            )
        resolver = getattr(self.model_manager, "_resolve_server_binary", None)
        if not callable(resolver):
            return HealthCheck(
                "llama_server_binary", HealthStatus.UNKNOWN,
                "Model manager does not expose binary discovery.",
                time.perf_counter() - started,
            )
        try:
            binary = Path(resolver()).expanduser().resolve()
            executable = binary.is_file() and (binary.stat().st_mode & 0o111 != 0)
            return HealthCheck(
                "llama_server_binary",
                HealthStatus.HEALTHY if executable else HealthStatus.UNHEALTHY,
                "llama-server executable found." if executable else "llama-server is not executable.",
                time.perf_counter() - started,
                {"path": str(binary), "executable": executable},
            )
        except Exception as exc:
            return HealthCheck(
                "llama_server_binary", HealthStatus.UNHEALTHY,
                f"llama-server could not be located: {exc}",
                time.perf_counter() - started,
                {"exception": type(exc).__name__},
            )

    def _server_check(self) -> HealthCheck:
        started = time.perf_counter()
        try:
            url = str(self.config.server.base_url).rstrip("/") + "/health"
        except Exception as exc:
            return HealthCheck(
                "llama_server", HealthStatus.UNHEALTHY,
                f"Server URL is invalid: {exc}",
                time.perf_counter() - started,
            )
        result = self.probe.check(url)
        return HealthCheck(
            "llama_server",
            result.status,
            result.message,
            time.perf_counter() - started,
            dict(result.details),
        )

    def _component_check(self, name: str, component: Any | None) -> HealthCheck:
        started = time.perf_counter()
        if component is None:
            return HealthCheck(
                name, HealthStatus.UNKNOWN, f"{name} component is not attached.",
                time.perf_counter() - started,
            )
        try:
            closed = bool(getattr(component, "is_closed", False))
            ready_value = getattr(component, "is_ready", None)
            ready = ready_value() if callable(ready_value) else ready_value
            if ready is None:
                ready = not closed
            healthy = bool(ready) and not closed
            return HealthCheck(
                name,
                HealthStatus.HEALTHY if healthy else HealthStatus.DEGRADED,
                f"{name} is ready." if healthy else f"{name} is not ready or is closed.",
                time.perf_counter() - started,
                {"ready": bool(ready), "closed": closed},
            )
        except Exception as exc:
            return HealthCheck(
                name, HealthStatus.DEGRADED,
                f"Could not read {name} state: {exc}",
                time.perf_counter() - started,
                {"exception": type(exc).__name__},
            )

    def run(self, *, require_server: bool = True) -> HealthReport:
        """Run non-mutating checks; no process is started by this method."""

        checks = [self._model_check(), self._binary_check()]
        server = self._server_check()
        if not require_server and server.status == HealthStatus.UNHEALTHY:
            server = HealthCheck(
                server.name, HealthStatus.UNKNOWN,
                "Server is not running; this is allowed by the selected check mode.",
                server.duration_seconds,
                dict(server.details),
            )
        checks.append(server)
        if self.engine is not None:
            checks.append(self._component_check("ai_engine", self.engine))
        if self.memory is not None:
            checks.append(self._component_check("memory", self.memory))
        return HealthReport.from_checks(checks, version=self.version)

    def model_inventory(self) -> dict[str, Any]:
        """Return advisory model metadata when /v1/models is available.

        A model ID reported by llama.cpp is not assumed to equal the local
        GGUF filename.  The endpoint is informational and is never used as
        the sole readiness gate for a VEIL-owned process.
        """

        base_url = str(self.config.server.base_url).rstrip("/")
        try:
            status, payload = self.probe.json(base_url + "/v1/models")
            if not 200 <= status < 300:
                return {"available": False, "status_code": status, "models": []}
            if isinstance(payload, dict):
                models = payload.get("data", payload.get("models", []))
            else:
                models = []
            if not isinstance(models, list):
                models = []
            return {"available": True, "status_code": status, "models": models[:50]}
        except Exception as exc:
            return {"available": False, "error": str(exc), "models": []}


def check_loopback_port(host: str, port: int, *, timeout: float = 0.5) -> bool:
    """Return whether a TCP listener accepts connections on host:port."""

    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ProbeError("VEIL health checks are restricted to loopback hosts.")
    if not 1 <= int(port) <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    with socket.socket(socket.AF_INET6 if host == "::1" else socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        try:
            return sock.connect_ex((host, int(port))) == 0
        except OSError:
            return False
