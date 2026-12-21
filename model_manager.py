
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time

from pathlib import Path
from typing import IO, Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import AppConfig


class ModelManagerError(RuntimeError):
    """Base exception for model manager errors."""


class ModelNotFoundError(ModelManagerError):
    """Configured GGUF model does not exist."""


class ServerNotFoundError(ModelManagerError):
    """llama-server executable cannot be located."""


class ServerStartupError(ModelManagerError):
    """llama-server failed to start."""


class ModelManager:
    """
    Local llama.cpp server manager.

    Supports:
    - Starting a VEIL-managed server.
    - Detecting a compatible external server.
    - Validating the active model.
    - Never terminating an external process.
    - Safe startup and shutdown.
    """

    def __init__(
        self,
        config: AppConfig,
        server_binary: str | Path | None = None,
    ) -> None:
        self.config = config
        self._server_binary = server_binary

        self._process: subprocess.Popen[bytes] | None = None
        self._owns_process = False

        self._lock = threading.RLock()
        self._log_file: IO[bytes] | None = None

        self._model_path = (
            config.model.path.expanduser().resolve()
        )

        self._log_path = (
            config.storage.log_dir.expanduser().resolve()
            / "llama-server.log"
        )

    # =====================================================
    # PROPERTIES
    # =====================================================

    @property
    def model_path(self) -> Path:
        return self._model_path

    @property
    def server_url(self) -> str:
        return self.config.server.base_url.rstrip("/")

    @property
    def health_url(self) -> str:
        return f"{self.server_url}/health"

    @property
    def owns_process(self) -> bool:
        with self._lock:
            return self._owns_process

    @property
    def is_running(self) -> bool:
        with self._lock:
            process = self._process

            if process is not None and self._owns_process:
                if process.poll() is None:
                    return True

                self._process = None
                self._owns_process = False
                self._close_log_file()

        return self._external_server_matches_model()

    # =====================================================
    # VALIDATION
    # =====================================================

    def validate(self, *, require_binary: bool = True) -> None:
        self.config.validate()

        if not self._model_path.exists():
            raise ModelNotFoundError(
                f"GGUF model not found: {self._model_path}"
            )

        if not self._model_path.is_file():
            raise ModelNotFoundError(
                f"Model path is not a file: {self._model_path}"
            )

        if self._model_path.suffix.lower() != ".gguf":
            raise ModelManagerError(
                "The configured model must be a GGUF file."
            )

        if self._model_path.stat().st_size <= 0:
            raise ModelManagerError(
                "The configured GGUF file is empty."
            )

        host = self.config.server.host.lower()

        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ModelManagerError(
                "VEIL supports localhost-only inference."
            )

        if require_binary:
            self._resolve_server_binary()

    # =====================================================
    # BINARY DISCOVERY
    # =====================================================

    def _resolve_server_binary(self) -> Path:
        candidates: list[str] = []

        if self._server_binary is not None:
            candidates.append(str(self._server_binary))

        env_binary = os.getenv("VEIL_SERVER_BIN")

        if env_binary:
            candidates.append(env_binary)

        candidates.append("llama-server")

        for candidate in candidates:
            path = Path(candidate).expanduser()

            if path.is_file():
                if os.name != "nt" and not os.access(
                    path, os.X_OK
                ):
                    continue

                return path.resolve()

            located = shutil.which(candidate)

            if located:
                return Path(located).resolve()

        raise ServerNotFoundError(
            "llama-server not found. Set VEIL_SERVER_BIN."
        )

    def _build_command(self) -> list[str]:
        binary = self._resolve_server_binary()

        model = self.config.model
        server = self.config.server

        return [
            str(binary),
            "--model",
            str(self._model_path),
            "--host",
            server.host,
            "--port",
            str(server.port),
            "--ctx-size",
            str(model.context_size),
            "--threads",
            str(model.threads),
        ]

    # =====================================================
    # HEALTH CHECK
    # =====================================================

    def _check_health(self, timeout: float = 1.0) -> bool:
        try:
            with urlopen(
                self.health_url,
                timeout=timeout,
            ) as response:
                return 200 <= response.status < 300

        except (
            HTTPError,
            URLError,
            OSError,
            TimeoutError,
            ValueError,
        ):
            return False

    # =====================================================
    # EXTERNAL SERVER DETECTION
    # =====================================================

    def _external_server_matches_model(self) -> bool:
        """
        Detect a compatible server without taking process ownership.

        Both /health and /v1/models must respond.
        The reported model filename must match the configured GGUF.
        """

        try:
            if not self._check_health(timeout=0.8):
                return False

            request = Request(
                f"{self.server_url}/v1/models",
                headers={"Accept": "application/json"},
                method="GET",
            )

            with urlopen(request, timeout=1.5) as response:
                if not 200 <= response.status < 300:
                    return False

                payload = json.loads(
                    response.read().decode("utf-8")
                )

            if not isinstance(payload, dict):
                return False

            entries: Any = (
                payload.get("data")
                or payload.get("models")
                or []
            )

            if isinstance(entries, dict):
                entries = [entries]

            if not isinstance(entries, list):
                return False

            expected_name = self._model_path.name
            expected_size = self._model_path.stat().st_size

            for entry in entries:
                if isinstance(entry, str):
                    candidates = [entry]
                    metadata = {}

                elif isinstance(entry, dict):
                    candidates = [
                        entry.get("id"),
                        entry.get("name"),
                        entry.get("model"),
                        entry.get("path"),
                    ]

                    metadata = (
                        entry.get("meta")
                        or entry.get("metadata")
                        or {}
                    )

                    if not isinstance(metadata, dict):
                        metadata = {}

                else:
                    continue

                for candidate in candidates:
                    if not isinstance(candidate, str):
                        continue

                    if not candidate:
                        continue

                    if Path(candidate).name != expected_name:
                        continue

                    reported_size = metadata.get(
                        "size",
                        entry.get("size")
                        if isinstance(entry, dict)
                        else None,
                    )

                    if reported_size is not None:
                        try:
                            if int(reported_size) != expected_size:
                                continue
                        except (TypeError, ValueError):
                            pass

                    return True

            return False

        except (
            HTTPError,
            URLError,
            OSError,
            TimeoutError,
            ValueError,
            TypeError,
        ):
            return False

    # =====================================================
    # START
    # =====================================================

    def start(self) -> None:
        """
        Adopt a compatible external server if available.
        Otherwise start a new server owned by this manager.
        """

        with self._lock:
            process = self._process

            if process is not None and self._owns_process:
                if process.poll() is None:
                    return

                self._process = None
                self._owns_process = False
                self._close_log_file()

            # A compatible external server does not need a local
            # llama-server binary to be installed.
            self.validate(require_binary=False)

            if self._external_server_matches_model():
                self._process = None
                self._owns_process = False
                return

            # Never overwrite a different server on the same port.
            if self._check_health(timeout=0.8):
                raise ServerStartupError(
                    f"A server responds at {self.server_url}, "
                    f"but it does not identify the configured model "
                    f"{self._model_path.name!r}. "
                    "VEIL refused to replace it."
                )

            command = self._build_command()

            self.config.storage.initialize()
            self._log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            try:
                self._log_file = self._log_path.open("ab")

                self._log_file.write(
                    b"\n\n--- VEIL AI server starting ---\n"
                )
                self._log_file.flush()

                self._process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=self._log_file,
                    stderr=subprocess.STDOUT,
                    shell=False,
                    close_fds=True,
                )

                self._owns_process = True

            except OSError as exc:
                self._process = None
                self._owns_process = False
                self._close_log_file()

                raise ServerStartupError(
                    f"Could not launch llama-server: {exc}"
                ) from exc

        try:
            self.wait_until_ready(
                timeout=self.config.server.startup_timeout
            )

        except ModelManagerError:
            self.stop()
            raise

    # =====================================================
    # WAIT UNTIL READY
    # =====================================================

    def wait_until_ready(self, timeout: float | None = None) -> None:
        """# VEIL_OWNED_PROCESS_READINESS_V020
        Wait for the configured server to become ready.

        A process launched by this ModelManager is already bound to the exact
        model path passed in its command line.  For that owned process, the
        authoritative readiness signal is its /health endpoint.  Model-ID
        matching is reserved for an already-running external server, where
        VEIL must avoid silently attaching to a different model.
        """
        if timeout is None:
            timeout = self.config.server.startup_timeout
        timeout = float(timeout)
        if timeout <= 0:
            raise ServerStartupError("Startup timeout must be positive.")

        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                process = self._process
                owns_process = bool(getattr(self, "_owns_process", process is not None))

            if process is None:
                external_check = getattr(self, "_external_server_matches_model", None)
                if callable(external_check) and external_check():
                    return
                raise ServerStartupError("Server process was not created and no compatible external server was found.")

            return_code = process.poll()
            if return_code is not None:
                raise ServerStartupError(
                    "llama-server exited before becoming ready. "
                    f"Exit code: {return_code}. Check logs: {self._log_path}"
                )

            if owns_process:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                probe_timeout = max(0.2, min(2.0, remaining))
                try:
                    ready = self._check_health(timeout=probe_timeout)
                except TypeError:
                    ready = self._check_health()
                if ready:
                    return
            else:
                external_check = getattr(self, "_external_server_matches_model", None)
                if callable(external_check) and external_check():
                    return
                raise ServerStartupError(
                    "An external server is present but it does not match the configured model."
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.5, remaining))

        raise ServerStartupError(
            f"llama-server did not become ready within {timeout:.1f} seconds. "
            f"Check logs: {self._log_path}"
        )


    # =====================================================
    # STOP
    # =====================================================

    def stop(self) -> None:
        """
        Stop only a process created by this manager.

        External servers are never terminated.
        """

        with self._lock:
            process = self._process
            owns_process = self._owns_process

            if process is None or not owns_process:
                self._process = None
                self._owns_process = False
                self._close_log_file()
                return

            if process.poll() is not None:
                self._process = None
                self._owns_process = False
                self._close_log_file()
                return

            try:
                process.terminate()
            except ProcessLookupError:
                pass

        try:
            process.wait(
                timeout=self.config.server.shutdown_timeout
            )

        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except ProcessLookupError:
                pass

            process.wait()

        finally:
            with self._lock:
                if self._process is process:
                    self._process = None
                    self._owns_process = False

                self._close_log_file()

    # =====================================================
    # INTERNAL CLEANUP
    # =====================================================

    def _close_log_file(self) -> None:
        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None

    # =====================================================
    # CONTEXT MANAGER
    # =====================================================

    def __enter__(self) -> ModelManager:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.stop()

    # =====================================================
    # REPRESENTATION
    # =====================================================

    def __repr__(self) -> str:
        status = "running" if self.is_running else "stopped"
        ownership = (
            "managed" if self.owns_process
            else "external/unowned"
        )

        return (
            f"ModelManager("
            f"model={self._model_path.name!r}, "
            f"status={status!r}, "
            f"ownership={ownership!r}, "
            f"url={self.server_url!r})"
        )
