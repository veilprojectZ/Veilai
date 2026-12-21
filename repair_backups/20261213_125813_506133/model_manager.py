from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time

from pathlib import Path
from typing import IO
from urllib.error import URLError
from urllib.request import urlopen

from veil.config import AppConfig


class ModelManagerError(RuntimeError):
    """Base exception for model manager errors."""


class ModelNotFoundError(ModelManagerError):
    """Raised when the configured GGUF model does not exist."""


class ServerNotFoundError(ModelManagerError):
    """Raised when llama-server cannot be located."""


class ServerStartupError(ModelManagerError):
    """Raised when llama-server fails to start."""


class ModelManager:
    """
    Manages the local llama.cpp inference server.

    Responsibilities:
        - Locate llama-server.
        - Validate the configured GGUF model.
        - Start the local inference server.
        - Monitor server health.
        - Stop the server safely.
        - Maintain server logs.

    The server is restricted to localhost in this initial version.
    """

    def __init__(
        self,
        config: AppConfig,
        server_binary: str | Path | None = None,
    ) -> None:
        self.config = config

        self._server_binary = server_binary
        self._process: subprocess.Popen[bytes] | None = None
        self._lock = threading.RLock()

        self._log_file: IO[bytes] | None = None

        self._model_path = config.model.path.expanduser().resolve()
        self._log_path = (
            config.storage.log_dir.expanduser().resolve()
            / "llama-server.log"
        )

    # ---------------------------------------------------------
    # Public properties
    # ---------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Return whether the managed server process is running."""

        with self._lock:
            return (
                self._process is not None
                and self._process.poll() is None
            )

    @property
    def model_path(self) -> Path:
        """Return the configured GGUF model path."""

        return self._model_path

    @property
    def server_url(self) -> str:
        """Return the local server base URL."""

        return self.config.server.base_url

    @property
    def health_url(self) -> str:
        """Return the llama-server health endpoint."""

        return f"{self.server_url}/health"

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    def validate(self) -> None:
        """
        Validate the model and server configuration.

        Raises:
            ModelNotFoundError: GGUF file is missing.
            ServerNotFoundError: llama-server is unavailable.
            ModelManagerError: Invalid configuration.
        """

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

        if self._model_path.stat().st_size == 0:
            raise ModelManagerError(
                "The configured GGUF file is empty."
            )

        self._resolve_server_binary()

        host = self.config.server.host.lower()

        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ModelManagerError(
                "VEIL currently supports localhost-only inference. "
                "Use 127.0.0.1, localhost or ::1."
            )

    # ---------------------------------------------------------
    # Binary discovery
    # ---------------------------------------------------------

    def _resolve_server_binary(self) -> Path:
        """
        Locate the llama-server executable.

        Search order:
            1. Explicit constructor argument.
            2. VEIL_SERVER_BIN environment variable.
            3. System PATH.
        """

        candidates: list[str] = []

        if self._server_binary is not None:
            candidates.append(str(self._server_binary))

        env_binary = os.getenv("VEIL_SERVER_BIN")

        if env_binary:
            candidates.append(env_binary)

        candidates.append("llama-server")

        for candidate in candidates:
            candidate_path = Path(candidate).expanduser()

            if candidate_path.is_file():
                if os.name != "nt" and not os.access(
                    candidate_path,
                    os.X_OK,
                ):
                    continue

                return candidate_path.resolve()

            located = shutil.which(candidate)

            if located:
                return Path(located).resolve()

        raise ServerNotFoundError(
            "llama-server could not be found. "
            "Install llama.cpp or set VEIL_SERVER_BIN."
        )

    # ---------------------------------------------------------
    # Command construction
    # ---------------------------------------------------------

    def _build_command(self) -> list[str]:
        """Build the llama-server command safely."""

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

    # ---------------------------------------------------------
    # Server startup
    # ---------------------------------------------------------

    def start(self) -> None:
        """
        Start the local inference server.

        The method waits until the health endpoint responds.

        Raises:
            ServerStartupError: If startup fails.
            ModelManagerError: If the server is already running.
        """

        with self._lock:
            if self.is_running:
                raise ModelManagerError(
                    "VEIL model server is already running."
                )

            self.validate()

            self.config.storage.initialize()
            self._log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            command = self._build_command()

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

            except OSError as exc:
                self._close_log_file()
                self._process = None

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

    # ---------------------------------------------------------
    # Health monitoring
    # ---------------------------------------------------------

    def _check_health(self, timeout: float = 2.0) -> bool:
        """Check whether llama-server is ready."""

        try:
            with urlopen(
                self.health_url,
                timeout=timeout,
            ) as response:
                return 200 <= response.status < 300

        except (URLError, OSError, TimeoutError):
            return False

    def wait_until_ready(
        self,
        timeout: float | None = None,
    ) -> None:
        """
        Wait for the health endpoint to become available.

        Raises:
            ServerStartupError: Server exits or times out.
        """

        if timeout is None:
            timeout = self.config.server.startup_timeout

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            with self._lock:
                process = self._process

            if process is None:
                raise ServerStartupError(
                    "Server process was not created."
                )

            return_code = process.poll()

            if return_code is not None:
                raise ServerStartupError(
                    "llama-server exited unexpectedly. "
                    f"Exit code: {return_code}. "
                    f"Check logs: {self._log_path}"
                )

            if self._check_health():
                return

            time.sleep(0.5)

        raise ServerStartupError(
            "llama-server did not become ready within "
            f"{timeout:.1f} seconds. "
            f"Check logs: {self._log_path}"
        )

    # ---------------------------------------------------------
    # Server shutdown
    # ---------------------------------------------------------

    def stop(self) -> None:
        """
        Stop the managed server gracefully.

        If graceful shutdown fails, terminate the process.
        """

        with self._lock:
            process = self._process

            if process is None:
                self._close_log_file()
                return

            if process.poll() is not None:
                self._process = None
                self._close_log_file()
                return

            process.terminate()

        try:
            process.wait(
                timeout=self.config.server.shutdown_timeout
            )

        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

        finally:
            with self._lock:
                if self._process is process:
                    self._process = None

                self._close_log_file()

    # ---------------------------------------------------------
    # Internal resource management
    # ---------------------------------------------------------

    def _close_log_file(self) -> None:
        """Close the log file handle safely."""

        if self._log_file is not None:
            try:
                self._log_file.close()
            finally:
                self._log_file = None

    # ---------------------------------------------------------
    # Context manager support
    # ---------------------------------------------------------

    def __enter__(self) -> ModelManager:
        """Start the server when entering a context."""

        self.start()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        """Stop the server when leaving a context."""

        self.stop()

    # ---------------------------------------------------------
    # Representation
    # ---------------------------------------------------------

    def __repr__(self) -> str:
        status = "running" if self.is_running else "stopped"

        return (
            f"ModelManager("
            f"model={self._model_path.name!r}, "
            f"status={status!r}, "
            f"url={self.server_url!r})"
        )