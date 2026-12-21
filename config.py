from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final


APP_NAME: Final[str] = "VEIL AI"
APP_VERSION: Final[str] = "0.1.0"
DEFAULT_MODEL_NAME: Final[str] = "Llama-3.2-3B-Instruct-Q4_K_M.gguf"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Local language model configuration."""

    path: Path
    context_size: int = 4096
    threads: int = max(1, (os.cpu_count() or 2) - 1)
    max_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repeat_penalty: float = 1.1

    def validate(self) -> None:
        """Validate model configuration values."""

        if self.context_size < 512:
            raise ValueError("Context size must be at least 512.")

        if self.threads < 1:
            raise ValueError("Thread count must be at least 1.")

        if self.max_tokens < 1:
            raise ValueError("Max tokens must be at least 1.")

        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError("Temperature must be between 0.0 and 2.0.")

        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("Top-p must be between 0.0 and 1.0.")

        if self.top_k < 1:
            raise ValueError("Top-k must be at least 1.")

        if self.repeat_penalty <= 0:
            raise ValueError("Repeat penalty must be positive.")


@dataclass(frozen=True, slots=True)
class ServerConfig:
    """Local inference server configuration."""

    host: str = "127.0.0.1"
    port: int = 8080
    startup_timeout: float = 60.0
    shutdown_timeout: float = 10.0

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def validate(self) -> None:
        """Validate server settings."""

        if not 1 <= self.port <= 65535:
            raise ValueError("Server port must be between 1 and 65535.")

        if self.startup_timeout <= 0:
            raise ValueError("Startup timeout must be positive.")

        if self.shutdown_timeout <= 0:
            raise ValueError("Shutdown timeout must be positive.")


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Persistent local storage configuration."""

    data_dir: Path
    database_name: str = "veil.db"
    log_dir: Path = field(default_factory=lambda: Path.home() / ".veil" / "logs")

    @property
    def database_path(self) -> Path:
        return self.data_dir / self.database_name

    def initialize(self) -> None:
        """Create required local directories."""

        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def validate(self) -> None:
        if not self.database_name.endswith(".db"):
            raise ValueError("Database filename must end with .db.")


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Root application configuration."""

    model: ModelConfig
    server: ServerConfig
    storage: StorageConfig

    app_name: str = APP_NAME
    version: str = APP_VERSION
    language: str = "tr"

    def validate(self) -> None:
        """Validate all application configuration sections."""

        self.model.validate()
        self.server.validate()
        self.storage.validate()

        if self.language not in {"tr", "en"}:
            raise ValueError("Supported languages: tr, en.")

    @classmethod
    def from_env(cls) -> AppConfig:
        """Build application configuration from environment variables."""

        root = Path(
            os.getenv(
                "VEIL_HOME",
                str(Path.home() / ".veil"),
            )
        ).expanduser()

        model_path = Path(
            os.getenv(
                "VEIL_MODEL_PATH",
                str(root / "models" / DEFAULT_MODEL_NAME),
            )
        ).expanduser()

        data_dir = Path(
            os.getenv(
                "VEIL_DATA_DIR",
                str(root / "data"),
            )
        ).expanduser()

        config = cls(
            model=ModelConfig(
                path=model_path,
                context_size=int(os.getenv("VEIL_CONTEXT_SIZE", "4096")),
                threads=int(
                    os.getenv(
                        "VEIL_THREADS",
                        str(max(1, (os.cpu_count() or 2) - 1)),
                    )
                ),
                max_tokens=int(os.getenv("VEIL_MAX_TOKENS", "1024")),
                temperature=float(os.getenv("VEIL_TEMPERATURE", "0.7")),
                top_p=float(os.getenv("VEIL_TOP_P", "0.9")),
                top_k=int(os.getenv("VEIL_TOP_K", "40")),
                repeat_penalty=float(
                    os.getenv("VEIL_REPEAT_PENALTY", "1.1")
                ),
            ),
            server=ServerConfig(
                host=os.getenv("VEIL_HOST", "127.0.0.1"),
                port=int(os.getenv("VEIL_PORT", "8080")),
                startup_timeout=float(
                    os.getenv("VEIL_STARTUP_TIMEOUT", "60")
                ),
                shutdown_timeout=float(
                    os.getenv("VEIL_SHUTDOWN_TIMEOUT", "10")
                ),
            ),
            storage=StorageConfig(
                data_dir=data_dir,
                log_dir=Path(
                    os.getenv(
                        "VEIL_LOG_DIR",
                        str(root / "logs"),
                    )
                ).expanduser(),
            ),
            language=os.getenv("VEIL_LANGUAGE", "tr").lower(),
        )

        config.validate()
        return config