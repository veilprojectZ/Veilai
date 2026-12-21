
from __future__ import annotations

import logging
import threading
from dataclasses import replace
from pathlib import Path
from typing import Iterator

from .config import AppConfig
from .model_manager import ModelManager
from .core.ai import AIEngine
from .memory.database import Database
from .memory.manager import (
    MemoryManager,
    ConversationResponse,
)


logger = logging.getLogger("veilai.api")


class VEILError(Exception):
    """Base exception for the public VEIL SDK."""


class VEILNotStartedError(VEILError):
    """Raised when an operation requires a started VEIL instance."""


class VEILStartupError(VEILError):
    """Raised when VEIL cannot initialize its components."""


class VEIL:
    """
    Public Python interface for VEIL AI.

    The SDK manages the local model server, AI engine and SQLite memory.

    Basic usage:

        from veilai import VEIL

        ai = VEIL()

        try:
            response = ai.chat("Merhaba, kendini tanıt.")
            print(response)
        finally:
            ai.close()

    Context manager usage:

        from veilai import VEIL

        with VEIL() as ai:
            response = ai.chat("Python nedir?")
            print(response)

    Parameters:
        config:
            Optional application configuration.

        model_path:
            Optional path to a GGUF model file.

        language:
            Default interaction language.

        server_binary:
            Optional path to the llama-server executable.

        auto_start:
            Start the local model server during initialization.

        system_prompt:
            Optional system prompt for conversations.

        max_history_messages:
            Maximum number of previous messages considered
            when building a conversation context.
    """

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        model_path: str | Path | None = None,
        language: str | None = None,
        server_binary: str | Path | None = None,
        auto_start: bool = True,
        system_prompt: str | None = None,
        max_history_messages: int = 20,
    ) -> None:

        self._lock = threading.RLock()
        self._closed = False
        self._started = False

        self._model_manager: ModelManager | None = None
        self._database: Database | None = None
        self._engine: AIEngine | None = None
        self._memory: MemoryManager | None = None

        if max_history_messages < 1:
            raise ValueError(
                "max_history_messages must be greater than zero."
            )

        try:
            self.config = self._build_config(
                config=config,
                model_path=model_path,
                language=language,
            )

            self.config.validate()
            self.config.storage.initialize()

            self._model_manager = ModelManager(
                self.config,
                server_binary=server_binary,
            )

            self._database = Database(
                self.config.storage.database_path
            )

            self._engine = AIEngine(
                config=self.config,
                model_manager=self._model_manager,
            )

            self._memory = MemoryManager(
                database=self._database,
                engine=self._engine,
                system_prompt=system_prompt,
                max_history_messages=max_history_messages,
            )

            if auto_start:
                self.start()

        except Exception as exc:
            self._cleanup_partial_initialization()

            if isinstance(exc, VEILError):
                raise

            raise VEILStartupError(
                f"VEIL initialization failed: {exc}"
            ) from exc

    @staticmethod
    def _build_config(
        config: AppConfig | None,
        model_path: str | Path | None,
        language: str | None,
    ) -> AppConfig:

        if config is None:
            config = AppConfig.from_env()

        updated_config = config

        if model_path is not None:
            updated_model = replace(
                updated_config.model,
                path=Path(model_path).expanduser().resolve(),
            )

            updated_config = replace(
                updated_config,
                model=updated_model,
            )

        if language is not None:
            normalized_language = language.strip().lower()

            if not normalized_language:
                raise ValueError("Language cannot be empty.")

            updated_config = replace(
                updated_config,
                language=normalized_language,
            )

        return updated_config

    @property
    def is_started(self) -> bool:
        return self._started

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def model_path(self) -> Path:
        return Path(self.config.model.path)

    @property
    def database_path(self) -> Path:
        return Path(self.config.storage.database_path)

    @property
    def server_url(self) -> str:
        return self.config.server.base_url

    def start(self) -> None:
        """
        Start the local model server.

        This method is safe to call more than once.
        """

        with self._lock:
            self._ensure_not_closed()

            if self._started:
                return

            if self._model_manager is None:
                raise VEILStartupError(
                    "Model manager is not initialized."
                )

            try:
                self._model_manager.start()
                self._started = True

                logger.info(
                    "VEIL started successfully. Server: %s",
                    self.server_url,
                )

            except Exception as exc:
                self._started = False

                logger.exception(
                    "Failed to start VEIL model server."
                )

                raise VEILStartupError(
                    f"Could not start the local model server: {exc}"
                ) from exc

    def chat(
        self,
        prompt: str,
    ) -> ConversationResponse:
        """
        Send a message through the persistent conversation manager.

        Returns a ConversationResponse containing the conversation result.
        """

        self._ensure_ready()
        self._validate_prompt(prompt)

        assert self._memory is not None

        return self._memory.chat(prompt)

    def ask(
        self,
        question: str,
    ) -> ConversationResponse:
        """
        Convenience method for asking a single question.

        The question is handled by the active conversation session.
        """

        return self.chat(question)

    def stream(
        self,
        prompt: str,
    ) -> Iterator[str]:
        """
        Stream the assistant response piece by piece.

        Example:

            for chunk in ai.stream("Explain Python classes."):
                print(chunk, end="", flush=True)
        """

        self._ensure_ready()
        self._validate_prompt(prompt)

        assert self._memory is not None

        yield from self._memory.stream(prompt)

    def create_session(self, title: str | None = None):
        """
        Create and activate a conversation session.

        Empty or missing titles use the default title.
        """

        self._ensure_open()

        assert self._memory is not None

        if title is None:
            title = "New conversation"

        if not isinstance(title, str):
            raise ValueError(
                "Session title must be a string."
            )

        title = title.strip()

        if not title:
            title = "New conversation"

        return self._memory.create_session(title)

    def switch_session(self, session_id: str):
        self._ensure_open()

        if not session_id or not session_id.strip():
            raise ValueError("session_id cannot be empty.")

        assert self._memory is not None

        return self._memory.switch_session(session_id)

    def list_sessions(self):
        self._ensure_open()

        assert self._memory is not None

        return self._memory.list_sessions()

    def rename_session(
        self,
        session_id: str,
        new_title: str,
    ):
        self._ensure_open()

        if not session_id or not session_id.strip():
            raise ValueError("session_id cannot be empty.")

        if not new_title or not new_title.strip():
            raise ValueError("new_title cannot be empty.")

        assert self._memory is not None

        return self._memory.rename_session(
            session_id,
            new_title.strip(),
        )

    def delete_session(self, session_id: str):
        self._ensure_open()

        if not session_id or not session_id.strip():
            raise ValueError("session_id cannot be empty.")

        assert self._memory is not None

        return self._memory.delete_session(session_id)

    def get_history(self):
        self._ensure_open()

        assert self._memory is not None

        return self._memory.get_history()

    def clear_history(self) -> int:
        self._ensure_open()

        assert self._memory is not None

        return self._memory.clear_history()

    def _validate_prompt(self, prompt: str) -> None:
        if not isinstance(prompt, str):
            raise TypeError("Prompt must be a string.")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

    def _ensure_open(self) -> None:
        if self._closed:
            raise VEILError(
                "This VEIL instance has already been closed."
            )

    def _ensure_not_closed(self) -> None:
        self._ensure_open()

    def _ensure_ready(self) -> None:
        self._ensure_open()

        if not self._started:
            raise VEILNotStartedError(
                "VEIL is not running. Call ai.start() first."
            )

        if self._memory is None:
            raise VEILError(
                "Memory manager is not initialized."
            )

    def _cleanup_partial_initialization(self) -> None:
        """
        Release any resources created before initialization failed.
        """

        if self._engine is not None:
            try:
                self._engine.close()
            except Exception:
                logger.exception("Failed to close AI engine.")

        if self._database is not None:
            try:
                self._database.close()
            except Exception:
                logger.exception("Failed to close database.")

        if self._model_manager is not None:
            try:
                self._model_manager.stop()
            except Exception:
                logger.exception("Failed to stop model server.")

        self._started = False

    def close(self) -> None:
        """
        Close VEIL and release all managed resources.

        Safe to call multiple times.
        """

        with self._lock:
            if self._closed:
                return

            errors: list[str] = []

            if self._memory is not None:
                try:
                    self._memory.close()
                except Exception as exc:
                    errors.append(f"Memory manager: {exc}")
                    logger.exception(
                        "Failed to close memory manager."
                    )

            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception as exc:
                    errors.append(f"AI engine: {exc}")
                    logger.exception(
                        "Failed to close AI engine."
                    )

            if self._database is not None:
                try:
                    self._database.close()
                except Exception as exc:
                    errors.append(f"Database: {exc}")
                    logger.exception(
                        "Failed to close database."
                    )

            if self._model_manager is not None:
                try:
                    self._model_manager.stop()
                except Exception as exc:
                    errors.append(f"Model server: {exc}")
                    logger.exception(
                        "Failed to stop model server."
                    )

            self._started = False
            self._closed = True

            logger.info("VEIL has been closed.")

            if errors:
                raise VEILError(
                    "VEIL closed with cleanup errors: "
                    + "; ".join(errors)
                )

    def __enter__(self) -> VEIL:
        self._ensure_open()

        if not self._started:
            self.start()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            "VEIL("
            f"version={self.config.version!r}, "
            f"started={self._started}, "
            f"closed={self._closed}"
            ")"
        )
