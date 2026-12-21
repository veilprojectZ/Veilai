from __future__ import annotations

import logging
import threading

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .database import (
    Database,
    Message,
    Session,
)

if TYPE_CHECKING:
    from ..core.ai import AIEngine, AIResponse


logger = logging.getLogger("veil.memory.manager")


# ============================================================
# Exceptions
# ============================================================

class MemoryManagerError(RuntimeError):
    """Base exception for memory manager errors."""


class NoActiveSessionError(MemoryManagerError):
    """Raised when no conversation session is active."""


class ContextLimitError(MemoryManagerError):
    """Raised when the context cannot fit the required messages."""


# ============================================================
# Response model
# ============================================================

@dataclass(frozen=True, slots=True)
class ConversationResponse:
    """Represents a response associated with a session."""

    session_id: str
    user_message: str
    assistant_message: str
    model: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


# ============================================================
# Memory Manager
# ============================================================

class MemoryManager:
    """
    Connects VEIL's AI engine with persistent SQLite memory.

    Responsibilities:
        - Create and switch conversation sessions.
        - Save user and assistant messages.
        - Retrieve conversation history.
        - Build model context from recent messages.
        - Enforce a configurable context budget.
        - Support standard and streaming conversations.

    Database and AIEngine lifecycles remain externally managed.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are VEIL AI, a helpful, accurate and reliable "
        "offline-first assistant. Respond in the language "
        "used by the user unless asked otherwise. "
        "Do not invent facts. Clearly communicate uncertainty."
    )

    def __init__(
        self,
        database: Database,
        engine: AIEngine,
        *,
        system_prompt: str | None = None,
        max_history_messages: int = 20,
        context_reserve: int = 1024,
        chars_per_token: float = 4.0,
    ) -> None:

        if max_history_messages < 1:
            raise ValueError(
                "max_history_messages must be positive."
            )

        if context_reserve < 1:
            raise ValueError(
                "context_reserve must be positive."
            )

        if chars_per_token <= 0:
            raise ValueError(
                "chars_per_token must be positive."
            )

        self.database = database
        self.engine = engine

        self.system_prompt = (
            system_prompt or self.DEFAULT_SYSTEM_PROMPT
        )

        self.max_history_messages = max_history_messages
        self.context_reserve = context_reserve
        self.chars_per_token = chars_per_token

        self._active_session: Session | None = None
        self._lock = threading.RLock()
        self._closed = False

    # ========================================================
    # Properties
    # ========================================================

    @property
    def active_session(self) -> Session | None:
        """Return the currently active conversation session."""

        return self._active_session

    @property
    def active_session_id(self) -> str | None:
        """Return the active session identifier."""

        if self._active_session is None:
            return None

        return self._active_session.id

    @property
    def is_ready(self) -> bool:
        """Return whether the manager can accept requests."""

        return (
            not self._closed
            and self.engine.is_ready
        )

    # ========================================================
    # Internal validation
    # ========================================================

    def _ensure_open(self) -> None:
        if self._closed:
            raise MemoryManagerError(
                "MemoryManager has been closed."
            )

    def _require_session(self) -> Session:
        self._ensure_open()

        if self._active_session is None:
            raise NoActiveSessionError(
                "No active conversation session. "
                "Create or select a session first."
            )

        return self._active_session

    # ========================================================
    # Session management
    # ========================================================

    def create_session(
        self,
        title: str = "New conversation",
    ) -> Session:
        """Create and activate a new conversation session."""

        with self._lock:
            self._ensure_open()

            session = self.database.create_session(
                title=title
            )

            self._active_session = session

            logger.info(
                "Created conversation session: %s",
                session.id,
            )

            return session

    def switch_session(
        self,
        session_id: str,
    ) -> Session:
        """Switch to an existing conversation session."""

        with self._lock:
            self._ensure_open()

            session = self.database.get_session(
                session_id
            )

            self._active_session = session

            logger.info(
                "Switched conversation session: %s",
                session.id,
            )

            return session

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Session]:
        """List saved conversation sessions."""

        with self._lock:
            self._ensure_open()

            return self.database.list_sessions(
                limit=limit,
                offset=offset,
            )

    def rename_session(
        self,
        title: str,
    ) -> Session:
        """Rename the active conversation session."""

        with self._lock:
            session = self._require_session()

            updated = self.database.update_session_title(
                session.id,
                title,
            )

            self._active_session = updated

            return updated

    def delete_session(
        self,
        session_id: str,
    ) -> bool:
        """Delete a session and its associated messages."""

        with self._lock:
            self._ensure_open()

            deleted = self.database.delete_session(
                session_id
            )

            if (
                deleted
                and self._active_session is not None
                and self._active_session.id == session_id
            ):
                self._active_session = None

            return deleted

    # ========================================================
    # Context management
    # ========================================================

    def _estimate_tokens(self, content: str) -> int:
        """
        Estimate token usage from character count.

        This is an approximate safety mechanism, not an exact
        tokenizer. A model-specific tokenizer can replace it
        in a future version.
        """

        return max(
            1,
            int(len(content) / self.chars_per_token) + 1,
        )

    def _context_budget(
        self,
        max_tokens: int | None = None,
    ) -> int:
        """Calculate the available prompt budget."""

        context_size = self.engine.config.model.context_size

        generation_limit = (
            self.engine.config.model.max_tokens
            if max_tokens is None
            else max_tokens
        )

        if (
            isinstance(generation_limit, bool)
            or not isinstance(generation_limit, int)
            or generation_limit < 1
        ):
            raise ContextLimitError(
                "max_tokens must be a positive integer."
            )

        if generation_limit > context_size:
            raise ContextLimitError(
                "Generation limit exceeds model context size."
            )

        available = (
            context_size
            - generation_limit
            - self.context_reserve
        )

        if available <= 0:
            raise ContextLimitError(
                "The configured context is too small for "
                "the generation limit and reserved space."
            )

        return available

    def _build_context(
        self,
        session_id: str,
        *,
        max_tokens: int | None = None,
    ) -> list[dict[str, str]]:
        """
        Build the model context from recent conversation history.

        Older messages remain in SQLite but are excluded from
        the current model request when the context budget is
        reached.
        """

        self._ensure_open()

        recent_messages = self.database.get_messages(
            session_id,
            limit=self.max_history_messages,
        )

        system_message = {
            "role": "system",
            "content": self.system_prompt,
        }

        budget = self._context_budget(
            max_tokens=max_tokens
        )

        system_cost = self._estimate_tokens(
            self.system_prompt
        )

        if system_cost > budget:
            raise ContextLimitError(
                "The system prompt exceeds the available context."
            )

        selected: list[dict[str, str]] = []
        used_tokens = system_cost

        # Keep the newest messages first while selecting.
        for message in reversed(recent_messages):

            message_cost = self._estimate_tokens(
                message.content
            )

            if used_tokens + message_cost > budget:
                continue

            selected.append({
                "role": message.role,
                "content": message.content,
            })

            used_tokens += message_cost

        selected.reverse()

        # A request must always contain the latest user message.
        if (
            not selected
            or selected[-1]["role"] != "user"
        ):
            raise ContextLimitError(
                "The latest user message cannot fit in the "
                "available model context."
            )

        return [
            system_message,
            *selected,
        ]

    # ========================================================
    # History
    # ========================================================

    def get_history(
        self,
        *,
        limit: int | None = None,
        before_id: int | None = None,
    ) -> list[Message]:
        """Retrieve messages from the active session."""

        with self._lock:
            session = self._require_session()

            return self.database.get_messages(
                session.id,
                limit=limit,
                before_id=before_id,
            )

    def clear_history(self) -> int:
        """
        Delete all messages from the active session.

        The session itself is preserved.
        """

        with self._lock:
            session = self._require_session()

            count = self.database.count_messages(
                session.id
            )

            self.database.delete_messages(
                session.id
            )

            return count

    # ========================================================
    # Standard conversation
    # ========================================================

    def chat(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ConversationResponse:
        """
        Send a message and save the complete conversation.

        The user message is saved before generation.
        The assistant message is saved only after successful
        generation.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt cannot be empty."
            )

        with self._lock:
            session = self._require_session()

            # Persist the user message first.
            self.database.add_message(
                session.id,
                "user",
                prompt,
            )

            # Include the newly saved message in model context.
            messages = self._build_context(
                session.id,
                max_tokens=max_tokens,
            )

            response = self.engine.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            if not response.content.strip():
                raise MemoryManagerError(
                    "The model returned an empty response."
                )

            # Save the assistant response.
            self.database.add_message(
                session.id,
                "assistant",
                response.content,
            )

            return ConversationResponse(
                session_id=session.id,
                user_message=prompt,
                assistant_message=response.content,
                model=response.model,
                finish_reason=response.finish_reason,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            )

    # ========================================================
    # Streaming conversation
    # ========================================================

    def stream(
        self,
        prompt: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """
        Generate a response incrementally.

        The assistant response is persisted only after the
        stream completes successfully.

        If the consumer stops reading early or generation
        fails, the incomplete assistant response is not saved.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(
                "Prompt cannot be empty."
            )

        with self._lock:
            session = self._require_session()

            self.database.add_message(
                session.id,
                "user",
                prompt,
            )

            messages = self._build_context(
                session.id,
                max_tokens=max_tokens,
            )

            fragments: list[str] = []

            for fragment in self.engine.stream(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
            ):
                fragments.append(fragment)
                yield fragment

            complete_response = "".join(fragments)

            if not complete_response.strip():
                raise MemoryManagerError(
                    "The model returned an empty response."
                )

            self.database.add_message(
                session.id,
                "assistant",
                complete_response,
            )

    # ========================================================
    # Lifecycle
    # ========================================================

    def close(self) -> None:
        """
        Close the manager.

        The Database and AIEngine are not closed here because
        their lifecycle is owned by the application or SDK.
        """

        with self._lock:
            self._active_session = None
            self._closed = True

    def __enter__(self) -> MemoryManager:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        session = self.active_session_id or "none"

        return (
            f"MemoryManager("
            f"active_session={session!r}, "
            f"closed={self._closed})"
        )