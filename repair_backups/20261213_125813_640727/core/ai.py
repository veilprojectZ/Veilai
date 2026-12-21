from __future__ import annotations

import json
import logging

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from veil.config import AppConfig
from veil.model_manager import ModelManager


logger = logging.getLogger("veil.ai")


# ============================================================
# Exceptions
# ============================================================

class AIError(RuntimeError):
    """Base exception for VEIL AI errors."""


class AIConnectionError(AIError):
    """Raised when the model server cannot be reached."""


class AIResponseError(AIError):
    """Raised when the model returns an invalid response."""


class AIConfigurationError(AIError):
    """Raised when the AI configuration is invalid."""


# ============================================================
# Response model
# ============================================================

@dataclass(frozen=True, slots=True)
class AIResponse:
    """Represents a completed AI response."""

    content: str
    model: str
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def has_usage(self) -> bool:
        return self.total_tokens is not None


# ============================================================
# AI Engine
# ============================================================

class AIEngine:
    """
    VEIL AI inference engine.

    Communicates with a local llama.cpp server through its
    OpenAI-compatible chat completion endpoint.

    Features:
        - Standard chat completion.
        - Streaming generation.
        - Conversation context support.
        - Configurable generation parameters.
        - Structured response handling.
        - Connection and API error handling.

    This class does not manage persistent memory.
    Persistent conversation storage will be implemented
    in the memory module.
    """

    API_ENDPOINT = "/v1/chat/completions"

    def __init__(
        self,
        config: AppConfig,
        model_manager: ModelManager,
        *,
        timeout: float = 180.0,
    ) -> None:

        if timeout <= 0:
            raise AIConfigurationError(
                "Request timeout must be positive."
            )

        self.config = config
        self.model_manager = model_manager
        self.timeout = timeout

        self._endpoint = (
            self.model_manager.server_url.rstrip("/")
            + self.API_ENDPOINT
        )

        self._closed = False

    # ========================================================
    # Public properties
    # ========================================================

    @property
    def is_ready(self) -> bool:
        """Return whether the managed model server is running."""

        return (
            not self._closed
            and self.model_manager.is_running
        )

    @property
    def endpoint(self) -> str:
        """Return the completion API endpoint."""

        return self._endpoint

    # ========================================================
    # Message validation
    # ========================================================

    @staticmethod
    def _validate_messages(
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, str]]:
        """
        Validate and normalize chat messages.

        Supported roles:
            system
            user
            assistant

        Tool execution is intentionally not implemented
        in this initial version.
        """

        if not messages:
            raise AIConfigurationError(
                "At least one message is required."
            )

        normalized: list[dict[str, str]] = []

        allowed_roles = {
            "system",
            "user",
            "assistant",
        }

        for index, message in enumerate(messages):

            if not isinstance(message, Mapping):
                raise AIConfigurationError(
                    f"Message {index} must be a mapping."
                )

            role = message.get("role")
            content = message.get("content")

            if role not in allowed_roles:
                raise AIConfigurationError(
                    f"Invalid message role at index {index}."
                )

            if not isinstance(content, str):
                raise AIConfigurationError(
                    f"Message {index} content must be a string."
                )

            if not content.strip():
                raise AIConfigurationError(
                    f"Message {index} cannot be empty."
                )

            normalized.append({
                "role": role,
                "content": content,
            })

        if not any(
            message["role"] == "user"
            for message in normalized
        ):
            raise AIConfigurationError(
                "At least one user message is required."
            )

        return normalized

    # ========================================================
    # Request construction
    # ========================================================

    def _build_payload(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        stream: bool,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:

        model_config = self.config.model

        selected_temperature = (
            model_config.temperature
            if temperature is None
            else temperature
        )

        selected_max_tokens = (
            model_config.max_tokens
            if max_tokens is None
            else max_tokens
        )

        if not 0.0 <= selected_temperature <= 2.0:
            raise AIConfigurationError(
                "Temperature must be between 0.0 and 2.0."
            )

        if selected_max_tokens < 1:
            raise AIConfigurationError(
                "max_tokens must be at least 1."
            )

        return {
            "messages": self._validate_messages(messages),
            "temperature": selected_temperature,
            "top_p": model_config.top_p,
            "top_k": model_config.top_k,
            "repeat_penalty": model_config.repeat_penalty,
            "max_tokens": selected_max_tokens,
            "stream": stream,
        }

    # ========================================================
    # HTTP communication
    # ========================================================

    def _create_request(
        self,
        payload: dict[str, Any],
    ) -> Request:

        body = json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

        return Request(
            self._endpoint,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": (
                    "text/event-stream"
                    if payload["stream"]
                    else "application/json"
                ),
            },
            method="POST",
        )

    def _send_request(self, request: Request):

        if self._closed:
            raise AIError(
                "AIEngine has been closed."
            )

        if not self.model_manager.is_running:
            raise AIConnectionError(
                "The VEIL model server is not running. "
                "Start ModelManager before sending requests."
            )

        try:
            return urlopen(
                request,
                timeout=self.timeout,
            )

        except HTTPError as exc:

            try:
                details = exc.read().decode(
                    "utf-8",
                    errors="replace",
                )
            except OSError:
                details = "No error details available."

            raise AIResponseError(
                f"Model server returned HTTP "
                f"{exc.code}: {details[:1000]}"
            ) from exc

        except (URLError, OSError, TimeoutError) as exc:

            raise AIConnectionError(
                f"Could not connect to the model server: {exc}"
            ) from exc

    # ========================================================
    # Standard chat completion
    # ========================================================

    def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AIResponse:
        """
        Generate a complete response.

        Example:

            response = engine.chat([
                {"role": "user", "content": "Hello VEIL"}
            ])

            print(response.content)
        """

        payload = self._build_payload(
            messages,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        request = self._create_request(payload)

        with self._send_request(request) as response:

            try:
                result = json.loads(
                    response.read().decode("utf-8")
                )

            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise AIResponseError(
                    "The model server returned invalid JSON."
                ) from exc

        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]

            if not isinstance(content, str):
                raise TypeError(
                    "Response content is not a string."
                )

            usage = result.get("usage", {})

            return AIResponse(
                content=content,
                model=result.get("model", "unknown"),
                finish_reason=choice.get("finish_reason"),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get(
                    "completion_tokens"
                ),
                total_tokens=usage.get("total_tokens"),
            )

        except (KeyError, IndexError, TypeError) as exc:

            raise AIResponseError(
                "The model response has an unexpected format."
            ) from exc

    # ========================================================
    # Streaming completion
    # ========================================================

    def stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """
        Generate a response incrementally.

        Each yielded string contains a new text fragment.

        Example:

            for fragment in engine.stream(messages):
                print(fragment, end="", flush=True)
        """

        payload = self._build_payload(
            messages,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        request = self._create_request(payload)

        with self._send_request(request) as response:

            for raw_line in response:

                line = raw_line.decode(
                    "utf-8",
                    errors="replace",
                ).strip()

                if not line:
                    continue

                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    return

                try:
                    event = json.loads(data)

                except json.JSONDecodeError as exc:
                    raise AIResponseError(
                        "Invalid JSON received in stream."
                    ) from exc

                try:
                    choices = event.get("choices", [])

                    if not choices:
                        continue

                    delta = choices[0].get(
                        "delta",
                        {},
                    )

                    content = delta.get("content")

                    if content is None:
                        continue

                    if not isinstance(content, str):
                        raise TypeError(
                            "Stream content must be a string."
                        )

                    if content:
                        yield content

                except (AttributeError, IndexError, TypeError) as exc:
                    raise AIResponseError(
                        "Invalid streaming response format."
                    ) from exc

    # ========================================================
    # Convenience interface
    # ========================================================

    def ask(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Send a simple prompt and return the generated text.

        This is a convenience method for simple applications.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise AIConfigurationError(
                "Prompt cannot be empty."
            )

        messages: list[dict[str, str]] = []

        if system_prompt is not None:

            if not system_prompt.strip():
                raise AIConfigurationError(
                    "System prompt cannot be empty."
                )

            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        response = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return response.content

    # ========================================================
    # Lifecycle
    # ========================================================

    def close(self) -> None:
        """
        Close the AI engine.

        The model server lifecycle remains owned by ModelManager.
        """

        self._closed = True

    def __enter__(self) -> AIEngine:
        if self._closed:
            raise AIError(
                "Cannot reopen a closed AIEngine."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:

        self.close()

    def __repr__(self) -> str:

        status = "ready" if self.is_ready else "unavailable"

        return (
            f"AIEngine("
            f"status={status!r}, "
            f"endpoint={self.endpoint!r})"
        )