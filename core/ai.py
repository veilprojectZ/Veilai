
from __future__ import annotations

import json
import logging
import time
import uuid

from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================
# EXCEPTIONS
# ============================================================

class AIError(Exception):
    """Base exception for VEIL AI errors."""


class AIConnectionError(AIError):
    """The model server could not be reached."""


class AIResponseError(AIError):
    """The model returned an invalid response."""


class AIConfigurationError(AIError):
    """The AI engine configuration is invalid."""


class AIRequestError(AIError):
    """The model rejected a request."""


class AIStreamError(AIError):
    """An error occurred while receiving streamed output."""


# ============================================================
# RESPONSE MODEL
# ============================================================

@dataclass(frozen=True)
class AIResponse:
    content: str
    model: str = "unknown"
    finish_reason: str | None = None

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    created_at: float = field(default_factory=time.time)
    duration: float = 0.0

    request_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def successful(self) -> bool:
        return bool(self.content.strip())

    @property
    def token_usage(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "created_at": self.created_at,
            "duration": self.duration,
            "request_id": self.request_id,
            "metadata": dict(self.metadata),
        }


# ============================================================
# ENGINE
# ============================================================

class AIEngine:
    """
    VEIL model communication layer.

    Responsibilities:
        - OpenAI-compatible API communication
        - Request validation
        - Retry and timeout handling
        - Streaming responses
        - Response parsing
        - Token usage extraction
        - Connection lifecycle management

    Reasoning and task planning are handled by ReasoningEngine.
    """

    def __init__(
        self,
        config: Any,
        model_manager: Any,
        timeout: float = 180.0,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        logger: logging.Logger | None = None,
    ):
        self.config = config
        self.model_manager = model_manager

        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.retry_delay = float(retry_delay)

        if self.timeout <= 0:
            raise AIConfigurationError(
                "Timeout must be greater than zero."
            )

        if self.max_retries < 0:
            raise AIConfigurationError(
                "max_retries cannot be negative."
            )

        if self.retry_delay < 0:
            raise AIConfigurationError(
                "retry_delay cannot be negative."
            )

        self.logger = logger or logging.getLogger(
            "veilai.ai"
        )

        self._closed = False
        self._lock = RLock()

        self._total_requests = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._stream_requests = 0

    # --------------------------------------------------------
    # PROPERTIES
    # --------------------------------------------------------

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_ready(self) -> bool:
        return (
            not self._closed
            and self.model_manager.is_running
        )

    @property
    def model_name(self) -> str:
        try:
            path = self.config.model.path
            return getattr(path, "stem", str(path))
        except Exception:
            return "unknown"

    @property
    def server_url(self) -> str:
        try:
            return self.model_manager.server_url.rstrip("/")
        except Exception as exc:
            raise AIConfigurationError(
                f"Could not determine model server URL: {exc}"
            ) from exc

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    def _ensure_open(self) -> None:
        if self._closed:
            raise AIConfigurationError(
                "AIEngine is closed."
            )

    def _ensure_server(self) -> None:
        self._ensure_open()

        if not self.model_manager.is_running:
            raise AIConnectionError(
                "The VEIL model server is not running."
            )

    @staticmethod
    def _validate_messages(
        messages: list[dict[str, Any]],
    ) -> list[dict[str, str]]:

        if not isinstance(messages, list):
            raise AIConfigurationError(
                "Messages must be a list."
            )

        if not messages:
            raise AIConfigurationError(
                "At least one message is required."
            )

        valid_roles = {
            "system",
            "user",
            "assistant",
        }

        validated: list[dict[str, str]] = []

        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                raise AIConfigurationError(
                    f"Message {index} must be a dictionary."
                )

            role = message.get("role")
            content = message.get("content")

            if role not in valid_roles:
                raise AIConfigurationError(
                    f"Invalid role in message {index}: {role!r}"
                )

            if not isinstance(content, str):
                raise AIConfigurationError(
                    f"Message {index} content must be a string."
                )

            if not content.strip():
                raise AIConfigurationError(
                    f"Message {index} cannot be empty."
                )

            validated.append({
                "role": role,
                "content": content,
            })

        return validated

    # --------------------------------------------------------
    # REQUEST BUILDING
    # --------------------------------------------------------

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:

        model_config = self.config.model

        effective_temperature = (
            model_config.temperature
            if temperature is None
            else temperature
        )

        effective_max_tokens = (
            model_config.max_tokens
            if max_tokens is None
            else max_tokens
        )

        if (
            isinstance(effective_temperature, bool)
            or not isinstance(effective_temperature, (int, float))
            or not 0.0 <= effective_temperature <= 2.0
        ):
            raise AIConfigurationError(
                "Temperature must be between 0.0 and 2.0."
            )

        if (
            isinstance(effective_max_tokens, bool)
            or not isinstance(effective_max_tokens, int)
            or effective_max_tokens < 1
        ):
            raise AIConfigurationError(
                "max_tokens must be a positive integer."
            )

        if effective_max_tokens > model_config.context_size:
            raise AIConfigurationError(
                "max_tokens cannot exceed the model context size."
            )

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": float(effective_temperature),
            "top_p": model_config.top_p,
            "max_tokens": effective_max_tokens,
            "stream": stream,
        }

        # llama.cpp supports these generation parameters.
        # Keep them configurable through VEIL's ModelConfig.
        if getattr(model_config, "top_k", None) is not None:
            payload["top_k"] = model_config.top_k

        if getattr(
            model_config,
            "repeat_penalty",
            None,
        ) is not None:
            payload["repeat_penalty"] = (
                model_config.repeat_penalty
            )

        return payload

    def _build_request(
        self,
        payload: dict[str, Any],
    ) -> Request:

        url = (
            self.server_url
            + "/v1/chat/completions"
        )

        request_id = uuid.uuid4().hex

        body = json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

        return Request(
            url=url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Accept": (
                    "text/event-stream"
                    if payload.get("stream")
                    else "application/json"
                ),
                "User-Agent": "VEIL-AI/0.2",
                "X-Request-ID": request_id,
            },
            method="POST",
        )

    # --------------------------------------------------------
    # HTTP ERROR HANDLING
    # --------------------------------------------------------

    @staticmethod
    def _read_http_error(
        error: HTTPError,
    ) -> str:

        try:
            raw = error.read().decode(
                "utf-8",
                errors="replace",
            )

            try:
                parsed = json.loads(raw)

                if isinstance(parsed, dict):
                    detail = parsed.get("error", parsed)
                    return str(detail)

            except json.JSONDecodeError:
                pass

            return raw[:2000] or str(error)

        except Exception:
            return str(error)

    @staticmethod
    def _is_retryable_http_error(
        error: HTTPError,
    ) -> bool:

        return error.code in {
            408,
            425,
            429,
            500,
            502,
            503,
            504,
        }

    # --------------------------------------------------------
    # REQUEST EXECUTION
    # --------------------------------------------------------

    def _send_request(
        self,
        payload: dict[str, Any],
    ) -> dict[str, Any]:

        self._ensure_server()

        request = self._build_request(payload)

        last_error: Exception | None = None

        for attempt in range(
            self.max_retries + 1
        ):
            try:
                with urlopen(
                    request,
                    timeout=self.timeout,
                ) as response:

                    raw = response.read().decode(
                        "utf-8",
                        errors="replace",
                    )

                try:
                    result = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise AIResponseError(
                        "The model returned invalid JSON."
                    ) from exc

                if not isinstance(result, dict):
                    raise AIResponseError(
                        "The model response must be a JSON object."
                    )

                return result

            except HTTPError as exc:
                detail = self._read_http_error(exc)

                if (
                    self._is_retryable_http_error(exc)
                    and attempt < self.max_retries
                ):
                    last_error = exc

                    self.logger.warning(
                        "Temporary HTTP error %s. Retry %s/%s.",
                        exc.code,
                        attempt + 1,
                        self.max_retries,
                    )

                    time.sleep(
                        self.retry_delay * (2 ** attempt)
                    )

                    continue

                raise AIRequestError(
                    f"Model server returned HTTP {exc.code}: {detail}"
                ) from exc

            except (URLError, TimeoutError, OSError) as exc:
                last_error = exc

                if attempt < self.max_retries:
                    self.logger.warning(
                        "Model connection failed. Retry %s/%s: %s",
                        attempt + 1,
                        self.max_retries,
                        exc,
                    )

                    time.sleep(
                        self.retry_delay * (2 ** attempt)
                    )

                    continue

                break

        raise AIConnectionError(
            f"Could not communicate with the model server: {last_error}"
        ) from last_error

    # --------------------------------------------------------
    # RESPONSE PARSING
    # --------------------------------------------------------

    def _parse_response(
        self,
        data: dict[str, Any],
        duration: float,
    ) -> AIResponse:

        try:
            choices = data.get("choices")

            if not isinstance(choices, list) or not choices:
                raise AIResponseError(
                    "Response does not contain any choices."
                )

            choice = choices[0]

            if not isinstance(choice, dict):
                raise AIResponseError(
                    "Invalid response choice."
                )

            message = choice.get("message", {})

            if not isinstance(message, dict):
                raise AIResponseError(
                    "Invalid response message."
                )

            content = message.get("content")

            if not isinstance(content, str):
                raise AIResponseError(
                    "Response content is missing or invalid."
                )

            usage = data.get("usage") or {}

            if not isinstance(usage, dict):
                usage = {}

            prompt_tokens = int(
                usage.get("prompt_tokens", 0) or 0
            )

            completion_tokens = int(
                usage.get("completion_tokens", 0) or 0
            )

            total_tokens = int(
                usage.get("total_tokens", 0) or 0
            )

            if total_tokens == 0:
                total_tokens = (
                    prompt_tokens + completion_tokens
                )

            metadata = {
                "id": data.get("id"),
                "object": data.get("object"),
                "created": data.get("created"),
                "system_fingerprint": data.get(
                    "system_fingerprint"
                ),
            }

            return AIResponse(
                content=content,
                model=data.get(
                    "model",
                    self.model_name,
                ),
                finish_reason=choice.get(
                    "finish_reason"
                ),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                duration=duration,
                request_id=data.get("id"),
                metadata=metadata,
            )

        except AIResponseError:
            raise

        except (TypeError, ValueError, KeyError) as exc:
            raise AIResponseError(
                f"Could not parse model response: {exc}"
            ) from exc

    # --------------------------------------------------------
    # CHAT
    # --------------------------------------------------------

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AIResponse:

        validated = self._validate_messages(
            messages
        )

        payload = self._build_payload(
            validated,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        started_at = time.perf_counter()

        with self._lock:
            self._total_requests += 1

        try:
            data = self._send_request(payload)

            duration = (
                time.perf_counter() - started_at
            )

            result = self._parse_response(
                data,
                duration,
            )

            if not result.content.strip():
                raise AIResponseError(
                    "The model returned an empty response."
                )

            with self._lock:
                self._successful_requests += 1

            return result

        except Exception:
            with self._lock:
                self._failed_requests += 1

            raise

    # --------------------------------------------------------
    # STREAM PARSING
    # --------------------------------------------------------

    @staticmethod
    def _extract_stream_content(
        data: dict[str, Any],
    ) -> tuple[str, str | None]:

        choices = data.get("choices")

        if not isinstance(choices, list) or not choices:
            return "", None

        choice = choices[0]

        if not isinstance(choice, dict):
            return "", None

        delta = choice.get("delta") or {}

        if not isinstance(delta, dict):
            return "", choice.get("finish_reason")

        content = delta.get("content", "")

        if content is None:
            content = ""

        if not isinstance(content, str):
            raise AIStreamError(
                "Stream content must be a string."
            )

        return (
            content,
            choice.get("finish_reason"),
        )

    # --------------------------------------------------------
    # STREAM
    # --------------------------------------------------------

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:

        validated = self._validate_messages(
            messages
        )

        payload = self._build_payload(
            validated,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        self._ensure_server()

        request = self._build_request(payload)

        with self._lock:
            self._total_requests += 1
            self._stream_requests += 1

        received_content = False

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:

                for raw_line in response:
                    if self._closed:
                        raise AIStreamError(
                            "AIEngine was closed during streaming."
                        )

                    line = raw_line.decode(
                        "utf-8",
                        errors="replace",
                    ).strip()

                    if not line:
                        continue

                    if not line.startswith("data:"):
                        continue

                    data_text = line[5:].strip()

                    if data_text == "[DONE]":
                        break

                    try:
                        data = json.loads(data_text)
                    except json.JSONDecodeError:
                        self.logger.warning(
                            "Ignoring malformed SSE data."
                        )
                        continue

                    if not isinstance(data, dict):
                        continue

                    content, finish_reason = (
                        self._extract_stream_content(data)
                    )

                    if content:
                        received_content = True
                        yield content

                    if finish_reason:
                        break

            if not received_content:
                raise AIStreamError(
                    "The model stream completed without content."
                )

            with self._lock:
                self._successful_requests += 1

        except HTTPError as exc:
            with self._lock:
                self._failed_requests += 1

            detail = self._read_http_error(exc)

            raise AIRequestError(
                f"Streaming HTTP error {exc.code}: {detail}"
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            with self._lock:
                self._failed_requests += 1

            raise AIConnectionError(
                f"Streaming connection failed: {exc}"
            ) from exc

        except Exception:
            with self._lock:
                self._failed_requests += 1
            raise

    # --------------------------------------------------------
    # CONVENIENCE API
    # --------------------------------------------------------

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> AIResponse:

        if not isinstance(prompt, str) or not prompt.strip():
            raise AIConfigurationError(
                "Prompt cannot be empty."
            )

        messages: list[dict[str, str]] = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        return self.chat(messages)

    def ask_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> Iterator[str]:

        if not isinstance(prompt, str) or not prompt.strip():
            raise AIConfigurationError(
                "Prompt cannot be empty."
            )

        messages: list[dict[str, str]] = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        yield from self.stream(messages)

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    def get_statistics(self) -> dict[str, int]:
        with self._lock:
            return {
                "total_requests": self._total_requests,
                "successful_requests": (
                    self._successful_requests
                ),
                "failed_requests": self._failed_requests,
                "stream_requests": self._stream_requests,
            }

    def reset_statistics(self) -> None:
        with self._lock:
            self._total_requests = 0
            self._successful_requests = 0
            self._failed_requests = 0
            self._stream_requests = 0

    # --------------------------------------------------------
    # LIFECYCLE
    # --------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def __enter__(self) -> "AIEngine":
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()
