from __future__ import annotations

import time

from dataclasses import dataclass, field
from typing import Any


class ResponseError(Exception):
    pass


class InvalidResponseError(ResponseError):
    pass


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def normalize(self) -> None:
        self.prompt_tokens = max(0, int(self.prompt_tokens))
        self.completion_tokens = max(
            0,
            int(self.completion_tokens),
        )

        self.total_tokens = (
            self.total_tokens
            or self.prompt_tokens + self.completion_tokens
        )

    def to_dict(self) -> dict[str, int]:
        self.normalize()

        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class VEILResponse:
    content: str
    model: str = "unknown"
    finish_reason: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    request_id: str | None = None
    duration: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    error: str | None = None

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise InvalidResponseError(
                "Response content must be a string."
            )

        if not isinstance(self.usage, TokenUsage):
            raise InvalidResponseError(
                "Usage must be a TokenUsage instance."
            )

        self.usage.normalize()

    @property
    def successful(self) -> bool:
        return self.error is None

    @property
    def empty(self) -> bool:
        return not self.content.strip()

    def __str__(self) -> str:
        return self.content

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "usage": self.usage.to_dict(),
            "request_id": self.request_id,
            "duration": self.duration,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "error": self.error,
            "successful": self.successful,
        }

    @classmethod
    def from_openai(
        cls,
        data: dict[str, Any],
        duration: float = 0.0,
    ) -> "VEILResponse":

        if not isinstance(data, dict):
            raise InvalidResponseError(
                "Model response must be a dictionary."
            )

        choices = data.get("choices")

        if not isinstance(choices, list) or not choices:
            raise InvalidResponseError(
                "Model response has no choices."
            )

        choice = choices[0]

        if not isinstance(choice, dict):
            raise InvalidResponseError(
                "Invalid model choice."
            )

        message = choice.get("message", {})

        if not isinstance(message, dict):
            raise InvalidResponseError(
                "Invalid model message."
            )

        content = message.get("content")

        if not isinstance(content, str):
            raise InvalidResponseError(
                "Model returned invalid content."
            )

        raw_usage = data.get("usage", {})

        if not isinstance(raw_usage, dict):
            raw_usage = {}

        usage = TokenUsage(
            prompt_tokens=raw_usage.get(
                "prompt_tokens", 0
            ),
            completion_tokens=raw_usage.get(
                "completion_tokens", 0
            ),
            total_tokens=raw_usage.get(
                "total_tokens", 0
            ),
        )

        return cls(
            content=content,
            model=data.get("model", "unknown"),
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            request_id=data.get("id"),
            duration=duration,
        )

    @classmethod
    def failure(
        cls,
        message: str,
        model: str = "unknown",
    ) -> "VEILResponse":

        return cls(
            content="",
            model=model,
            error=message,
        )


@dataclass
class StreamChunk:
    content: str
    index: int = 0
    finished: bool = False
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ResponseBuilder:
    """
    Builds and normalizes responses from different model backends.
    """

    def __init__(self, model_name: str = "unknown"):
        self.model_name = model_name
        self._start_time = 0.0
        self._parts: list[str] = []
        self._metadata: dict[str, Any] = {}

    def start(self) -> None:
        self._start_time = time.perf_counter()
        self._parts.clear()
        self._metadata.clear()

    def add_chunk(self, chunk: str) -> None:
        if not isinstance(chunk, str):
            raise InvalidResponseError(
                "Stream chunk must be a string."
            )

        self._parts.append(chunk)

    def set_metadata(
        self,
        key: str,
        value: Any,
    ) -> None:
        self._metadata[key] = value

    def build(self) -> VEILResponse:
        duration = 0.0

        if self._start_time:
            duration = (
                time.perf_counter() - self._start_time
            )

        return VEILResponse(
            content="".join(self._parts),
            model=self.model_name,
            duration=duration,
            metadata=dict(self._metadata),
        )

    def reset(self) -> None:
        self._parts.clear()
        self._metadata.clear()
        self._start_time = 0.0


class ResponseFormatter:

    @staticmethod
    def format_text(response: VEILResponse) -> str:
        return response.content.strip()

    @staticmethod
    def format_debug(response: VEILResponse) -> str:
        return (
            f"Model: {response.model}\n"
            f"Duration: {response.duration:.3f}s\n"
            f"Tokens: {response.usage.total_tokens}\n"
            f"Finish: {response.finish_reason}\n"
            f"Success: {response.successful}\n"
        )

    @staticmethod
    def format_json(
        response: VEILResponse,
    ) -> dict[str, Any]:
        return response.to_dict()