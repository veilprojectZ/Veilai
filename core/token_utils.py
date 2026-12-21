from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


class TokenError(Exception):
    pass


@dataclass(frozen=True)
class TokenEstimate:
    characters: int
    estimated_tokens: int
    method: str = "character_estimation"


@dataclass
class ContextBudget:
    total_tokens: int
    system_tokens: int
    history_tokens: int
    output_tokens: int
    reserve_tokens: int

    @property
    def available_tokens(self) -> int:
        return max(
            0,
            self.total_tokens
            - self.system_tokens
            - self.history_tokens
            - self.output_tokens
            - self.reserve_tokens,
        )


class TokenEstimator:
    """
    Lightweight token estimation.

    Approximation only. Actual tokenizer counts can differ.
    """

    def __init__(
        self,
        chars_per_token: float = 4.0,
    ):
        if chars_per_token <= 0:
            raise TokenError(
                "chars_per_token must be positive."
            )

        self.chars_per_token = chars_per_token

    def estimate(self, text: str) -> TokenEstimate:

        if not isinstance(text, str):
            raise TokenError(
                "Text must be a string."
            )

        characters = len(text)

        tokens = int(
            characters / self.chars_per_token
        )

        if characters:
            tokens = max(1, tokens)

        return TokenEstimate(
            characters=characters,
            estimated_tokens=tokens,
        )

    def estimate_messages(
        self,
        messages: Iterable[dict[str, Any]],
    ) -> int:

        total = 0

        for message in messages:
            if not isinstance(message, dict):
                continue

            role = str(message.get("role", ""))
            content = str(message.get("content", ""))

            total += self.estimate(role).estimated_tokens
            total += self.estimate(content).estimated_tokens

            # Message structure overhead.
            total += 4

        return total


class ContextManager:

    def __init__(
        self,
        context_size: int = 4096,
        max_output_tokens: int = 1024,
        reserve_tokens: int = 256,
        estimator: TokenEstimator | None = None,
    ):

        if context_size <= 0:
            raise TokenError(
                "context_size must be positive."
            )

        if max_output_tokens < 0:
            raise TokenError(
                "max_output_tokens cannot be negative."
            )

        if reserve_tokens < 0:
            raise TokenError(
                "reserve_tokens cannot be negative."
            )

        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.reserve_tokens = reserve_tokens

        self.estimator = (
            estimator or TokenEstimator()
        )

    # --------------------------------------------------
    # BUDGET
    # --------------------------------------------------

    def calculate_budget(
        self,
        system_prompt: str,
        history: list[dict[str, Any]],
    ) -> ContextBudget:

        system_tokens = (
            self.estimator.estimate(
                system_prompt
            ).estimated_tokens
        )

        history_tokens = (
            self.estimator.estimate_messages(
                history
            )
        )

        return ContextBudget(
            total_tokens=self.context_size,
            system_tokens=system_tokens,
            history_tokens=history_tokens,
            output_tokens=self.max_output_tokens,
            reserve_tokens=self.reserve_tokens,
        )

    # --------------------------------------------------
    # HISTORY REDUCTION
    # --------------------------------------------------

    def fit_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

        if not messages:
            return []

        system_messages = [
            message
            for message in messages
            if message.get("role") == "system"
        ]

        other_messages = [
            message
            for message in messages
            if message.get("role") != "system"
        ]

        system_tokens = (
            self.estimator.estimate_messages(
                system_messages
            )
        )

        available = (
            self.context_size
            - system_tokens
            - self.max_output_tokens
            - self.reserve_tokens
        )

        if available <= 0:
            raise TokenError(
                "System prompt exceeds context budget."
            )

        selected = []
        used = 0

        # Preserve the latest messages first.
        for message in reversed(other_messages):

            cost = self.estimator.estimate_messages(
                [message]
            )

            if used + cost > available:
                continue

            selected.append(message)
            used += cost

        selected.reverse()

        return system_messages + selected

    def validate_budget(
        self,
        messages: list[dict[str, Any]],
    ) -> bool:

        total = self.estimator.estimate_messages(
            messages
        )

        required = (
            total
            + self.max_output_tokens
            + self.reserve_tokens
        )

        return required <= self.context_size

    def get_usage(
        self,
        messages: list[dict[str, Any]],
    ) -> dict[str, int]:

        used = self.estimator.estimate_messages(
            messages
        )

        available = max(
            0,
            self.context_size
            - used
            - self.max_output_tokens
            - self.reserve_tokens,
        )

        return {
            "context_size": self.context_size,
            "used_tokens": used,
            "output_reserve": self.max_output_tokens,
            "safety_reserve": self.reserve_tokens,
            "available_tokens": available,
        }

    def truncate_text(
        self,
        text: str,
        max_tokens: int,
    ) -> str:

        if max_tokens <= 0:
            return ""

        max_chars = int(
            max_tokens * self.estimator.chars_per_token
        )

        if len(text) <= max_chars:
            return text

        return text[:max_chars].rstrip()