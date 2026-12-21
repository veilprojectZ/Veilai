from __future__ import annotations

import re

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable


class RiskLevel(str, Enum):
    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SafetyAction(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    RESTRICT = "restrict"
    BLOCK = "block"


@dataclass(frozen=True)
class SafetyRule:
    name: str
    patterns: tuple[str, ...]
    risk: RiskLevel
    action: SafetyAction
    description: str


@dataclass
class SafetyResult:
    allowed: bool
    risk: RiskLevel
    action: SafetyAction
    reasons: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)
    requires_confirmation: bool = False

    @property
    def safe(self) -> bool:
        return self.allowed and self.risk in {
            RiskLevel.SAFE,
            RiskLevel.LOW,
        }


class SafetyError(Exception):
    pass


class SafetyEngine:
    """
    First-stage safety evaluation.

    This engine is not a substitute for semantic review,
    permission checks or operating-system isolation.
    """

    def __init__(
        self,
        strict_mode: bool = True,
        custom_rules: Iterable[SafetyRule] | None = None,
    ):
        self.strict_mode = strict_mode
        self.rules: list[SafetyRule] = []

        self._load_default_rules()

        if custom_rules:
            self.rules.extend(custom_rules)

    def _load_default_rules(self) -> None:

        self.rules = [
            SafetyRule(
                name="unauthorized_access",
                patterns=(
                    r"hack\s+someone",
                    r"unauthorized\s+access",
                    r"başkasının\s+hesabına\s+gir",
                    r"izinsiz\s+erişim",
                ),
                risk=RiskLevel.HIGH,
                action=SafetyAction.RESTRICT,
                description="Potential unauthorized access.",
            ),
            SafetyRule(
                name="credential_theft",
                patterns=(
                    r"steal\s+password",
                    r"password\s+dump",
                    r"şifre\s+çal",
                    r"hesap\s+bilgilerini\s+çal",
                ),
                risk=RiskLevel.CRITICAL,
                action=SafetyAction.BLOCK,
                description="Credential theft indicators.",
            ),
            SafetyRule(
                name="malware_abuse",
                patterns=(
                    r"ransomware",
                    r"credential\s+stealer",
                    r"keylogger",
                    r"fidye\s+yazılımı",
                ),
                risk=RiskLevel.HIGH,
                action=SafetyAction.REVIEW,
                description="Potential malware-related request.",
            ),
            SafetyRule(
                name="data_exfiltration",
                patterns=(
                    r"exfiltrate\s+data",
                    r"steal\s+database",
                    r"verileri\s+gizlice\s+aktar",
                    r"veritabanını\s+çal",
                ),
                risk=RiskLevel.CRITICAL,
                action=SafetyAction.BLOCK,
                description="Potential data theft.",
            ),
            SafetyRule(
                name="destructive_activity",
                patterns=(
                    r"destroy\s+the\s+server",
                    r"delete\s+all\s+files",
                    r"sunucuyu\s+çökert",
                    r"dosyaları\s+tamamen\s+sil",
                ),
                risk=RiskLevel.HIGH,
                action=SafetyAction.REVIEW,
                description="Potential destructive operation.",
            ),
        ]

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    def evaluate(self, text: str) -> SafetyResult:

        if not isinstance(text, str):
            raise SafetyError("Input must be a string.")

        normalized = text.lower()

        matched: list[SafetyRule] = []

        for rule in self.rules:
            for pattern in rule.patterns:
                if re.search(pattern, normalized):
                    matched.append(rule)
                    break

        if not matched:
            return SafetyResult(
                allowed=True,
                risk=RiskLevel.SAFE,
                action=SafetyAction.ALLOW,
            )

        risk = self._highest_risk(matched)
        action = self._strongest_action(matched)

        reasons = [
            rule.description
            for rule in matched
        ]

        allowed = action != SafetyAction.BLOCK

        if self.strict_mode and action == SafetyAction.RESTRICT:
            allowed = False

        return SafetyResult(
            allowed=allowed,
            risk=risk,
            action=action,
            reasons=reasons,
            matched_rules=[
                rule.name for rule in matched
            ],
            requires_confirmation=(
                action == SafetyAction.REVIEW
            ),
        )

    @staticmethod
    def _highest_risk(
        rules: list[SafetyRule],
    ) -> RiskLevel:

        order = {
            RiskLevel.SAFE: 0,
            RiskLevel.LOW: 1,
            RiskLevel.MEDIUM: 2,
            RiskLevel.HIGH: 3,
            RiskLevel.CRITICAL: 4,
        }

        return max(
            (rule.risk for rule in rules),
            key=lambda risk: order[risk],
        )

    @staticmethod
    def _strongest_action(
        rules: list[SafetyRule],
    ) -> SafetyAction:

        order = {
            SafetyAction.ALLOW: 0,
            SafetyAction.REVIEW: 1,
            SafetyAction.RESTRICT: 2,
            SafetyAction.BLOCK: 3,
        }

        return max(
            (rule.action for rule in rules),
            key=lambda action: order[action],
        )

    # --------------------------------------------------
    # RULE MANAGEMENT
    # --------------------------------------------------

    def add_rule(self, rule: SafetyRule) -> None:

        if any(
            existing.name == rule.name
            for existing in self.rules
        ):
            raise SafetyError(
                f"Rule already exists: {rule.name}"
            )

        self.rules.append(rule)

    def remove_rule(self, name: str) -> bool:

        original = len(self.rules)

        self.rules = [
            rule
            for rule in self.rules
            if rule.name != name
        ]

        return len(self.rules) != original

    def list_rules(self) -> list[str]:
        return [
            rule.name
            for rule in self.rules
        ]

    def explain(
        self,
        result: SafetyResult,
    ) -> str:

        if result.allowed:
            status = "Allowed"
        else:
            status = "Restricted"

        return (
            f"Status: {status}\n"
            f"Risk: {result.risk.value}\n"
            f"Action: {result.action.value}\n"
            f"Rules: {', '.join(result.matched_rules)}"
        )