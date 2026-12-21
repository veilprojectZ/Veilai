
from __future__ import annotations

import re
import time
import uuid

from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from typing import Any, Callable, Iterable

from .prompts import PromptConfig, PromptManager
from .response import (
    VEILResponse,
    ResponseBuilder,
    StreamChunk,
)
from .safety import (
    SafetyEngine,
    SafetyResult,
    SafetyAction,
    RiskLevel,
)
from .token_utils import ContextManager


# ============================================================
# EXCEPTIONS
# ============================================================

class ReasoningError(Exception):
    """Base exception for the VEIL reasoning system."""


class InvalidRequestError(ReasoningError):
    """Raised when a user request is invalid."""


class PlanningError(ReasoningError):
    """Raised when a task plan cannot be created."""


class ContextPreparationError(ReasoningError):
    """Raised when a request cannot fit into the model context."""


class SafetyApprovalRequired(ReasoningError):
    """Raised when explicit approval is required."""


class ModelExecutionError(ReasoningError):
    """Raised when model execution fails."""


# ============================================================
# ENUMS
# ============================================================

class TaskType(str, Enum):
    GENERAL = "general"
    PROGRAMMING = "programming"
    EXPLANATION = "explanation"
    CYBERSECURITY = "cybersecurity"
    ANALYSIS = "analysis"
    RESEARCH = "research"
    WRITING = "writing"
    UNKNOWN = "unknown"


class TaskIntent(str, Enum):
    QUESTION = "question"
    CREATE = "create"
    DEBUG = "debug"
    EXPLAIN = "explain"
    ANALYZE = "analyze"
    COMPARE = "compare"
    SUMMARIZE = "summarize"
    PLAN = "plan"
    RECOMMEND = "recommend"
    CONVERT = "convert"
    GENERAL = "general"


class Complexity(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


class OutputFormat(str, Enum):
    TEXT = "text"
    CODE = "code"
    STEPS = "steps"
    TABLE = "table"
    JSON = "json"
    REPORT = "report"


class TaskStatus(str, Enum):
    CREATED = "created"
    ANALYZED = "analyzed"
    WAITING_APPROVAL = "waiting_approval"
    BLOCKED = "blocked"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ReasoningConfig:
    language: str = "tr"

    context_size: int = 4096
    max_output_tokens: int = 1024

    max_input_chars: int = 25000
    max_history_messages: int = 20
    max_plan_steps: int = 12

    enable_task_classification: bool = True
    enable_task_planning: bool = True
    enable_constraint_detection: bool = True
    enable_context_validation: bool = True
    enable_response_validation: bool = True

    require_approval_for_review: bool = True

    def __post_init__(self):
        if self.context_size <= 0:
            raise ValueError("context_size must be positive.")

        if self.max_output_tokens <= 0:
            raise ValueError(
                "max_output_tokens must be positive."
            )

        if self.max_input_chars <= 0:
            raise ValueError(
                "max_input_chars must be positive."
            )

        if self.max_history_messages < 0:
            raise ValueError(
                "max_history_messages cannot be negative."
            )

        if self.max_plan_steps <= 0:
            raise ValueError(
                "max_plan_steps must be positive."
            )


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class RequestAnalysis:
    original_text: str

    task_type: TaskType
    intent: TaskIntent
    complexity: Complexity
    output_format: OutputFormat

    language: str
    confidence: float

    task_scores: dict[str, float] = field(
        default_factory=dict
    )

    signals: list[str] = field(
        default_factory=list
    )

    constraints: list[str] = field(
        default_factory=list
    )

    missing_information: list[str] = field(
        default_factory=list
    )

    estimated_subtasks: int = 1
    should_clarify: bool = False

    created_at: float = field(
        default_factory=time.time
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type.value,
            "intent": self.intent.value,
            "complexity": self.complexity.value,
            "output_format": self.output_format.value,
            "language": self.language,
            "confidence": self.confidence,
            "task_scores": self.task_scores,
            "signals": self.signals,
            "constraints": self.constraints,
            "missing_information": self.missing_information,
            "estimated_subtasks": self.estimated_subtasks,
            "should_clarify": self.should_clarify,
            "created_at": self.created_at,
        }


@dataclass
class PlanStep:
    step_id: str
    title: str
    objective: str

    dependencies: list[str] = field(
        default_factory=list
    )

    status: StepStatus = StepStatus.PENDING

    result: str | None = None

    created_at: float = field(
        default_factory=time.time
    )

    completed_at: float | None = None

    def complete(self, result: str | None = None):
        self.status = StepStatus.COMPLETED
        self.result = result
        self.completed_at = time.time()

    def fail(self, reason: str):
        self.status = StepStatus.FAILED
        self.result = reason
        self.completed_at = time.time()

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "title": self.title,
            "objective": self.objective,
            "dependencies": list(self.dependencies),
            "status": self.status.value,
            "result": self.result,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }


@dataclass
class TaskPlan:
    task_id: str
    original_input: str

    task_type: TaskType
    status: TaskStatus

    # Compatibility with the previous reasoning.py API.
    steps: list[str] = field(default_factory=list)

    step_details: list[PlanStep] = field(
        default_factory=list
    )

    analysis: RequestAnalysis | None = None
    safety: SafetyResult | None = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    created_at: float = field(
        default_factory=time.time
    )

    started_at: float | None = None
    completed_at: float | None = None

    def start(self):
        self.status = TaskStatus.RUNNING
        self.started_at = time.time()

    def complete(self):
        self.status = TaskStatus.COMPLETED
        self.completed_at = time.time()

        for step in self.step_details:
            if step.status in {
                StepStatus.PENDING,
                StepStatus.RUNNING,
            }:
                step.complete()

    def fail(self, reason: str):
        self.status = TaskStatus.FAILED
        self.completed_at = time.time()
        self.metadata["failure_reason"] = reason

        for step in self.step_details:
            if step.status == StepStatus.RUNNING:
                step.fail(reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "original_input": self.original_input,
            "task_type": self.task_type.value,
            "status": self.status.value,
            "steps": list(self.steps),
            "step_details": [
                step.to_dict()
                for step in self.step_details
            ],
            "analysis": (
                self.analysis.to_dict()
                if self.analysis
                else None
            ),
            "metadata": self.metadata,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


@dataclass
class CoreResult:
    response: VEILResponse | None
    plan: TaskPlan
    safety: SafetyResult

    context_usage: dict[str, int] = field(
        default_factory=dict
    )

    analysis: RequestAnalysis | None = None

    @property
    def successful(self) -> bool:
        return (
            self.response is not None
            and self.response.successful
            and self.plan.status == TaskStatus.COMPLETED
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "successful": self.successful,
            "response": (
                self.response.to_dict()
                if self.response
                else None
            ),
            "plan": self.plan.to_dict(),
            "context_usage": self.context_usage,
            "analysis": (
                self.analysis.to_dict()
                if self.analysis
                else None
            ),
        }


@dataclass
class ReasoningStatistics:
    total_tasks: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    blocked_tasks: int = 0
    approval_requests: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "total_tasks": self.total_tasks,
            "completed_tasks": self.completed_tasks,
            "failed_tasks": self.failed_tasks,
            "blocked_tasks": self.blocked_tasks,
            "approval_requests": self.approval_requests,
        }


# ============================================================
# REQUEST NORMALIZATION
# ============================================================

class RequestNormalizer:
    """
    Normalizes requests without changing their meaning.
    """

    @staticmethod
    def normalize(text: str) -> str:
        if not isinstance(text, str):
            raise InvalidRequestError(
                "Request must be a string."
            )

        text = text.replace("\x00", "")
        text = text.strip()

        # Normalize repeated spaces while preserving newlines.
        lines = [
            re.sub(r"[ \t]+", " ", line).strip()
            for line in text.splitlines()
        ]

        return "\n".join(lines).strip()

    @staticmethod
    def word_count(text: str) -> int:
        return len(
            re.findall(r"\b[\w'-]+\b", text)
        )

    @staticmethod
    def sentence_count(text: str) -> int:
        parts = re.split(r"[.!?]+\s*", text.strip())

        return len([
            part
            for part in parts
            if part.strip()
        ])


# ============================================================
# TASK CLASSIFIER
# ============================================================

class TaskClassifier:
    """
    Heuristic request classifier.

    It generates classification signals and confidence values.
    It does not replace Llama's semantic understanding.
    """

    KEYWORDS: dict[TaskType, tuple[str, ...]] = {
        TaskType.PROGRAMMING: (
            "python",
            "javascript",
            "typescript",
            "java",
            "rust",
            "golang",
            "programming",
            "programlama",
            "kod yaz",
            "kodunu yaz",
            "function",
            "fonksiyon",
            "class",
            "api",
            "sql",
            "debug",
            "exception",
            "bug fix",
            "hata düzelt",
            "algoritma",
            "library",
            "kütüphane",
            "framework",
        ),

        TaskType.EXPLANATION: (
            "explain",
            "açıkla",
            "anlat",
            "nedir",
            "ne demek",
            "how does",
            "nasıl çalışır",
            "nasıl işler",
            "what is",
            "tanımla",
            "öğret",
            "öğrenmek istiyorum",
        ),

        TaskType.CYBERSECURITY: (
            "cybersecurity",
            "siber güvenlik",
            "penetration test",
            "pentest",
            "vulnerability",
            "zafiyet",
            "güvenlik açığı",
            "firewall",
            "network security",
            "ağ güvenliği",
            "malware analysis",
            "zararlı yazılım analizi",
            "security audit",
            "güvenlik denetimi",
            "threat model",
            "tehdit modeli",
        ),

        TaskType.ANALYSIS: (
            "analyze",
            "analysis",
            "analiz et",
            "analiz",
            "değerlendir",
            "incele",
            "karşılaştır",
            "compare",
            "evaluate",
            "araştır ve değerlendir",
            "neden",
            "sebebi",
            "kıyasla",
        ),

        TaskType.RESEARCH: (
            "research",
            "araştır",
            "kaynak bul",
            "bilgi topla",
            "literature review",
            "dokümantasyon",
            "documentation",
            "güncel bilgi",
            "kaynakları incele",
        ),

        TaskType.WRITING: (
            "write",
            "yaz",
            "hazırla",
            "oluştur",
            "draft",
            "metin oluştur",
            "makale",
            "rapor yaz",
            "duyuru",
            "açıklama metni",
            "çevir",
            "translate",
        ),
    }

    def analyze(
        self,
        text: str,
        default_language: str = "tr",
        has_history: bool = False,
    ) -> RequestAnalysis:

        normalized = text.casefold()

        scores: dict[TaskType, float] = {
            task_type: 0.0
            for task_type in self.KEYWORDS
        }

        matched_signals: list[str] = []

        for task_type, keywords in self.KEYWORDS.items():
            for keyword in keywords:
                if keyword in normalized:
                    weight = (
                        2.0
                        if " " in keyword
                        else 1.0
                    )

                    scores[task_type] += weight
                    matched_signals.append(
                        f"{task_type.value}:{keyword}"
                    )

        task_type = self._select_primary_type(scores)

        total_score = sum(scores.values())
        highest_score = max(scores.values(), default=0.0)

        confidence = (
            highest_score / total_score
            if total_score > 0
            else 0.25
        )

        confidence = min(
            1.0,
            max(0.0, confidence),
        )

        intent = self._detect_intent(normalized)

        complexity, subtasks = (
            self._estimate_complexity(text)
        )

        output_format = self._detect_output_format(
            normalized
        )

        language = self._detect_language(
            text,
            default_language,
        )

        constraints = self._extract_constraints(
            text
        )

        missing = self._detect_missing_information(
            normalized,
            has_history,
        )

        return RequestAnalysis(
            original_text=text,
            task_type=task_type,
            intent=intent,
            complexity=complexity,
            output_format=output_format,
            language=language,
            confidence=confidence,
            task_scores={
                key.value: value
                for key, value in scores.items()
            },
            signals=matched_signals,
            constraints=constraints,
            missing_information=missing,
            estimated_subtasks=subtasks,
            should_clarify=bool(missing),
        )

    def classify(self, text: str) -> TaskType:
        """
        Compatibility method retained from v1.
        """
        return self.analyze(text).task_type

    @staticmethod
    def _select_primary_type(
        scores: dict[TaskType, float],
    ) -> TaskType:

        if not scores or max(scores.values()) <= 0:
            return TaskType.GENERAL

        # Stable ordering makes ties deterministic.
        return max(
            scores,
            key=lambda item: scores[item],
        )

    @staticmethod
    def _detect_intent(text: str) -> TaskIntent:

        groups = [
            (
                TaskIntent.DEBUG,
                (
                    "debug",
                    "debugging",
                    "hata düzelt",
                    "bug fix",
                    "sorunu çöz",
                    "çalışmıyor",
                    "error",
                    "exception",
                    "traceback",
                ),
            ),
            (
                TaskIntent.CREATE,
                (
                    "oluştur",
                    "create",
                    "build",
                    "geliştir",
                    "develop",
                    "yaz",
                    "hazırla",
                    "implement",
                    "kodla",
                ),
            ),
            (
                TaskIntent.COMPARE,
                (
                    "karşılaştır",
                    "compare",
                    "kıyasla",
                    "farkları",
                    "hangisi daha",
                ),
            ),
            (
                TaskIntent.SUMMARIZE,
                (
                    "özetle",
                    "summarize",
                    "summary",
                    "kısaca anlat",
                    "özet çıkar",
                ),
            ),
            (
                TaskIntent.EXPLAIN,
                (
                    "açıkla",
                    "explain",
                    "anlat",
                    "nedir",
                    "nasıl çalışır",
                    "what is",
                    "why does",
                ),
            ),
            (
                TaskIntent.ANALYZE,
                (
                    "analiz et",
                    "analyze",
                    "incele",
                    "değerlendir",
                    "evaluate",
                ),
            ),
            (
                TaskIntent.PLAN,
                (
                    "planla",
                    "plan oluştur",
                    "roadmap",
                    "yol haritası",
                    "adımları belirle",
                ),
            ),
            (
                TaskIntent.RECOMMEND,
                (
                    "öner",
                    "recommend",
                    "tavsiye",
                    "en iyi seçenek",
                ),
            ),
            (
                TaskIntent.CONVERT,
                (
                    "dönüştür",
                    "convert",
                    "çevir",
                    "formatla",
                ),
            ),
        ]

        for intent, keywords in groups:
            if any(
                keyword in text
                for keyword in keywords
            ):
                return intent

        if "?" in text or any(
            text.startswith(prefix)
            for prefix in (
                "kim ",
                "ne ",
                "nasıl ",
                "neden ",
                "hangi ",
                "when ",
                "what ",
                "how ",
                "why ",
                "which ",
            )
        ):
            return TaskIntent.QUESTION

        return TaskIntent.GENERAL

    @staticmethod
    def _detect_output_format(
        text: str,
    ) -> OutputFormat:

        if any(
            word in text
            for word in (
                "json",
                "json format",
                "json olarak",
            )
        ):
            return OutputFormat.JSON

        if any(
            word in text
            for word in (
                "tablo",
                "table",
                "karşılaştırma tablosu",
            )
        ):
            return OutputFormat.TABLE

        if any(
            word in text
            for word in (
                "kod",
                "code",
                "script",
                "fonksiyon",
                "function",
            )
        ):
            return OutputFormat.CODE

        if any(
            word in text
            for word in (
                "rapor",
                "report",
                "detaylı inceleme",
            )
        ):
            return OutputFormat.REPORT

        if any(
            word in text
            for word in (
                "adım adım",
                "step by step",
                "adımlar",
                "steps",
                "talimatlar",
            )
        ):
            return OutputFormat.STEPS

        return OutputFormat.TEXT

    @staticmethod
    def _detect_language(
        text: str,
        default_language: str,
    ) -> str:

        turkish_chars = set("çğıöşüÇĞİÖŞÜ")

        if any(
            character in turkish_chars
            for character in text
        ):
            return "tr"

        turkish_words = {
            "ve", "bir", "için", "nasıl",
            "neden", "hangi", "ben", "istiyorum",
            "yap", "olacak", "değil",
        }

        words = set(text.casefold().split())

        if words.intersection(turkish_words):
            return "tr"

        return (
            default_language
            if default_language
            else "en"
        )

    @staticmethod
    def _estimate_complexity(
        text: str,
    ) -> tuple[Complexity, int]:

        words = RequestNormalizer.word_count(text)
        sentences = RequestNormalizer.sentence_count(text)

        conjunctions = (
            " ayrıca ",
            " bunun yanında ",
            " ve ",
            " ardından ",
            " sonra ",
            " ayrıca olarak ",
            " and ",
            " then ",
            " also ",
            " additionally ",
            " after that ",
        )

        normalized = f" {text.casefold()} "

        conjunction_count = sum(
            normalized.count(item)
            for item in conjunctions
        )

        list_items = len(
            re.findall(
                r"(?m)^\s*(?:[-*]|\d+[.)])\s+",
                text,
            )
        )

        score = 0

        if words > 100:
            score += 1

        if words > 250:
            score += 2

        if sentences > 4:
            score += 1

        if sentences > 10:
            score += 2

        if conjunction_count >= 2:
            score += 1

        if list_items >= 3:
            score += 1

        subtasks = max(
            1,
            min(
                12,
                1
                + conjunction_count
                + list_items,
            ),
        )

        if score >= 4:
            return Complexity.COMPLEX, subtasks

        if score >= 2:
            return Complexity.MODERATE, subtasks

        return Complexity.SIMPLE, subtasks

    @staticmethod
    def _extract_constraints(
        text: str,
    ) -> list[str]:

        if not text.strip():
            return []

        markers = (
            "sadece",
            "yalnızca",
            "mutlaka",
            "olmalı",
            "olmasın",
            "kullanma",
            "kullan",
            "istemiyorum",
            "zorunda",
            "en fazla",
            "en az",
            "without",
            "only",
            "must",
            "should",
            "do not",
            "don't",
            "avoid",
            "at least",
            "at most",
        )

        constraints: list[str] = []

        for line in text.splitlines():
            normalized = line.casefold()

            if any(
                marker in normalized
                for marker in markers
            ):
                value = line.strip()

                if value and value not in constraints:
                    constraints.append(value)

        return constraints[:20]

    @staticmethod
    def _detect_missing_information(
        text: str,
        has_history: bool,
    ) -> list[str]:

        if has_history:
            return []

        references = (
            "bunu",
            "şunu",
            "bunun",
            "şunun",
            "oradaki",
            "the above",
            "this",
            "that",
            "it",
        )

        has_reference = any(
            re.search(
                rf"\b{re.escape(word)}\b",
                text,
            )
            for word in references
        )

        word_count = RequestNormalizer.word_count(
            text
        )

        if has_reference and word_count <= 8:
            return [
                "The request may refer to missing context."
            ]

        return []


# ============================================================
# TASK PLANNER
# ============================================================

class TaskPlanner:
    """
    Creates an explicit execution plan.

    These steps describe the workflow. They are not a hidden
    chain-of-thought transcript.
    """

    WORKFLOWS: dict[TaskType, list[tuple[str, str]]] = {
        TaskType.GENERAL: [
            (
                "Understand request",
                "Identify the actual question or desired outcome.",
            ),
            (
                "Prepare response",
                "Select relevant information and answer directly.",
            ),
            (
                "Validate result",
                "Check that the response addresses the request.",
            ),
        ],

        TaskType.PROGRAMMING: [
            (
                "Understand requirements",
                "Identify language, expected behavior and constraints.",
            ),
            (
                "Design implementation",
                "Choose a suitable structure and implementation approach.",
            ),
            (
                "Implement solution",
                "Generate code matching the specified requirements.",
            ),
            (
                "Review implementation",
                "Check edge cases, errors, security and compatibility.",
            ),
            (
                "Prepare usage instructions",
                "Explain how to install, run and test the code.",
            ),
        ],

        TaskType.EXPLANATION: [
            (
                "Identify topic",
                "Determine the concept and required explanation depth.",
            ),
            (
                "Build explanation",
                "Explain the subject in a progressive structure.",
            ),
            (
                "Check understanding",
                "Add examples or clarify important distinctions.",
            ),
        ],

        TaskType.CYBERSECURITY: [
            (
                "Identify security objective",
                "Determine whether the request concerns defense, analysis or a lab.",
            ),
            (
                "Evaluate safety",
                "Check authorization, risk and potential impact.",
            ),
            (
                "Select safe approach",
                "Prioritize defensive, educational and controlled methods.",
            ),
            (
                "Prepare technical response",
                "Provide relevant security information within safe boundaries.",
            ),
        ],

        TaskType.ANALYSIS: [
            (
                "Define subject",
                "Identify the object and scope of analysis.",
            ),
            (
                "Separate evidence",
                "Distinguish facts, assumptions and unknowns.",
            ),
            (
                "Evaluate information",
                "Assess the relevant factors and their relationships.",
            ),
            (
                "Present findings",
                "Provide conclusions and explain their limitations.",
            ),
        ],

        TaskType.RESEARCH: [
            (
                "Define research question",
                "Determine what information is required.",
            ),
            (
                "Identify source requirements",
                "Determine whether current or external sources are needed.",
            ),
            (
                "Evaluate information",
                "Consider source quality, relevance and freshness.",
            ),
            (
                "Synthesize findings",
                "Combine the available evidence into a coherent answer.",
            ),
        ],

        TaskType.WRITING: [
            (
                "Identify audience",
                "Determine the intended reader and communication purpose.",
            ),
            (
                "Define style",
                "Select tone, format and length.",
            ),
            (
                "Create draft",
                "Produce the requested written content.",
            ),
            (
                "Review draft",
                "Check clarity, consistency and completeness.",
            ),
        ],

        TaskType.UNKNOWN: [
            (
                "Identify missing information",
                "Determine what prevents reliable task execution.",
            ),
            (
                "Prepare clarification",
                "Ask for essential missing details.",
            ),
        ],
    }

    def create_plan(
        self,
        task_id: str,
        text: str,
        task_type: TaskType,
        safety: SafetyResult,
        analysis: RequestAnalysis | None = None,
        max_steps: int = 12,
    ) -> TaskPlan:

        if not isinstance(task_type, TaskType):
            raise PlanningError(
                "Invalid task type."
            )

        workflow = self.WORKFLOWS.get(
            task_type,
            self.WORKFLOWS[TaskType.GENERAL],
        )

        if analysis and analysis.complexity == Complexity.COMPLEX:
            workflow = [
                (
                    "Decompose task",
                    "Divide the request into manageable objectives.",
                )
            ] + workflow

        workflow = workflow[:max_steps]

        details: list[PlanStep] = []
        previous_id: str | None = None

        for index, (title, objective) in enumerate(
            workflow,
            start=1,
        ):
            step_id = f"{task_id}-step-{index:02d}"

            dependencies = (
                [previous_id]
                if previous_id is not None
                else []
            )

            details.append(
                PlanStep(
                    step_id=step_id,
                    title=title,
                    objective=objective,
                    dependencies=dependencies,
                )
            )

            previous_id = step_id

        status = TaskStatus.ANALYZED

        if not safety.allowed:
            status = TaskStatus.BLOCKED

        return TaskPlan(
            task_id=task_id,
            original_input=text,
            task_type=task_type,
            status=status,
            steps=[
                step.title
                for step in details
            ],
            step_details=details,
            analysis=analysis,
            safety=safety,
        )


# ============================================================
# REASONING ENGINE
# ============================================================

class ReasoningEngine:
    """
    VEIL's central task analysis and model orchestration engine.

    Pipeline:

        User Input
            |
            v
        Request Normalization
            |
            v
        Request Analysis
            |
            v
        Task Classification
            |
            v
        Safety Evaluation
            |
            v
        Task Planning
            |
            v
        Prompt Preparation
            |
            v
        Context Validation
            |
            v
        Model Execution
            |
            v
        Response Validation
            |
            v
        Core Result

    The actual language understanding and text generation
    are performed by the connected language model.
    """

    def __init__(
        self,
        language: str = "tr",
        context_size: int = 4096,
        max_output_tokens: int = 1024,
        safety_engine: SafetyEngine | None = None,
        prompt_manager: PromptManager | None = None,
        context_manager: ContextManager | None = None,
        config: ReasoningConfig | None = None,
    ):

        self.config = config or ReasoningConfig(
            language=language,
            context_size=context_size,
            max_output_tokens=max_output_tokens,
        )

        self.safety = (
            safety_engine
            or SafetyEngine(strict_mode=True)
        )

        self.prompts = (
            prompt_manager
            or PromptManager(
                PromptConfig(
                    language=self.config.language,
                    max_history_messages=(
                        self.config.max_history_messages
                    ),
                )
            )
        )

        self.context = (
            context_manager
            or ContextManager(
                context_size=self.config.context_size,
                max_output_tokens=(
                    self.config.max_output_tokens
                ),
            )
        )

        self.classifier = TaskClassifier()
        self.planner = TaskPlanner()
        self.normalizer = RequestNormalizer()

        self.statistics = ReasoningStatistics()

        self.last_plan: TaskPlan | None = None
        self.last_response: VEILResponse | None = None

        self._lock = RLock()

    # --------------------------------------------------------
    # REQUEST ANALYSIS
    # --------------------------------------------------------

    def analyze(
        self,
        user_input: str,
        history: list[dict[str, Any]] | None = None,
    ) -> TaskPlan:

        normalized = self.normalizer.normalize(
            user_input
        )

        if not normalized:
            raise InvalidRequestError(
                "User input cannot be empty."
            )

        if len(normalized) > self.config.max_input_chars:
            raise InvalidRequestError(
                "User input exceeds the configured character limit."
            )

        with self._lock:
            self.statistics.total_tasks += 1

        has_history = bool(history)

        if self.config.enable_task_classification:
            analysis = self.classifier.analyze(
                text=normalized,
                default_language=self.config.language,
                has_history=has_history,
            )
        else:
            analysis = RequestAnalysis(
                original_text=normalized,
                task_type=TaskType.GENERAL,
                intent=TaskIntent.GENERAL,
                complexity=Complexity.SIMPLE,
                output_format=OutputFormat.TEXT,
                language=self.config.language,
                confidence=0.0,
            )

        safety_result = self.safety.evaluate(
            normalized
        )

        task_id = (
            "veil-"
            + uuid.uuid4().hex[:16]
        )

        if self.config.enable_task_planning:
            plan = self.planner.create_plan(
                task_id=task_id,
                text=normalized,
                task_type=analysis.task_type,
                safety=safety_result,
                analysis=analysis,
                max_steps=self.config.max_plan_steps,
            )
        else:
            plan = TaskPlan(
                task_id=task_id,
                original_input=normalized,
                task_type=analysis.task_type,
                status=TaskStatus.ANALYZED,
                analysis=analysis,
                safety=safety_result,
            )

        plan.metadata.update({
            "classification_confidence": analysis.confidence,
            "intent": analysis.intent.value,
            "complexity": analysis.complexity.value,
            "output_format": analysis.output_format.value,
            "language": analysis.language,
            "estimated_subtasks": analysis.estimated_subtasks,
        })

        self.last_plan = plan

        return plan

    # --------------------------------------------------------
    # SAFETY GATE
    # --------------------------------------------------------

    def _check_approval(
        self,
        plan: TaskPlan,
        approved: bool = False,
        approval_callback: Callable[
            [SafetyResult], bool
        ] | None = None,
    ) -> bool:

        safety = plan.safety

        if safety is None:
            raise ReasoningError(
                "Safety evaluation is missing."
            )

        if not safety.allowed:
            plan.status = TaskStatus.BLOCKED

            with self._lock:
                self.statistics.blocked_tasks += 1

            return False

        requires_approval = (
            safety.requires_confirmation
            or safety.action == SafetyAction.REVIEW
        )

        if not requires_approval:
            return True

        if not self.config.require_approval_for_review:
            return True

        if approved:
            return True

        if approval_callback is not None:
            with self._lock:
                self.statistics.approval_requests += 1

            try:
                approved = bool(
                    approval_callback(safety)
                )
            except Exception as exc:
                plan.metadata["approval_error"] = str(exc)
                approved = False

        if not approved:
            plan.status = TaskStatus.WAITING_APPROVAL

            plan.metadata["approval_required"] = True

            return False

        return True

    # --------------------------------------------------------
    # PROMPT CONSTRUCTION
    # --------------------------------------------------------

    def _task_instructions(
        self,
        analysis: RequestAnalysis,
    ) -> str:

        instructions: list[str] = [
            "VEIL TASK DIRECTIVES",
            (
                f"Task category: "
                f"{analysis.task_type.value}"
            ),
            (
                f"User intent: "
                f"{analysis.intent.value}"
            ),
            (
                f"Complexity: "
                f"{analysis.complexity.value}"
            ),
            (
                f"Expected output: "
                f"{analysis.output_format.value}"
            ),
            (
                f"Response language: "
                f"{analysis.language}"
            ),
        ]

        task_directives = {
            TaskType.GENERAL: (
                "Answer the user's request directly."
            ),
            TaskType.PROGRAMMING: (
                "Prioritize correctness, maintainability, "
                "error handling, compatibility and useful tests."
            ),
            TaskType.EXPLANATION: (
                "Explain the subject clearly and progressively. "
                "Use examples when they improve understanding."
            ),
            TaskType.CYBERSECURITY: (
                "Prioritize authorized, defensive and controlled "
                "security work. Do not facilitate harmful activity."
            ),
            TaskType.ANALYSIS: (
                "Separate known facts, assumptions and conclusions. "
                "Explain important limitations."
            ),
            TaskType.RESEARCH: (
                "Consider source reliability, relevance and freshness. "
                "Do not invent sources or claim research was performed "
                "when it was not."
            ),
            TaskType.WRITING: (
                "Respect the intended audience, requested tone, "
                "format and length."
            ),
            TaskType.UNKNOWN: (
                "Identify essential missing information and avoid "
                "unsupported assumptions."
            ),
        }

        instructions.append(
            task_directives[analysis.task_type]
        )

        if analysis.constraints:
            instructions.append(
                "\nUSER CONSTRAINTS:"
            )

            instructions.extend(
                f"- {constraint}"
                for constraint in analysis.constraints
            )

        if analysis.should_clarify:
            instructions.append(
                "\nCONTEXT NOTICE: The request may refer to "
                "missing information. Ask for clarification only "
                "when that information is essential."
            )

        instructions.extend([
            (
                "\nRESPONSE REQUIREMENTS:"
            ),
            (
                "- Address the requested outcome."
            ),
            (
                "- Do not claim unperformed actions."
            ),
            (
                "- State important uncertainty."
            ),
            (
                "- Do not fabricate technical facts."
            ),
            (
                "- Provide a useful answer rather than "
                "unnecessary internal reasoning."
            ),
        ])

        return "\n".join(instructions)

    def _prepare_messages(
        self,
        plan: TaskPlan,
        history: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, str]], dict[str, int]]:

        if plan.analysis is None:
            raise ContextPreparationError(
                "Request analysis is missing."
            )

        extra_prompt = self._task_instructions(
            plan.analysis
        )

        try:
            messages = self.prompts.build_messages(
                user_message=plan.original_input,
                history=history,
                extra_system_prompt=extra_prompt,
            )

        except Exception as exc:
            raise ContextPreparationError(
                f"Prompt preparation failed: {exc}"
            ) from exc

        if self.config.enable_context_validation:
            try:
                fitted_messages = self.context.fit_messages(
                    messages
                )

            except Exception as exc:
                raise ContextPreparationError(
                    f"Context fitting failed: {exc}"
                ) from exc
        else:
            fitted_messages = messages

        # The latest user input must never silently disappear.
        if (
            not fitted_messages
            or fitted_messages[-1].get("role") != "user"
            or fitted_messages[-1].get("content")
            != plan.original_input
        ):
            raise ContextPreparationError(
                "The latest user message does not fit into "
                "the configured context window."
            )

        try:
            usage = self.context.get_usage(
                fitted_messages
            )
        except Exception:
            usage = {}

        plan.metadata["context_usage"] = usage

        return fitted_messages, usage

    # --------------------------------------------------------
    # PREPARATION API
    # --------------------------------------------------------

    def prepare(
        self,
        user_input: str,
        history: list[dict[str, Any]] | None = None,
        approved: bool = False,
        approval_callback: Callable[
            [SafetyResult], bool
        ] | None = None,
    ) -> tuple[TaskPlan, list[dict[str, str]]]:

        plan = self.analyze(
            user_input,
            history=history,
        )

        if not self._check_approval(
            plan,
            approved=approved,
            approval_callback=approval_callback,
        ):
            if plan.status == TaskStatus.WAITING_APPROVAL:
                raise SafetyApprovalRequired(
                    "This request requires explicit approval."
                )

            raise SafetyApprovalRequired(
                "The request was restricted by VEIL safety policy."
            )

        messages, _ = self._prepare_messages(
            plan,
            history=history,
        )

        plan.status = TaskStatus.READY

        return plan, messages

    def prepare_stream(
        self,
        user_input: str,
        history: list[dict[str, Any]] | None = None,
        approved: bool = False,
        approval_callback: Callable[
            [SafetyResult], bool
        ] | None = None,
    ) -> tuple[TaskPlan, list[dict[str, str]]]:

        return self.prepare(
            user_input=user_input,
            history=history,
            approved=approved,
            approval_callback=approval_callback,
        )

    # --------------------------------------------------------
    # RESPONSE NORMALIZATION
    # --------------------------------------------------------

    @staticmethod
    def _normalize_model_response(
        raw_result: Any,
    ) -> VEILResponse:

        if isinstance(raw_result, VEILResponse):
            return raw_result

        if isinstance(raw_result, str):
            builder = ResponseBuilder()

            builder.start()
            builder.add_chunk(raw_result)

            return builder.build()

        if isinstance(raw_result, dict):
            return VEILResponse.from_openai(
                raw_result
            )

        raise ModelExecutionError(
            "Unsupported model response type. "
            "Expected VEILResponse, string or OpenAI-compatible dictionary."
        )

    def _validate_response(
        self,
        response: VEILResponse,
    ) -> None:

        if not self.config.enable_response_validation:
            return

        if not response.successful:
            raise ModelExecutionError(
                response.error or "Model returned an unsuccessful response."
            )

        if not response.content.strip():
            raise ModelExecutionError(
                "Model returned an empty response."
            )

    # --------------------------------------------------------
    # EXECUTION
    # --------------------------------------------------------

    def execute(
        self,
        user_input: str,
        model_callback: Callable[
            [list[dict[str, str]]],
            Any
        ],
        history: list[dict[str, Any]] | None = None,
        approved: bool = False,
        approval_callback: Callable[
            [SafetyResult], bool
        ] | None = None,
    ) -> CoreResult:

        if not callable(model_callback):
            raise ModelExecutionError(
                "model_callback must be callable."
            )

        plan = self.analyze(
            user_input,
            history=history,
        )

        safety_result = plan.safety

        if safety_result is None:
            raise ReasoningError(
                "Safety evaluation was not generated."
            )

        # Security checks happen before the model callback.
        if not self._check_approval(
            plan,
            approved=approved,
            approval_callback=approval_callback,
        ):
            return self._create_failure_result(
                plan=plan,
                message=(
                    "Request requires approval or is restricted "
                    "by VEIL safety policy."
                ),
            )

        try:
            messages, usage = self._prepare_messages(
                plan,
                history=history,
            )

            plan.status = TaskStatus.READY
            plan.start()

            for step in plan.step_details:
                if step.status == StepStatus.PENDING:
                    step.status = StepStatus.RUNNING
                    break

            started_at = time.perf_counter()

            raw_result = model_callback(messages)

            duration = (
                time.perf_counter() - started_at
            )

            response = self._normalize_model_response(
                raw_result
            )

            self._validate_response(response)

            response.duration = (
                response.duration or duration
            )

            response.metadata.update({
                "task_id": plan.task_id,
                "task_type": plan.task_type.value,
                "intent": (
                    plan.analysis.intent.value
                    if plan.analysis
                    else "general"
                ),
                "reasoning_engine": "VEIL Reasoning v2",
                "context_usage": usage,
            })

            plan.metadata["execution_duration"] = duration

            plan.complete()

            with self._lock:
                self.statistics.completed_tasks += 1

            self.last_response = response

            return CoreResult(
                response=response,
                plan=plan,
                safety=safety_result,
                context_usage=usage,
                analysis=plan.analysis,
            )

        except Exception as exc:
            plan.fail(str(exc))

            with self._lock:
                self.statistics.failed_tasks += 1

            return self._create_failure_result(
                plan=plan,
                message=f"Model execution failed: {exc}",
            )

    # --------------------------------------------------------
    # STREAM EXECUTION
    # --------------------------------------------------------

    def execute_stream(
        self,
        user_input: str,
        stream_callback: Callable[
            [list[dict[str, str]]],
            Iterable[str | StreamChunk]
        ],
        history: list[dict[str, Any]] | None = None,
        approved: bool = False,
        approval_callback: Callable[
            [SafetyResult], bool
        ] | None = None,
    ) -> Iterable[StreamChunk]:

        if not callable(stream_callback):
            raise ModelExecutionError(
                "stream_callback must be callable."
            )

        plan, messages = self.prepare(
            user_input=user_input,
            history=history,
            approved=approved,
            approval_callback=approval_callback,
        )

        plan.start()

        builder = ResponseBuilder()
        builder.start()

        index = 0

        try:
            for raw_chunk in stream_callback(messages):

                if isinstance(raw_chunk, StreamChunk):
                    content = raw_chunk.content
                elif isinstance(raw_chunk, str):
                    content = raw_chunk
                else:
                    raise ModelExecutionError(
                        "Stream callback returned an invalid chunk."
                    )

                if not content:
                    continue

                builder.add_chunk(content)

                yield StreamChunk(
                    content=content,
                    index=index,
                    finished=False,
                )

                index += 1

            response = builder.build()

            self._validate_response(response)

            response.metadata.update({
                "task_id": plan.task_id,
                "task_type": plan.task_type.value,
                "reasoning_engine": "VEIL Reasoning v2",
            })

            plan.complete()

            self.last_response = response

            with self._lock:
                self.statistics.completed_tasks += 1

            yield StreamChunk(
                content="",
                index=index,
                finished=True,
                finish_reason="completed",
                metadata={
                    "task_id": plan.task_id,
                },
            )

        except Exception as exc:
            plan.fail(str(exc))

            with self._lock:
                self.statistics.failed_tasks += 1

            raise ModelExecutionError(
                f"Streaming execution failed: {exc}"
            ) from exc

    # --------------------------------------------------------
    # FAILURE HANDLING
    # --------------------------------------------------------

    def _create_failure_result(
        self,
        plan: TaskPlan,
        message: str,
    ) -> CoreResult:

        safety = (
            plan.safety
            or self.safety.evaluate(
                plan.original_input
            )
        )

        response = VEILResponse.failure(
            message=message,
            model="unknown",
        )

        response.metadata.update({
            "task_id": plan.task_id,
            "task_status": plan.status.value,
            "reasoning_engine": "VEIL Reasoning v2",
        })

        self.last_response = response

        return CoreResult(
            response=response,
            plan=plan,
            safety=safety,
            context_usage=plan.metadata.get(
                "context_usage", {}
            ),
            analysis=plan.analysis,
        )

    # --------------------------------------------------------
    # TASK INSPECTION
    # --------------------------------------------------------

    def get_last_plan(self) -> dict[str, Any] | None:
        if self.last_plan is None:
            return None

        return self.last_plan.to_dict()

    def get_last_response(self) -> dict[str, Any] | None:
        if self.last_response is None:
            return None

        return self.last_response.to_dict()

    def get_statistics(self) -> dict[str, int]:
        with self._lock:
            return self.statistics.to_dict()

    def get_status(self) -> dict[str, Any]:
        return {
            "engine": "VEIL Reasoning Engine",
            "version": "2.0.0",
            "language": self.config.language,
            "context_size": self.config.context_size,
            "max_output_tokens": (
                self.config.max_output_tokens
            ),
            "safety_mode": self.safety.strict_mode,
            "classification_enabled": (
                self.config.enable_task_classification
            ),
            "planning_enabled": (
                self.config.enable_task_planning
            ),
            "context_validation_enabled": (
                self.config.enable_context_validation
            ),
            "response_validation_enabled": (
                self.config.enable_response_validation
            ),
            "statistics": self.get_statistics(),
        }

    def reset_statistics(self) -> None:
        with self._lock:
            self.statistics = ReasoningStatistics()
