# VEIL_INFRASTRUCTURE_MANAGED_FILE
"""Static and runtime diagnostics for a VEIL source installation."""
from __future__ import annotations

import ast
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

from .contracts import ErrorCode, HealthStatus, OperationResult, error_from_exception, utc_timestamp


class FindingSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class AuditFinding:
    code: str
    severity: FindingSeverity
    message: str
    path: str | None = None
    line: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "path": self.path,
            "line": self.line,
            "details": dict(self.details),
        }


@dataclass(frozen=True, slots=True)
class AuditReport:
    root: str
    findings: tuple[AuditFinding, ...]
    files_scanned: int
    python_files: int
    bytes_scanned: int
    generated_at: str = field(default_factory=utc_timestamp)
    duration_seconds: float = 0.0

    @property
    def error_count(self) -> int:
        return sum(item.severity == FindingSeverity.ERROR for item in self.findings)

    @property
    def warning_count(self) -> int:
        return sum(item.severity == FindingSeverity.WARNING for item in self.findings)

    @property
    def passed(self) -> bool:
        return self.error_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "passed": self.passed,
            "files_scanned": self.files_scanned,
            "python_files": self.python_files,
            "bytes_scanned": self.bytes_scanned,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "duration_seconds": round(self.duration_seconds, 6),
            "generated_at": self.generated_at,
            "findings": [item.to_dict() for item in self.findings],
        }


class ProjectAuditor:
    """Inspect project layout and Python source without executing it."""

    DEFAULT_REQUIRED = (
        "__init__.py",
        "api.py",
        "config.py",
        "model_manager.py",
        "core/__init__.py",
        "core/ai.py",
        "core/reasoning.py",
        "core/prompts.py",
        "core/response.py",
        "core/safety.py",
        "core/token_utils.py",
        "memory/__init__.py",
        "memory/database.py",
        "memory/manager.py",
    )
    EXCLUDED_DIRS = {
        ".git", ".hg", ".svn", "__pycache__", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", "repair_backups", "backups",
        "build", "dist", ".venv", "venv", "node_modules",
    }
    EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".so", ".dll", ".dylib"}

    def __init__(
        self,
        root: str | Path,
        *,
        required_files: Iterable[str] | None = None,
        max_file_bytes: int = 8_000_000,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.required_files = tuple(self.DEFAULT_REQUIRED if required_files is None else required_files)
        if max_file_bytes < 1024:
            raise ValueError("max_file_bytes must be at least 1024.")
        self.max_file_bytes = int(max_file_bytes)

    def _python_files(self) -> list[Path]:
        files: list[Path] = []
        for current, dirs, names in os.walk(self.root):
            dirs[:] = sorted(name for name in dirs if name not in self.EXCLUDED_DIRS)
            for name in sorted(names):
                path = Path(current) / name
                if path.suffix == ".py" and path.suffix not in self.EXCLUDED_SUFFIXES:
                    files.append(path)
        return files

    def _module_path_exists(self, module: str) -> bool:
        if not module:
            return True
        relative = Path(*module.split("."))
        return (self.root / relative).with_suffix(".py").is_file() or (self.root / relative / "__init__.py").is_file()

    def _relative_import_findings(self, path: Path, tree: ast.AST) -> list[AuditFinding]:
        findings: list[AuditFinding] = []
        rel = path.relative_to(self.root)
        # A module's relative-import base is its containing package, not the
        # module name itself.  For package __init__.py, the containing folder
        # is already the package represented by this file.
        parts = list(rel.parent.parts)
        package_depth = len(parts)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.level <= 0:
                continue
            up = node.level - 1
            if up > package_depth:
                findings.append(AuditFinding(
                    "IMPORT_RELATIVE_BEYOND_ROOT", FindingSeverity.ERROR,
                    "Relative import traverses beyond the package root.",
                    str(rel), node.lineno,
                    {"level": node.level, "module": node.module},
                ))
                continue
            base = parts[: package_depth - up]
            if node.module:
                base.extend(node.module.split("."))
            candidate = ".".join(base)
            if candidate and not self._module_path_exists(candidate):
                # `from .x import Symbol` is valid when x.py exists; symbol
                # validation is intentionally left to the runtime smoke test.
                findings.append(AuditFinding(
                    "IMPORT_TARGET_MISSING", FindingSeverity.ERROR,
                    f"Relative import target does not exist: {candidate}",
                    str(rel), node.lineno,
                    {"module": node.module, "level": node.level},
                ))
        return findings

    def _scan_source(self, path: Path) -> tuple[list[AuditFinding], int]:
        rel = str(path.relative_to(self.root))
        findings: list[AuditFinding] = []
        try:
            size = path.stat().st_size
            if size > self.max_file_bytes:
                return [AuditFinding(
                    "FILE_TOO_LARGE", FindingSeverity.WARNING,
                    "Source file exceeds the diagnostic size limit and was skipped.",
                    rel, details={"size_bytes": size, "limit_bytes": self.max_file_bytes},
                )], 0
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return [AuditFinding(
                "SOURCE_READ_FAILED", FindingSeverity.ERROR,
                f"Could not read Python source: {exc}", rel,
            )], 0
        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            return [AuditFinding(
                "PYTHON_SYNTAX_ERROR", FindingSeverity.ERROR,
                exc.msg, rel, exc.lineno,
                {"offset": exc.offset, "text": exc.text},
            )], len(source.encode("utf-8"))
        findings.extend(self._relative_import_findings(path, tree))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                catches_everything = node.type is None or (
                    isinstance(node.type, ast.Name) and node.type.id == "Exception"
                )
                suppresses = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                if catches_everything and suppresses:
                    findings.append(AuditFinding(
                        "SWALLOWED_EXCEPTION", FindingSeverity.WARNING,
                        "A broad exception handler suppresses the exception without recording it.",
                        rel, node.lineno,
                    ))
            elif isinstance(node, ast.Call):
                shell_enabled = any(
                    keyword.arg == "shell"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is True
                    for keyword in node.keywords
                )
                if shell_enabled:
                    findings.append(AuditFinding(
                        "SHELL_TRUE", FindingSeverity.WARNING,
                        "shell=True was found; review command construction and input safety.",
                        rel, node.lineno,
                    ))
        return findings, len(source.encode("utf-8"))

    def scan(self) -> AuditReport:
        started = time.perf_counter()
        findings: list[AuditFinding] = []
        if not self.root.exists() or not self.root.is_dir():
            findings.append(AuditFinding(
                "PROJECT_ROOT_INVALID", FindingSeverity.ERROR,
                "Project root does not exist or is not a directory.", str(self.root),
            ))
            return AuditReport(str(self.root), tuple(findings), 0, 0, 0,
                               duration_seconds=time.perf_counter() - started)

        for relative in self.required_files:
            if not (self.root / relative).is_file():
                findings.append(AuditFinding(
                    "REQUIRED_FILE_MISSING", FindingSeverity.ERROR,
                    f"Required project file is missing: {relative}", relative,
                ))

        python_files = self._python_files()
        bytes_scanned = 0
        for path in python_files:
            current, size = self._scan_source(path)
            findings.extend(current)
            bytes_scanned += size

        for secret_name in (".env", ".env.local", "secrets.json", "credentials.json"):
            if (self.root / secret_name).exists():
                findings.append(AuditFinding(
                    "SECRET_FILE_IN_SOURCE", FindingSeverity.WARNING,
                    "A potentially sensitive configuration file is inside the source tree.",
                    secret_name,
                    details={"recommendation": "Keep credentials outside source archives."},
                ))

        return AuditReport(
            root=str(self.root),
            findings=tuple(findings),
            files_scanned=len(python_files),
            python_files=len(python_files),
            bytes_scanned=bytes_scanned,
            duration_seconds=time.perf_counter() - started,
        )

    def environment_report(self) -> dict[str, Any]:
        return {
            "python": sys.version,
            "python_executable": sys.executable,
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "cwd": str(Path.cwd()),
            "project_root": str(self.root),
            "available_tools": {
                "git": shutil.which("git"),
                "pytest": shutil.which("pytest"),
                "ruff": shutil.which("ruff"),
            },
        }

    def runtime_import_test(self, *, timeout: float = 30.0) -> OperationResult:
        """Import the package in a subprocess to isolate sys.modules state."""

        package_name = self.root.name
        parent = self.root.parent
        script = (
            "import importlib, json, sys; "
            f"m=importlib.import_module({package_name!r}); "
            "print(json.dumps({'package': m.__name__, 'version': getattr(m, '__version__', 'unknown')}))"
        )
        try:
            result = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(parent),
                env={**os.environ, "PYTHONPATH": str(parent) + os.pathsep + os.environ.get("PYTHONPATH", "")},
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return OperationResult.failure(
                error_from_exception(exc, code=ErrorCode.DIAGNOSTIC, category="import_test"),
            )
        if result.returncode != 0:
            return OperationResult.failure(
                error_from_exception(
                    RuntimeError(result.stderr.strip() or "Package import failed."),
                    code=ErrorCode.DIAGNOSTIC,
                    category="import_test",
                    details={"return_code": result.returncode},
                ),
                warnings=(result.stdout[-2000:],) if result.stdout else (),
            )
        return OperationResult.success({"stdout": result.stdout.strip(), "stderr": result.stderr.strip()})

    def sdk_initialization_test(self, *, timeout: float = 30.0) -> OperationResult:
        """Initialize VEIL with auto_start disabled in an isolated temp directory."""

        package_name = self.root.name
        parent = self.root.parent
        script = (
            "import importlib, json, os; "
            f"m=importlib.import_module({package_name!r}); "
            "ai=m.VEIL(auto_start=False); "
            "result={'initialized': True, 'server_url': ai.server_url, 'database_path': str(ai.database_path)}; "
            "ai.close(); print(json.dumps(result))"
        )
        # The temporary home is placed under the OS temp directory by the caller
        # environment in a unique name.  The database is disposable.
        import tempfile
        with tempfile.TemporaryDirectory(prefix="veil-audit-") as temp_home:
            env = dict(os.environ)
            env["VEIL_HOME"] = temp_home
            env["VEIL_DATA_DIR"] = str(Path(temp_home) / "data")
            env["VEIL_LOG_DIR"] = str(Path(temp_home) / "logs")
            try:
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=str(parent),
                    env={**env, "PYTHONPATH": str(parent) + os.pathsep + env.get("PYTHONPATH", "")},
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                return OperationResult.failure(
                    error_from_exception(exc, code=ErrorCode.DIAGNOSTIC, category="sdk_init_test"),
                )
        if result.returncode != 0:
            return OperationResult.failure(
                error_from_exception(
                    RuntimeError(result.stderr.strip() or "SDK initialization failed."),
                    code=ErrorCode.DIAGNOSTIC,
                    category="sdk_init_test",
                    details={"return_code": result.returncode},
                ),
            )
        return OperationResult.success({"stdout": result.stdout.strip(), "stderr": result.stderr.strip()})

    def full_report(self, *, run_import_test: bool = True, run_sdk_test: bool = True) -> dict[str, Any]:
        report = self.scan()
        output: dict[str, Any] = {
            "static_audit": report.to_dict(),
            "environment": self.environment_report(),
            "runtime_import": None,
            "sdk_initialization": None,
        }
        if run_import_test:
            output["runtime_import"] = self.runtime_import_test().to_dict()
        if run_sdk_test:
            output["sdk_initialization"] = self.sdk_initialization_test().to_dict()
        output["passed"] = bool(report.passed)
        for key in ("runtime_import", "sdk_initialization"):
            result = output[key]
            if result is not None and not result.get("ok", False):
                output["passed"] = False
        return output

    def human_summary(self, report: AuditReport) -> str:
        lines = [
            f"VEIL source audit: {'PASS' if report.passed else 'FAIL'}",
            f"Root: {report.root}",
            f"Python files: {report.python_files}",
            f"Source bytes: {report.bytes_scanned}",
            f"Errors: {report.error_count} | Warnings: {report.warning_count}",
        ]
        for finding in report.findings:
            location = finding.path or "<project>"
            if finding.line is not None:
                location += f":{finding.line}"
            lines.append(f"[{finding.severity.value.upper()}] {finding.code} {location}: {finding.message}")
        return "\n".join(lines)
