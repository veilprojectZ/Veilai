#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
VEIL AI - IMPORT DOCTOR
Version: 1.0.0

Advanced package import analyzer and safe repair utility.

Features:
- AST-based import analysis
- Relative import resolution
- Internal module existence validation
- Legacy package prefix detection
- Safe automatic repair of unambiguous legacy imports
- Automatic backups before modifications
- Syntax validation
- Detailed diagnostic reporting
- Package execution guidance

Usage:
    python import_doctor.py
    python import_doctor.py --fix
    python import_doctor.py --strict
    python import_doctor.py --show-imports
"""

from __future__ import annotations

import argparse
import ast
import datetime
import os
import re
import shutil
import sys
import traceback

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


VERSION = "1.0.0"

IGNORED_DIRECTORIES = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "repair_backups",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}

IGNORED_ROOTS = {
    ".tools",
}

LEGACY_PACKAGE_NAMES = {
    "veil",
}

SOURCE_ENCODING = "utf-8"


@dataclass
class ImportRecord:
    file: Path
    line: int
    import_type: str
    module: Optional[str]
    level: int
    names: list[str] = field(default_factory=list)
    source: str = ""
    status: str = "UNKNOWN"
    message: str = ""
    suggestion: str = ""


@dataclass
class FileReport:
    path: Path
    syntax_ok: bool
    imports: list[ImportRecord] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class DoctorReport:
    scanned_files: int = 0
    syntax_errors: int = 0
    valid_imports: int = 0
    invalid_imports: int = 0
    unresolved_imports: int = 0
    legacy_imports: int = 0
    repaired_imports: int = 0
    repaired_files: int = 0
    reports: list[FileReport] = field(default_factory=list)


class ImportDoctor:

    def __init__(
        self,
        root: Optional[Path] = None,
        package_name: Optional[str] = None,
    ):
        self.root = (
            Path(root).resolve()
            if root
            else Path(__file__).resolve().parent
        )

        self.package_name = package_name or self.root.name

        self.report = DoctorReport()

        self.backup_root = (
            self.root
            / "repair_backups"
            / datetime.datetime.now().strftime(
                "%Y%m%d_%H%M%S_import_doctor"
            )
        )

        self._validate_project_root()

    # ---------------------------------------------------------
    # PROJECT VALIDATION
    # ---------------------------------------------------------

    def _validate_project_root(self):

        if not self.root.exists():
            raise FileNotFoundError(
                f"Project directory not found: {self.root}"
            )

        if not self.root.is_dir():
            raise NotADirectoryError(
                str(self.root)
            )

        init_file = self.root / "__init__.py"

        if not init_file.exists():
            raise RuntimeError(
                "Project root is not a Python package. "
                "Missing __init__.py"
            )

        if not self.package_name.isidentifier():
            raise RuntimeError(
                f"Invalid package name: {self.package_name}"
            )

    # ---------------------------------------------------------
    # FILE DISCOVERY
    # ---------------------------------------------------------

    def discover_files(self) -> list[Path]:

        result = []

        for current, directories, files in os.walk(self.root):

            current_path = Path(current)

            directories[:] = [
                directory
                for directory in directories
                if directory not in IGNORED_DIRECTORIES
                and directory not in IGNORED_ROOTS
            ]

            relative = current_path.relative_to(self.root)

            if relative.parts and relative.parts[0] in IGNORED_ROOTS:
                directories[:] = []
                continue

            for filename in files:

                if not filename.endswith(".py"):
                    continue

                path = current_path / filename

                if path.name == "import_doctor.py":
                    continue

                result.append(path)

        return sorted(result)

    # ---------------------------------------------------------
    # MODULE PATH HELPERS
    # ---------------------------------------------------------

    def module_exists(self, module: str) -> bool:

        if not module:
            return False

        parts = module.split(".")

        if any(not part.isidentifier() for part in parts):
            return False

        module_file = self.root.joinpath(
            *parts
        ).with_suffix(".py")

        package_file = (
            self.root
            .joinpath(*parts)
            / "__init__.py"
        )

        return module_file.is_file() or package_file.is_file()

    def module_for_file(self, path: Path) -> Optional[str]:

        relative = path.resolve().relative_to(self.root)

        parts = list(relative.parts)

        if not parts:
            return None

        if parts[-1] == "__init__.py":
            parts.pop()
        else:
            parts[-1] = Path(parts[-1]).stem

        if not parts:
            return self.package_name

        return ".".join(
            [self.package_name] + parts
        )

    def package_for_file(self, path: Path) -> Optional[str]:

        relative = path.resolve().relative_to(self.root)

        directory_parts = list(relative.parts[:-1])

        for index in range(len(directory_parts)):
            directory = self.root.joinpath(
                *directory_parts[:index + 1]
            )

            if not (directory / "__init__.py").exists():
                return None

        if path.name == "__init__.py":
            package_parts = directory_parts
        else:
            package_parts = directory_parts

        return ".".join(
            [self.package_name] + package_parts
        )

    # ---------------------------------------------------------
    # RELATIVE IMPORT RESOLUTION
    # ---------------------------------------------------------

    def resolve_relative_import(
        self,
        package: str,
        level: int,
        module: Optional[str],
    ) -> Optional[str]:

        if not package or level < 1:
            return None

        package_parts = package.split(".")

        remove_count = level - 1

        if remove_count >= len(package_parts):
            return None

        if remove_count:
            package_parts = package_parts[:-remove_count]

        if module:
            module_parts = module.split(".")

            if any(
                not part.isidentifier()
                for part in module_parts
            ):
                return None

            package_parts.extend(module_parts)

        return ".".join(package_parts)

    # ---------------------------------------------------------
    # SOURCE PARSING
    # ---------------------------------------------------------

    def parse_file(self, path: Path) -> FileReport:

        try:
            source = path.read_text(
                encoding=SOURCE_ENCODING
            )

            tree = ast.parse(
                source,
                filename=str(path),
            )

            report = FileReport(
                path=path,
                syntax_ok=True,
            )

            for node in ast.walk(tree):

                if isinstance(node, ast.Import):

                    for alias in node.names:

                        record = ImportRecord(
                            file=path,
                            line=node.lineno,
                            import_type="import",
                            module=alias.name,
                            level=0,
                            names=[alias.name],
                            source=source,
                        )

                        report.imports.append(record)

                elif isinstance(node, ast.ImportFrom):

                    record = ImportRecord(
                        file=path,
                        line=node.lineno,
                        import_type="from",
                        module=node.module,
                        level=node.level,
                        names=[
                            alias.name
                            for alias in node.names
                        ],
                        source=source,
                    )

                    report.imports.append(record)

            return report

        except SyntaxError as error:

            return FileReport(
                path=path,
                syntax_ok=False,
                error=(
                    f"Line {error.lineno}: "
                    f"{error.msg}"
                ),
            )

        except Exception as error:

            return FileReport(
                path=path,
                syntax_ok=False,
                error=(
                    f"{type(error).__name__}: {error}"
                ),
            )

    # ---------------------------------------------------------
    # IMPORT ANALYSIS
    # ---------------------------------------------------------

    def analyze_import(
        self,
        record: ImportRecord,
    ) -> ImportRecord:

        current_package = self.package_for_file(
            record.file
        )

        # Relative imports
        if record.level > 0:

            if not current_package:

                record.status = "INVALID"
                record.message = (
                    "Relative import used outside "
                    "a recognized package."
                )

                return record

            target = self.resolve_relative_import(
                current_package,
                record.level,
                record.module,
            )

            if target is None:

                record.status = "INVALID"
                record.message = (
                    "Cannot resolve relative import."
                )

                return record

            if record.module and self.module_exists(target):

                record.status = "VALID"
                record.message = (
                    f"Resolved relative module: {target}"
                )

                return record

            if not record.module:

                # Example: from . import api
                # The imported name can be a submodule
                # or an exported package attribute.
                existing = [
                    name
                    for name in record.names
                    if self.module_exists(
                        f"{target}.{name}"
                    )
                ]

                if len(existing) == len(record.names):

                    record.status = "VALID"
                    record.message = (
                        "Relative submodules resolved."
                    )

                else:

                    record.status = "REVIEW"
                    record.message = (
                        "Relative package attributes "
                        "require runtime validation."
                    )

                return record

            # from .api import VEIL:
            # The target module must exist.
            record.status = "INVALID"
            record.message = (
                f"Internal module does not exist: {target}"
            )

            return record

        # Absolute imports
        module = record.module or ""

        if not module:
            record.status = "REVIEW"
            record.message = "Empty module name."
            return record

        first_part = module.split(".")[0]

        # Legacy package detection
        if first_part in LEGACY_PACKAGE_NAMES:

            replacement = (
                self.package_name
                + module[len(first_part):]
            )

            if self.module_exists(
                replacement[len(self.package_name) + 1:]
                if replacement.startswith(
                    self.package_name + "."
                )
                else ""
            ):

                record.status = "LEGACY"
                record.message = (
                    f"Legacy package path: {module}"
                )
                record.suggestion = replacement

                return record

            record.status = "INVALID"
            record.message = (
                f"Legacy package path cannot be "
                f"resolved: {module}"
            )

            return record

        # Internal absolute imports
        if first_part == self.package_name:

            internal = module[len(self.package_name):].lstrip(".")

            if not internal:

                record.status = "VALID"
                record.message = "Package root import."
                return record

            if self.module_exists(internal):

                record.status = "VALID"
                record.message = (
                    f"Internal module found: {module}"
                )

                return record

            record.status = "INVALID"
            record.message = (
                f"Internal module not found: {module}"
            )

            return record

        # Detect accidental unqualified local imports.
        if self.module_exists(module):

            record.status = "REVIEW"
            record.message = (
                f"Possible missing package prefix: {module}"
            )

            record.suggestion = (
                f"{self.package_name}.{module}"
            )

            return record

        # External dependencies and standard library.
        record.status = "EXTERNAL"
        record.message = (
            "External or standard-library import. "
            "Runtime dependency validation required."
        )

        return record

    # ---------------------------------------------------------
    # SAFE LEGACY REPAIR
    # ---------------------------------------------------------

    def repair_legacy_imports(
        self,
        file_report: FileReport,
    ) -> int:

        source = file_report.path.read_text(
            encoding=SOURCE_ENCODING
        )

        replacements = []

        for record in file_report.imports:

            if record.status != "LEGACY":
                continue

            if not record.suggestion:
                continue

            if record.import_type == "from":

                pattern = re.compile(
                    r"^(\s*from\s+)"
                    + re.escape(record.module)
                    + r"(\s+import\b)",
                    re.MULTILINE,
                )

            else:

                pattern = re.compile(
                    r"^(\s*import\s+)"
                    + re.escape(record.module)
                    + r"(?=\s|,|$)",
                    re.MULTILINE,
                )

            matches = list(
                pattern.finditer(source)
            )

            if len(matches) != 1:
                continue

            match = matches[0]

            if record.import_type == "from":

                replacement = (
                    match.group(1)
                    + record.suggestion
                    + match.group(2)
                )

            else:

                replacement = (
                    match.group(1)
                    + record.suggestion
                )

            replacements.append(
                (match.start(), match.end(), replacement)
            )

        if not replacements:
            return 0

        # Back up the original file.
        relative = file_report.path.relative_to(
            self.root
        )

        backup_path = (
            self.backup_root / relative
        )

        backup_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copy2(
            file_report.path,
            backup_path,
        )

        # Apply changes from bottom to top.
        for start, end, replacement in sorted(
            replacements,
            reverse=True,
        ):

            source = (
                source[:start]
                + replacement
                + source[end:]
            )

        # Validate modified source before saving.
        try:
            ast.parse(
                source,
                filename=str(file_report.path),
            )

        except SyntaxError:
            shutil.copy2(
                backup_path,
                file_report.path,
            )
            raise RuntimeError(
                f"Repair rejected: syntax error in "
                f"{file_report.path}"
            )

        temporary = file_report.path.with_suffix(
            file_report.path.suffix + ".tmp"
        )

        temporary.write_text(
            source,
            encoding=SOURCE_ENCODING,
        )

        temporary.replace(
            file_report.path
        )

        return len(replacements)

    # ---------------------------------------------------------
    # FULL PROJECT SCAN
    # ---------------------------------------------------------

    def scan(self, fix: bool = False):

        print("\n" + "=" * 65)
        print("              VEIL AI IMPORT DOCTOR")
        print(f"                    VERSION {VERSION}")
        print("=" * 65)

        print(f"\nProject root: {self.root}")
        print(f"Package name: {self.package_name}")

        files = self.discover_files()

        print(f"\nPython files discovered: {len(files)}")

        for path in files:

            self.report.scanned_files += 1

            file_report = self.parse_file(path)

            self.report.reports.append(
                file_report
            )

            if not file_report.syntax_ok:

                self.report.syntax_errors += 1

                print(
                    f"\n[SYNTAX ERROR] "
                    f"{path.relative_to(self.root)}"
                )

                print(f"  {file_report.error}")

                continue

            for record in file_report.imports:

                self.analyze_import(record)

                if record.status == "VALID":

                    self.report.valid_imports += 1

                elif record.status == "INVALID":

                    self.report.invalid_imports += 1

                elif record.status == "LEGACY":

                    self.report.legacy_imports += 1

                elif record.status == "EXTERNAL":

                    self.report.unresolved_imports += 1

        # Repair only after the first full scan.
        if fix:

            print("\n" + "-" * 65)
            print("SAFE REPAIR PHASE")
            print("-" * 65)

            for file_report in self.report.reports:

                if not file_report.syntax_ok:
                    continue

                count = self.repair_legacy_imports(
                    file_report
                )

                if count:

                    self.report.repaired_files += 1
                    self.report.repaired_imports += count

                    print(
                        f"[REPAIRED] "
                        f"{file_report.path.relative_to(self.root)} "
                        f"({count} imports)"
                    )

            if self.report.repaired_imports:

                print(
                    f"\nBackups saved to: {self.backup_root}"
                )

        self.print_report()

    # ---------------------------------------------------------
    # DIAGNOSTIC REPORT
    # ---------------------------------------------------------

    def print_report(self):

        print("\n" + "=" * 65)
        print("                  IMPORT DIAGNOSTICS")
        print("=" * 65)

        for file_report in self.report.reports:

            if not file_report.syntax_ok:
                continue

            for record in file_report.imports:

                if record.status in {
                    "INVALID",
                    "LEGACY",
                    "REVIEW",
                }:

                    relative = record.file.relative_to(
                        self.root
                    )

                    print(
                        f"\n[{record.status}] "
                        f"{relative}:{record.line}"
                    )

                    print(
                        f"  Import: {record.module}"
                    )

                    print(
                        f"  Details: {record.message}"
                    )

                    if record.suggestion:

                        print(
                            f"  Suggestion: {record.suggestion}"
                        )

        print("\n" + "=" * 65)
        print("                    FINAL SUMMARY")
        print("=" * 65)

        print(
            f"Scanned files:       "
            f"{self.report.scanned_files}"
        )

        print(
            f"Syntax errors:       "
            f"{self.report.syntax_errors}"
        )

        print(
            f"Valid imports:       "
            f"{self.report.valid_imports}"
        )

        print(
            f"Invalid imports:     "
            f"{self.report.invalid_imports}"
        )

        print(
            f"External imports:    "
            f"{self.report.unresolved_imports}"
        )

        print(
            f"Legacy imports:      "
            f"{self.report.legacy_imports}"
        )

        print(
            f"Repaired files:      "
            f"{self.report.repaired_files}"
        )

        print(
            f"Repaired imports:    "
            f"{self.report.repaired_imports}"
        )

        print("=" * 65)

        if self.report.syntax_errors:
            print("RESULT: SYNTAX ERRORS FOUND")

        elif self.report.invalid_imports:
            print("RESULT: INVALID INTERNAL IMPORTS FOUND")

        elif self.report.legacy_imports:
            print("RESULT: LEGACY IMPORTS REQUIRE REPAIR")

        else:
            print("RESULT: STATIC IMPORT ANALYSIS PASSED")

        print("=" * 65)

    # ---------------------------------------------------------
    # PACKAGE EXECUTION GUIDANCE
    # ---------------------------------------------------------

    def print_execution_guidance(self):

        print("\nPACKAGE EXECUTION GUIDANCE")
        print("-" * 65)

        parent = self.root.parent

        print(f"Package parent: {parent}")

        print("\nCorrect CLI execution:")

        print(
            f"cd {parent}"
        )

        print(
            f"python3 -m {self.package_name}.cli"
        )

        print("\nIncorrect execution:")

        print(
            f"cd {self.root}"
        )

        print(
            "python3 cli.py"
        )

        print("-" * 65)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "VEIL AI advanced package import analyzer."
        )
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        help=(
            "Repair only unambiguous legacy "
            "package imports."
        ),
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Return a failure exit code when "
            "invalid imports are detected."
        ),
    )

    parser.add_argument(
        "--show-imports",
        action="store_true",
        help=(
            "Display all discovered imports."
        ),
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root directory.",
    )

    parser.add_argument(
        "--package",
        default=None,
        help="Python package name.",
    )

    args = parser.parse_args()

    try:

        doctor = ImportDoctor(
            root=args.root,
            package_name=args.package,
        )

        doctor.scan(
            fix=args.fix
        )

        doctor.print_execution_guidance()

        if args.show_imports:

            print("\nALL DISCOVERED IMPORTS")
            print("-" * 65)

            for report in doctor.report.reports:

                for record in report.imports:

                    print(
                        f"{record.file.relative_to(doctor.root)}:"
                        f"{record.line} | "
                        f"{record.status} | "
                        f"{record.import_type} "
                        f"{record.module}"
                    )

        if args.strict:

            if (
                doctor.report.syntax_errors
                or doctor.report.invalid_imports
                or doctor.report.legacy_imports
            ):

                return 1

        return 0

    except Exception as error:

        print("\n[FATAL ERROR]")
        print(
            f"{type(error).__name__}: {error}"
        )

        traceback.print_exc()

        return 2


if __name__ == "__main__":
    sys.exit(main())
