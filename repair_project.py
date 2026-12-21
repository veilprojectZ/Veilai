
from __future__ import annotations

import ast
import importlib
import logging
import os
import re
import shutil
import sys
import traceback

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional


# ============================================================
# VEIL AI - COMPLETE PROJECT REPAIR SYSTEM
# Version: 1.0.0
#
# Features:
# - Python package import repair
# - Relative import depth correction
# - Module and symbol resolution
# - Project root correction
# - Automatic backups
# - Atomic file replacement
# - Python syntax validation
# - Local import validation
# - Runtime package import test
# - SDK initialization test
# ============================================================


ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = ROOT.name

BACKUP_DIR = ROOT / "repair_backups"
LOG_DIR = ROOT / "logs"

EXCLUDED_DIRS = {
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "site-packages",
    "repair_backups",
}

OLD_PACKAGE_NAMES = {
    "veil",
}

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)

logger = logging.getLogger("VEIL_REPAIR")


# ============================================================
# REPORT SYSTEM
# ============================================================

class RepairReport:

    def __init__(self):
        self.scanned = 0
        self.repaired = 0
        self.backups = 0
        self.syntax_errors = []
        self.import_errors = []
        self.warnings = []
        self.changed_files = []
        self.runtime_import_success = False
        self.sdk_success = False

    def add_warning(self, message: str):
        self.warnings.append(message)

    def print_report(self):

        print("\n")
        print("=" * 65)
        print("                VEIL REPAIR REPORT")
        print("=" * 65)

        print("Files scanned:", self.scanned)
        print("Files repaired:", self.repaired)
        print("Backups created:", self.backups)

        print(
            "Syntax errors:",
            len(self.syntax_errors),
        )

        print(
            "Import errors:",
            len(self.import_errors),
        )

        print(
            "Runtime package import:",
            "PASS" if self.runtime_import_success else "FAIL",
        )

        print(
            "SDK initialization:",
            "PASS" if self.sdk_success else "FAIL",
        )

        print("\nChanged files:")

        if self.changed_files:
            for file in self.changed_files:
                print("  [FIXED]", file)
        else:
            print("  No files needed modification.")

        if self.syntax_errors:
            print("\nSyntax errors:")

            for error in self.syntax_errors:
                print("  [ERROR]", error)

        if self.import_errors:
            print("\nImport errors:")

            for error in self.import_errors:
                print("  [ERROR]", error)

        if self.warnings:
            print("\nWarnings:")

            for warning in self.warnings:
                print("  [WARNING]", warning)

        success = (
            not self.syntax_errors
            and not self.import_errors
            and self.runtime_import_success
            and self.sdk_success
        )

        print("\n" + "=" * 65)

        if success:
            print("RESULT: ALL PROJECT CHECKS PASSED")
        else:
            print("RESULT: SOME CHECKS NEED ATTENTION")

        print("=" * 65)


# ============================================================
# FILE DISCOVERY
# ============================================================

def is_excluded(path: Path) -> bool:

    return any(
        part in EXCLUDED_DIRS
        for part in path.parts
    )


def find_python_files() -> list[Path]:

    files = []

    for path in ROOT.rglob("*.py"):

        if is_excluded(path):
            continue

        if path.is_file():
            files.append(path)

    return sorted(files)


# ============================================================
# PYTHON MODULE NAME RESOLUTION
# ============================================================

def module_name_for_file(file_path: Path) -> str:

    relative = file_path.relative_to(ROOT)

    parts = list(relative.with_suffix("").parts)

    if parts and parts[-1] == "__init__":
        parts.pop()

    if not parts:
        return PACKAGE_NAME

    return PACKAGE_NAME + "." + ".".join(parts)


def package_name_for_file(file_path: Path) -> str:

    module_name = module_name_for_file(file_path)

    if file_path.name == "__init__.py":
        return module_name

    return module_name.rpartition(".")[0]


def module_file_exists(module_name: str) -> bool:

    if module_name == PACKAGE_NAME:
        return (ROOT / "__init__.py").is_file()

    prefix = PACKAGE_NAME + "."

    if not module_name.startswith(prefix):
        return False

    relative_module = module_name[len(prefix):]

    parts = relative_module.split(".")

    module_file = ROOT.joinpath(*parts).with_suffix(".py")
    package_file = ROOT.joinpath(*parts, "__init__.py")

    return module_file.is_file() or package_file.is_file()


def module_is_package(module_name: str) -> bool:

    if module_name == PACKAGE_NAME:
        return True

    prefix = PACKAGE_NAME + "."

    if not module_name.startswith(prefix):
        return False

    relative_module = module_name[len(prefix):]

    directory = ROOT.joinpath(
        *relative_module.split(".")
    )

    return (directory / "__init__.py").is_file()


# ============================================================
# SYMBOL INDEX
# ============================================================

def collect_assigned_names(target) -> set[str]:

    names = set()

    if isinstance(target, ast.Name):
        names.add(target.id)

    elif isinstance(target, (ast.Tuple, ast.List)):

        for element in target.elts:
            names.update(
                collect_assigned_names(element)
            )

    return names


def extract_module_symbols(
    source: str,
    filename: str,
) -> set[str]:

    tree = ast.parse(
        source,
        filename=filename,
    )

    symbols = set()

    for node in tree.body:

        if isinstance(
            node,
            (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            symbols.add(node.name)

        elif isinstance(node, ast.Import):

            for alias in node.names:
                symbols.add(
                    alias.asname or alias.name.split(".")[0]
                )

        elif isinstance(node, ast.ImportFrom):

            for alias in node.names:

                if alias.name != "*":
                    symbols.add(
                        alias.asname or alias.name
                    )

        elif isinstance(node, ast.Assign):

            for target in node.targets:
                symbols.update(
                    collect_assigned_names(target)
                )

        elif isinstance(node, ast.AnnAssign):

            symbols.update(
                collect_assigned_names(node.target)
            )

    return symbols


def build_symbol_index() -> dict[str, set[str]]:

    index = {}

    for file_path in find_python_files():

        try:
            source = file_path.read_text(
                encoding="utf-8"
            )

            module_name = module_name_for_file(
                file_path
            )

            index[module_name] = extract_module_symbols(
                source,
                str(file_path),
            )

        except (OSError, UnicodeError, SyntaxError) as error:

            logger.warning(
                "Could not index %s: %s",
                file_path,
                error,
            )

    return index


# ============================================================
# IMPORT TARGET RESOLUTION
# ============================================================

def resolve_import_target(
    node: ast.ImportFrom,
    current_package: str,
) -> Optional[str]:

    module = node.module

    # Relative imports:
    #
    # Package: veilai.core
    # from .config -> veilai.core.config
    # from ..config -> veilai.config

    if node.level > 0:

        package_parts = current_package.split(".")

        remove_count = node.level - 1
        keep_count = len(package_parts) - remove_count

        if keep_count <= 0:
            return None

        base_parts = package_parts[:keep_count]

        if module:
            base_parts.extend(module.split("."))

        return ".".join(base_parts)

    if not module:
        return None

    # Old package name:
    #
    # veil.config -> veilai.config

    if module == "veil":
        return PACKAGE_NAME

    if module.startswith("veil."):
        suffix = module[len("veil."):]

        return PACKAGE_NAME + "." + suffix

    # Current package name.

    if module == PACKAGE_NAME:
        return PACKAGE_NAME

    if module.startswith(PACKAGE_NAME + "."):
        return module

    # External Python modules are not modified.

    return None


# ============================================================
# SYMBOL-BASED IMPORT REPAIR
# ============================================================

def find_symbol_provider(
    node: ast.ImportFrom,
    symbol_index: dict[str, set[str]],
) -> Optional[str]:

    imported_names = [
        alias.name
        for alias in node.names
        if alias.name != "*"
    ]

    if not imported_names:
        return None

    requested_module = node.module or ""

    requested_leaf = (
        requested_module.split(".")[-1]
        if requested_module
        else ""
    )

    candidates = []

    for module_name, symbols in symbol_index.items():

        matched = sum(
            1
            for name in imported_names
            if name in symbols
        )

        if matched != len(imported_names):
            continue

        score = matched * 100

        if requested_leaf:
            candidate_leaf = module_name.split(".")[-1]

            if candidate_leaf == requested_leaf:
                score += 50

        candidates.append(
            (score, module_name)
        )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    best_score = candidates[0][0]

    best_candidates = [
        module
        for score, module in candidates
        if score == best_score
    ]

    # Never guess when multiple equally good modules exist.

    if len(best_candidates) != 1:
        return None

    return best_candidates[0]


def imported_symbols_exist(
    target_module: str,
    node: ast.ImportFrom,
    symbol_index: dict[str, set[str]],
) -> bool:

    if node.module is None:
        return True

    if "*" in [
        alias.name for alias in node.names
    ]:
        return True

    symbols = symbol_index.get(
        target_module,
        set(),
    )

    for alias in node.names:

        imported_name = alias.name

        if imported_name in symbols:
            continue

        # "from . import database" may import
        # a child module rather than a defined symbol.

        child_module = (
            target_module + "." + imported_name
        )

        if module_file_exists(child_module):
            continue

        return False

    return True


# ============================================================
# RELATIVE IMPORT GENERATOR
# ============================================================

def make_relative_import(
    current_package: str,
    target_module: str,
) -> Optional[str]:

    current_parts = current_package.split(".")
    target_parts = target_module.split(".")

    if not target_parts:
        return None

    if target_parts[0] != PACKAGE_NAME:
        return None

    common = 0

    for current, target in zip(
        current_parts,
        target_parts,
    ):

        if current != target:
            break

        common += 1

    if common == 0:
        return None

    level = len(current_parts) - common + 1

    suffix = target_parts[common:]

    return "." * level + ".".join(suffix)


# ============================================================
# SOURCE REPAIR
# ============================================================

IMPORT_LINE_PATTERN = re.compile(
    r"^(\s*from\s+)([.\w]+)(\s+import\b)"
)


def repair_imports_in_source(
    file_path: Path,
    source: str,
    symbol_index: dict[str, set[str]],
) -> tuple[str, list[str]]:

    tree = ast.parse(
        source,
        filename=str(file_path),
    )

    current_package = package_name_for_file(
        file_path
    )

    lines = source.splitlines(keepends=True)

    changes = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.ImportFrom):
            continue

        original_target = resolve_import_target(
            node,
            current_package,
        )

        # Not an internal VEIL import.
        if original_target is None:
            continue

        target = original_target

        target_exists = module_file_exists(target)

        symbols_valid = (
            target_exists
            and imported_symbols_exist(
                target,
                node,
                symbol_index,
            )
        )

        if not target_exists or not symbols_valid:

            alternative = find_symbol_provider(
                node,
                symbol_index,
            )

            if alternative is not None:
                target = alternative

            elif not target_exists:
                # Leave unresolved imports unchanged.
                continue

        relative_name = make_relative_import(
            current_package,
            target,
        )

        if relative_name is None:
            continue

        line_index = node.lineno - 1

        if line_index < 0 or line_index >= len(lines):
            continue

        line = lines[line_index]

        match = IMPORT_LINE_PATTERN.match(line)

        if not match:
            continue

        indentation, old_module, import_keyword = match.groups()

        new_line = (
            indentation
            + relative_name
            + import_keyword
            + line[match.end():]
        )

        if new_line != line:

            lines[line_index] = new_line

            changes.append(
                (
                    f"Line {node.lineno}: "
                    f"{old_module} -> {relative_name}"
                )
            )

    return "".join(lines), changes


# ============================================================
# PROJECT ROOT REPAIR
# ============================================================

def repair_project_root(
    file_path: Path,
    source: str,
) -> tuple[str, list[str]]:

    if file_path.name != "config.py":
        return source, []

    if file_path.parent != ROOT:
        return source, []

    changes = []

    old_expression = (
        "Path(__file__).resolve().parent.parent"
    )

    new_expression = (
        "Path(__file__).resolve().parent"
    )

    if old_expression in source:

        source = source.replace(
            old_expression,
            new_expression,
        )

        changes.append(
            "Project root corrected: parent.parent -> parent"
        )

    return source, changes


# ============================================================
# SAFE BACKUP AND FILE WRITING
# ============================================================

def create_backup(
    file_path: Path,
    timestamp: str,
) -> Path:

    relative_path = file_path.relative_to(ROOT)

    backup_path = (
        BACKUP_DIR
        / timestamp
        / relative_path
    )

    backup_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        file_path,
        backup_path,
    )

    return backup_path


def validate_source(
    source: str,
    filename: str,
) -> Optional[str]:

    try:
        ast.parse(
            source,
            filename=filename,
        )

        return None

    except SyntaxError as error:

        return (
            f"Line {error.lineno}: {error.msg}"
        )


def write_atomically(
    file_path: Path,
    source: str,
) -> None:

    temporary_path = file_path.with_name(
        file_path.name + ".repair_tmp"
    )

    try:

        temporary_path.write_text(
            source,
            encoding="utf-8",
        )

        os.replace(
            temporary_path,
            file_path,
        )

    finally:

        if temporary_path.exists():

            try:
                temporary_path.unlink()
            except OSError:
                pass


# ============================================================
# INDIVIDUAL FILE REPAIR
# ============================================================

def repair_file(
    file_path: Path,
    symbol_index: dict[str, set[str]],
    report: RepairReport,
    timestamp: str,
) -> bool:

    relative_path = file_path.relative_to(ROOT)

    try:

        original = file_path.read_text(
            encoding="utf-8"
        )

    except (OSError, UnicodeError) as error:

        report.warnings.append(
            f"Could not read {relative_path}: {error}"
        )

        return False

    repaired = original

    # First fix the project root.
    repaired, root_changes = repair_project_root(
        file_path,
        repaired,
    )

    # Then fix internal import paths.
    try:

        repaired, import_changes = repair_imports_in_source(
            file_path,
            repaired,
            symbol_index,
        )

    except SyntaxError as error:

        report.syntax_errors.append(
            f"{relative_path}: "
            f"line {error.lineno}: {error.msg}"
        )

        return False

    all_changes = root_changes + import_changes

    if repaired == original:
        return False

    syntax_error = validate_source(
        repaired,
        str(relative_path),
    )

    if syntax_error:

        report.syntax_errors.append(
            f"{relative_path}: {syntax_error}"
        )

        return False

    try:

        backup_path = create_backup(
            file_path,
            timestamp,
        )

        report.backups += 1

        write_atomically(
            file_path,
            repaired,
        )

        report.repaired += 1

        report.changed_files.append(
            str(relative_path)
        )

        print(f"\n[FIXED] {relative_path}")

        for change in all_changes:
            print("   ", change)

        print(
            "   Backup:",
            backup_path.relative_to(ROOT),
        )

        return True

    except OSError as error:

        report.warnings.append(
            f"Could not write {relative_path}: {error}"
        )

        return False


# ============================================================
# SYNTAX AUDIT
# ============================================================

def syntax_audit(
    report: RepairReport,
) -> bool:

    print("\n" + "-" * 65)
    print("PHASE 2 - PYTHON SYNTAX AUDIT")
    print("-" * 65)

    successful = True

    for file_path in find_python_files():

        relative = file_path.relative_to(ROOT)

        try:

            source = file_path.read_text(
                encoding="utf-8"
            )

            ast.parse(
                source,
                filename=str(relative),
            )

            print("[OK]", relative)

        except SyntaxError as error:

            successful = False

            message = (
                f"{relative}: "
                f"line {error.lineno}: {error.msg}"
            )

            report.syntax_errors.append(message)

            print("[ERROR]", message)

        except (OSError, UnicodeError) as error:

            successful = False

            report.syntax_errors.append(
                f"{relative}: {error}"
            )

            print("[ERROR]", relative, error)

    return successful


# ============================================================
# INTERNAL IMPORT AUDIT
# ============================================================

def internal_import_audit(
    report: RepairReport,
) -> bool:

    print("\n" + "-" * 65)
    print("PHASE 3 - INTERNAL IMPORT AUDIT")
    print("-" * 65)

    symbol_index = build_symbol_index()

    successful = True

    for file_path in find_python_files():

        relative = file_path.relative_to(ROOT)

        try:

            source = file_path.read_text(
                encoding="utf-8"
            )

            tree = ast.parse(source)

        except (OSError, UnicodeError, SyntaxError):
            successful = False
            continue

        current_package = package_name_for_file(
            file_path
        )

        for node in ast.walk(tree):

            if not isinstance(node, ast.ImportFrom):
                continue

            target = resolve_import_target(
                node,
                current_package,
            )

            if target is None:
                continue

            if not module_file_exists(target):

                # Attempt symbol resolution to identify
                # an incorrect relative path.

                alternative = find_symbol_provider(
                    node,
                    symbol_index,
                )

                if alternative is not None:

                    message = (
                        f"{relative}:{node.lineno}: "
                        f"unresolved target {target}; "
                        f"possible target: {alternative}"
                    )

                else:

                    message = (
                        f"{relative}:{node.lineno}: "
                        f"module not found: {target}"
                    )

                successful = False

                report.import_errors.append(message)

                print("[ERROR]", message)

                continue

            if not imported_symbols_exist(
                target,
                node,
                symbol_index,
            ):

                message = (
                    f"{relative}:{node.lineno}: "
                    f"imported symbol missing from {target}"
                )

                successful = False

                report.import_errors.append(message)

                print("[ERROR]", message)

    if successful:
        print("[OK] All detected internal imports resolve.")

    return successful


# ============================================================
# RUNTIME PACKAGE IMPORT TEST
# ============================================================

def runtime_import_test(
    report: RepairReport,
) -> bool:

    print("\n" + "-" * 65)
    print("PHASE 4 - RUNTIME PACKAGE IMPORT")
    print("-" * 65)

    parent = str(ROOT.parent)

    if parent not in sys.path:
        sys.path.insert(0, parent)

    importlib.invalidate_caches()

    # Remove partially loaded package modules from this process.

    for module_name in list(sys.modules):

        if (
            module_name == PACKAGE_NAME
            or module_name.startswith(PACKAGE_NAME + ".")
        ):

            del sys.modules[module_name]

    try:

        package = importlib.import_module(
            PACKAGE_NAME
        )

        print("[OK] Package imported:", PACKAGE_NAME)

        from_package = getattr(
            package,
            "VEIL",
            None,
        )

        if from_package is None:
            raise ImportError(
                "VEIL was not exported from package __init__.py"
            )

        print("[OK] Public VEIL class found.")

        report.runtime_import_success = True

        return True

    except Exception as error:

        report.runtime_import_success = False

        report.import_errors.append(
            f"Runtime package import failed: {error}"
        )

        print("[FAILED]", type(error).__name__, error)

        traceback.print_exc()

        return False


# ============================================================
# SDK INITIALIZATION TEST
# ============================================================

def sdk_initialization_test(
    report: RepairReport,
) -> bool:

    print("\n" + "-" * 65)
    print("PHASE 5 - SDK INITIALIZATION TEST")
    print("-" * 65)

    if not report.runtime_import_success:

        print(
            "[SKIPPED] Package import has not passed."
        )

        return False

    ai = None

    try:

        package = importlib.import_module(
            PACKAGE_NAME
        )

        VEIL = package.VEIL

        ai = VEIL(
            auto_start=False,
        )

        print("[OK] VEIL instance created.")
        print("[OK] Model path:", ai.model_path)
        print("[OK] Database:", ai.database_path)
        print("[OK] Server:", ai.server_url)

        report.sdk_success = True

        return True

    except Exception as error:

        report.sdk_success = False

        message = (
            f"SDK initialization failed: "
            f"{type(error).__name__}: {error}"
        )

        report.warnings.append(message)

        print("[FAILED]", message)

        traceback.print_exc()

        return False

    finally:

        if ai is not None:

            try:

                ai.close()

                print("[OK] SDK resources closed.")

            except Exception as error:

                report.warnings.append(
                    f"SDK cleanup failed: {error}"
                )

                print(
                    "[WARNING] SDK cleanup:",
                    error,
                )


# ============================================================
# OLD ABSOLUTE IMPORT REPORT
# ============================================================

def old_import_audit(
    report: RepairReport,
) -> None:

    print("\n" + "-" * 65)
    print("PHASE 6 - LEGACY IMPORT AUDIT")
    print("-" * 65)

    found = False

    for file_path in find_python_files():

        try:

            source = file_path.read_text(
                encoding="utf-8"
            )

            tree = ast.parse(source)

        except (OSError, UnicodeError, SyntaxError):
            continue

        for node in ast.walk(tree):

            if isinstance(node, ast.ImportFrom):

                module = node.module or ""

                if (
                    module == "veil"
                    or module.startswith("veil.")
                ):

                    found = True

                    message = (
                        f"{file_path.relative_to(ROOT)}:"
                        f"{node.lineno} -> {module}"
                    )

                    report.warnings.append(
                        "Legacy import remains: " + message
                    )

                    print("[WARNING]", message)

            elif isinstance(node, ast.Import):

                for alias in node.names:

                    if (
                        alias.name == "veil"
                        or alias.name.startswith("veil.")
                    ):

                        found = True

                        message = (
                            f"{file_path.relative_to(ROOT)}:"
                            f"{node.lineno} -> {alias.name}"
                        )

                        report.warnings.append(
                            "Legacy direct import needs manual review: "
                            + message
                        )

                        print("[WARNING]", message)

    if not found:
        print("[OK] No legacy veil imports found.")


# ============================================================
# MAIN REPAIR PROCESS
# ============================================================

def main() -> None:

    report = RepairReport()

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    print("=" * 65)
    print("              VEIL AI COMPLETE REPAIR")
    print("=" * 65)

    print("Project directory:", ROOT)
    print("Package name:", PACKAGE_NAME)
    print("Backup directory:", BACKUP_DIR)

    if PACKAGE_NAME != "veilai":

        print(
            "\n[WARNING] Expected package folder name: veilai"
        )

    files = find_python_files()

    report.scanned = len(files)

    print("\nPython files found:", len(files))

    # --------------------------------------------------------
    # PHASE 1: BUILD INDEX
    # --------------------------------------------------------

    print("\n" + "-" * 65)
    print("PHASE 1 - MODULE AND SYMBOL INDEX")
    print("-" * 65)

    symbol_index = build_symbol_index()

    print(
        "[OK] Indexed modules:",
        len(symbol_index),
    )

    # --------------------------------------------------------
    # PHASE 2: REPAIR FILES
    # --------------------------------------------------------

    print("\n" + "-" * 65)
    print("PHASE 2 - AUTOMATIC SOURCE REPAIR")
    print("-" * 65)

    for file_path in files:

        repair_file(
            file_path,
            symbol_index,
            report,
            timestamp,
        )

    # Rebuild after file modifications.
    symbol_index = build_symbol_index()

    # --------------------------------------------------------
    # PHASE 3: SYNTAX
    # --------------------------------------------------------

    syntax_audit(report)

    # --------------------------------------------------------
    # PHASE 4: INTERNAL IMPORTS
    # --------------------------------------------------------

    internal_import_audit(report)

    # --------------------------------------------------------
    # PHASE 5: RUNTIME IMPORT
    # --------------------------------------------------------

    runtime_import_test(report)

    # --------------------------------------------------------
    # PHASE 6: SDK
    # --------------------------------------------------------

    sdk_initialization_test(report)

    # --------------------------------------------------------
    # PHASE 7: LEGACY IMPORTS
    # --------------------------------------------------------

    old_import_audit(report)

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    report.print_report()


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\n[STOPPED] Repair interrupted by user.")

    except Exception as error:

        print(
            "\n[CRITICAL ERROR]",
            type(error).__name__,
            error,
        )

        traceback.print_exc()
