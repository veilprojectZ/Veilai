
from __future__ import annotations

import ast
import re
import shutil
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BACKUP_DIR = ROOT / "repair_backups"

PACKAGE_NAME = "veilai"

IMPORT_PATTERN = re.compile(
    r"^(\s*)(from|import)\s+veil(?=\.|\s|$)"
)


def find_python_files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
        and BACKUP_DIR not in path.parents
    ]


def convert_import_line(line: str) -> str:
    """
    Convert old package imports to package-relative imports.

    Examples:
        from veil.config import AppConfig
        -> from .config import AppConfig

        from veil.core.ai import AIEngine
        -> from .core.ai import AIEngine

        import veil.config
        -> from . import config

    Only handles direct old-package imports.
    """

    match = IMPORT_PATTERN.match(line)

    if not match:
        return line

    indentation, import_type = match.groups()

    if import_type == "from":
        return re.sub(
            r"^(\s*)from\s+veil\.",
            r"\1from .",
            line,
            count=1,
        )

    # import veil.config is converted into a relative import.
    match_import = re.match(
        r"^(\s*)import\s+veil\.([A-Za-z_][\w.]*)\s*$",
        line.rstrip("\r\n"),
    )

    if match_import:
        indentation, module = match_import.groups()
        newline = "\n" if line.endswith("\n") else ""
        return f"{indentation}from . import {module}{newline}"

    return line


def create_backup(file_path: Path) -> Path:
    relative_path = file_path.relative_to(ROOT)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    backup_path = (
        BACKUP_DIR
        / timestamp
        / relative_path
    )

    backup_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(file_path, backup_path)

    return backup_path


def validate_python(source: str, filename: str) -> bool:
    try:
        ast.parse(source, filename=filename)
        return True

    except SyntaxError as error:
        print(
            f"[SYNTAX ERROR] {filename}: "
            f"line {error.lineno}: {error.msg}"
        )
        return False


def repair_file(file_path: Path) -> bool:
    relative_path = file_path.relative_to(ROOT)

    try:
        original = file_path.read_text(encoding="utf-8")

    except (OSError, UnicodeError) as error:
        print(f"[READ ERROR] {relative_path}: {error}")
        return False

    lines = original.splitlines(keepends=True)

    repaired_lines = [
        convert_import_line(line)
        for line in lines
    ]

    repaired = "".join(repaired_lines)

    if repaired == original:
        return False

    if not validate_python(repaired, str(relative_path)):
        print(f"[SKIPPED] {relative_path}")
        return False

    try:
        backup = create_backup(file_path)

        file_path.write_text(
            repaired,
            encoding="utf-8",
        )

        print(f"[FIXED] {relative_path}")
        print(f"        Backup: {backup.relative_to(ROOT)}")

        return True

    except OSError as error:
        print(f"[WRITE ERROR] {relative_path}: {error}")
        return False


def check_old_imports() -> list[tuple[Path, int, str]]:
    problems = []

    for file_path in find_python_files():
        try:
            lines = file_path.read_text(
                encoding="utf-8"
            ).splitlines()

        except (OSError, UnicodeError):
            continue

        for number, line in enumerate(lines, start=1):
            if IMPORT_PATTERN.match(line):
                problems.append(
                    (
                        file_path.relative_to(ROOT),
                        number,
                        line.strip(),
                    )
                )

    return problems


def main() -> None:
    print("=" * 55)
    print("           VEIL IMPORT REPAIR TOOL")
    print("=" * 55)

    files = find_python_files()

    print(f"\nPython files found: {len(files)}")
    print("Project:", ROOT)

    repaired_count = 0

    print("\n[PHASE 1] Repairing imports")
    print("-" * 55)

    for file_path in files:
        if repair_file(file_path):
            repaired_count += 1

    print("\n[PHASE 2] Final validation")
    print("-" * 55)

    remaining = check_old_imports()

    if remaining:
        print("[WARNING] Old imports still exist:")

        for path, line_number, content in remaining:
            print(f"{path}:{line_number} -> {content}")

    else:
        print("[OK] No old veil imports found.")

    syntax_errors = 0

    for file_path in find_python_files():
        try:
            source = file_path.read_text(encoding="utf-8")
            ast.parse(source, filename=str(file_path))

        except (OSError, UnicodeError, SyntaxError):
            syntax_errors += 1
            print(f"[ERROR] {file_path.relative_to(ROOT)}")

    print("\n" + "=" * 55)
    print("                 REPAIR REPORT")
    print("=" * 55)

    print("Files scanned:", len(files))
    print("Files repaired:", repaired_count)
    print("Remaining old imports:", len(remaining))
    print("Syntax errors:", syntax_errors)

    if not remaining and syntax_errors == 0:
        print("\nRESULT: IMPORT REPAIR SUCCESSFUL")
    else:
        print("\nRESULT: MANUAL INSPECTION REQUIRED")

    print("=" * 55)


if __name__ == "__main__":
    main()
