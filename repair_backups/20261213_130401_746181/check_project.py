
from pathlib import Path
import ast
import sys
import traceback

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent

if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))

print("=" * 55)
print("             VEIL AI PROJECT AUDIT")
print("=" * 55)

required_files = [
    "__init__.py",
    "api.py",
    "config.py",
    "model_manager.py",
    "core/__init__.py",
    "core/ai.py",
    "memory/__init__.py",
    "memory/database.py",
    "memory/manager.py",
]

missing = []
for relative in required_files:
    path = ROOT / relative

    if path.is_file():
        print(f"[OK]      {relative}")
    else:
        print(f"[MISSING] {relative}")
        missing.append(relative)

print("\n" + "-" * 55)
print("PYTHON SYNTAX CHECK")
print("-" * 55)

syntax_errors = []

for file in ROOT.rglob("*.py"):
    if "__pycache__" in file.parts:
        continue

    try:
        source = file.read_text(encoding="utf-8")
        ast.parse(source, filename=str(file))
        print(f"[OK] {file.relative_to(ROOT)}")

    except Exception as error:
        syntax_errors.append((file, error))
        print(f"[ERROR] {file.relative_to(ROOT)}: {error}")

print("\n" + "-" * 55)
print("PACKAGE IMPORT TEST")
print("-" * 55)

import_success = False

try:
    import veilai

    from veilai import VEIL
    from veilai import AppConfig

    print("[OK] veilai")
    print("[OK] VEIL")
    print("[OK] AppConfig")

    import_success = True

except Exception:
    print("[FAILED] Package import")
    traceback.print_exc()

print("\n" + "-" * 55)
print("SDK INITIALIZATION TEST")
print("-" * 55)

sdk_success = False

if import_success:
    ai = None

    try:
        ai = VEIL(auto_start=False)

        print("[OK] SDK initialized")
        print("[OK] Model path:", ai.model_path)
        print("[OK] Database:", ai.database_path)
        print("[OK] Server:", ai.server_url)

        sdk_success = True

    except Exception:
        print("[FAILED] SDK initialization")
        traceback.print_exc()

    finally:
        if ai is not None:
            try:
                ai.close()
                print("[OK] SDK closed")
            except Exception:
                print("[FAILED] SDK cleanup")
                traceback.print_exc()

print("\n" + "=" * 55)
print("                 AUDIT SUMMARY")
print("=" * 55)

print("Missing files:", len(missing))
print("Syntax errors:", len(syntax_errors))
print("Package import:", "PASS" if import_success else "FAIL")
print("SDK initialization:", "PASS" if sdk_success else "FAIL")

if not missing and not syntax_errors and import_success and sdk_success:
    print("\nRESULT: BASIC PROJECT CHECK PASSED")
else:
    print("\nRESULT: PROJECT NEEDS REPAIR")

print("=" * 55)
