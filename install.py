
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time

from pathlib import Path


# ============================================================
# VEIL INSTALLER
# ============================================================

APP_NAME = "VEIL AI"
APP_VERSION = "0.2.0"

ROOT = Path(__file__).resolve().parent
TOOLS_DIR = ROOT / ".tools"
LLAMA_DIR = TOOLS_DIR / "llama.cpp"
LLAMA_BUILD_DIR = LLAMA_DIR / "build"
LLAMA_BIN_DIR = LLAMA_BUILD_DIR / "bin"

REQUIRED_DIRECTORIES = [
    "core",
    "memory",
    "knowledge",
    "models",
    "data",
    "logs",
    "tests",
]

LLAMA_REPOSITORY = (
    "https://github.com/ggml-org/llama.cpp.git"
)


# ============================================================
# TERMINAL
# ============================================================

class Terminal:

    @staticmethod
    def info(message: str):
        print(f"[INFO] {message}")

    @staticmethod
    def success(message: str):
        print(f"[ OK ] {message}")

    @staticmethod
    def warning(message: str):
        print(f"[WARN] {message}")

    @staticmethod
    def error(message: str):
        print(f"[FAIL] {message}")

    @staticmethod
    def section(message: str):
        print()
        print("=" * 60)
        print(f" {message}")
        print("=" * 60)


# ============================================================
# INSTALLATION MANAGER
# ============================================================

class InstallationManager:

    def __init__(
        self,
        install_dev: bool = False,
        install_llama: bool = False,
        assume_yes: bool = False,
    ):
        self.install_dev = install_dev
        self.install_llama = install_llama
        self.assume_yes = assume_yes

        self.is_termux = (
            "com.termux" in os.getenv(
                "PREFIX", ""
            )
            or "com.termux" in os.getenv(
                "HOME", ""
            )
        )

        self.results: dict[str, bool] = {}

    # --------------------------------------------------------
    # MAIN
    # --------------------------------------------------------

    def run(self) -> int:

        self._banner()

        steps = [
            ("Python environment", self.check_python),
            ("Project directories", self.create_directories),
            ("System tools", self.check_system_tools),
            ("Python packages", self.install_python_packages),
            ("Llama server", self.prepare_llama),
            ("Model files", self.check_models),
            ("Project imports", self.check_project_imports),
        ]

        for name, function in steps:
            Terminal.section(name)

            try:
                result = function()
                self.results[name] = bool(result)

            except KeyboardInterrupt:
                Terminal.warning(
                    "Installation interrupted by user."
                )
                return 130

            except Exception as exc:
                self.results[name] = False
                Terminal.error(str(exc))

        self.print_report()

        return (
            0
            if all(self.results.values())
            else 1
        )

    # --------------------------------------------------------
    # BANNER
    # --------------------------------------------------------

    @staticmethod
    def _banner():

        print()
        print("=" * 60)
        print("                 VEIL AI INSTALLER")
        print(f"                    v{APP_VERSION}")
        print("=" * 60)
        print(" Offline-first AI framework")
        print(" Python | SQLite | llama.cpp")
        print("=" * 60)

    # --------------------------------------------------------
    # CONFIRMATION
    # --------------------------------------------------------

    def confirm(self, message: str) -> bool:

        if self.assume_yes:
            return True

        answer = input(
            f"{message} [y/N]: "
        ).strip().lower()

        return answer in {
            "y",
            "yes",
            "e",
            "evet",
        }

    # --------------------------------------------------------
    # COMMAND EXECUTION
    # --------------------------------------------------------

    @staticmethod
    def run_command(
        command: list[str],
        cwd: Path | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess:

        return subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            check=check,
            text=True,
        )

    # --------------------------------------------------------
    # PYTHON
    # --------------------------------------------------------

    def check_python(self) -> bool:

        version = sys.version_info

        Terminal.info(
            f"Python: {platform.python_version()}"
        )

        if version < (3, 10):
            Terminal.error(
                "VEIL requires Python 3.10 or newer."
            )
            return False

        Terminal.success(
            "Python version is supported."
        )

        return True

    # --------------------------------------------------------
    # DIRECTORIES
    # --------------------------------------------------------

    def create_directories(self) -> bool:

        for directory in REQUIRED_DIRECTORIES:

            path = ROOT / directory

            path.mkdir(
                parents=True,
                exist_ok=True,
            )

            Terminal.success(
                f"Directory ready: {directory}/"
            )

        TOOLS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        return True

    # --------------------------------------------------------
    # SYSTEM TOOLS
    # --------------------------------------------------------

    def check_system_tools(self) -> bool:

        required = [
            "git",
            "cmake",
            "make",
        ]

        optional = [
            "clang",
            "ninja",
        ]

        for tool in required:
            if shutil.which(tool):
                Terminal.success(
                    f"{tool} found."
                )
            else:
                Terminal.warning(
                    f"{tool} is not installed."
                )

        for tool in optional:
            if shutil.which(tool):
                Terminal.info(
                    f"Optional tool found: {tool}"
                )

        if self.is_termux:
            Terminal.success(
                "Termux environment detected."
            )
        else:
            Terminal.info(
                "Non-Termux environment detected."
            )

        return True

    # --------------------------------------------------------
    # TERMUX DEPENDENCIES
    # --------------------------------------------------------

    def install_termux_dependencies(self) -> bool:

        if not self.is_termux:
            Terminal.warning(
                "Termux dependency installation skipped."
            )
            return False

        packages = [
            "python",
            "git",
            "cmake",
            "clang",
            "make",
            "pkg-config",
        ]

        if not self.confirm(
            "Install required Termux packages?"
        ):
            Terminal.warning(
                "System package installation skipped."
            )
            return False

        command = [
            "pkg",
            "install",
            "-y",
            *packages,
        ]

        self.run_command(command)

        Terminal.success(
            "Termux dependencies installed."
        )

        return True

    # --------------------------------------------------------
    # PYTHON PACKAGES
    # --------------------------------------------------------

    def install_python_packages(self) -> bool:

        if not self.install_dev:
            Terminal.info(
                "Development dependencies were not requested."
            )
            Terminal.info(
                "VEIL core uses the Python standard library."
            )
            return True

        requirements = ROOT / "requirements.txt"

        if not requirements.exists():
            Terminal.warning(
                "requirements.txt was not found."
            )
            return False

        Terminal.info(
            "Installing development dependencies..."
        )

        self.run_command([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements),
        ])

        Terminal.success(
            "Python development packages installed."
        )

        return True

    # --------------------------------------------------------
    # LLAMA SERVER DETECTION
    # --------------------------------------------------------

    def find_llama_server(self) -> str | None:

        environment_path = os.getenv(
            "VEIL_SERVER_BIN"
        )

        candidates = [
            environment_path,
            shutil.which("llama-server"),
            str(
                LLAMA_BIN_DIR / "llama-server"
            ),
        ]

        for candidate in candidates:

            if not candidate:
                continue

            path = Path(candidate).expanduser()

            if path.is_file() and os.access(
                path,
                os.X_OK,
            ):
                return str(path.resolve())

        return None

    # --------------------------------------------------------
    # LLAMA BUILD
    # --------------------------------------------------------

    def prepare_llama(self) -> bool:

        existing = self.find_llama_server()

        if existing:
            Terminal.success(
                f"llama-server found: {existing}"
            )
            return True

        if not self.install_llama:
            Terminal.warning(
                "llama-server was not found."
            )
            Terminal.info(
                "Use --install-llama-cpp to build it."
            )
            return False

        if not self.is_termux:
            Terminal.error(
                "Automatic llama.cpp building is currently "
                "configured only for Termux."
            )
            return False

        if not self.confirm(
            "Build llama.cpp locally? This may take a while."
        ):
            Terminal.warning(
                "llama.cpp build skipped."
            )
            return False

        return self.build_llama()

    def build_llama(self) -> bool:

        if not shutil.which("git"):
            raise RuntimeError(
                "Git is required."
            )

        if not shutil.which("cmake"):
            raise RuntimeError(
                "CMake is required."
            )

        if not LLAMA_DIR.exists():

            Terminal.info(
                "Cloning llama.cpp..."
            )

            self.run_command([
                "git",
                "clone",
                "--depth",
                "1",
                LLAMA_REPOSITORY,
                str(LLAMA_DIR),
            ])

        else:
            Terminal.info(
                "Existing llama.cpp source found."
            )

        LLAMA_BUILD_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        Terminal.info(
            "Configuring llama.cpp..."
        )

        self.run_command([
            "cmake",
            "-S",
            str(LLAMA_DIR),
            "-B",
            str(LLAMA_BUILD_DIR),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_OPENMP=OFF",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
        ])

        Terminal.info(
            "Compiling llama-server. This may take time."
        )

        cpu_count = os.cpu_count() or 2

        # Limit parallel compilation to reduce RAM pressure.
        jobs = max(
            1,
            min(2, cpu_count),
        )

        self.run_command([
            "cmake",
            "--build",
            str(LLAMA_BUILD_DIR),
            "--target",
            "llama-server",
            "-j",
            str(jobs),
        ])

        server = LLAMA_BIN_DIR / "llama-server"

        if not server.exists():

            # Some CMake versions use a different output path.
            matches = list(
                LLAMA_BUILD_DIR.rglob(
                    "llama-server"
                )
            )

            if not matches:
                raise RuntimeError(
                    "llama-server binary was not generated."
                )

            server = matches[0]

        if not os.access(server, os.X_OK):
            server.chmod(
                server.stat().st_mode | 0o111
            )

        Terminal.success(
            f"llama-server built: {server}"
        )

        print()
        print(
            "Set this environment variable before running VEIL:"
        )
        print(
            f'export VEIL_SERVER_BIN="{server}"'
        )

        return True

    # --------------------------------------------------------
    # MODEL CHECK
    # --------------------------------------------------------

    def check_models(self) -> bool:

        models_dir = ROOT / "models"

        models = list(
            models_dir.glob("*.gguf")
        )

        if not models:
            Terminal.warning(
                "No GGUF model was found."
            )

            Terminal.info(
                "Place your selected GGUF model inside models/."
            )

            return False

        for model in models:

            size_gb = (
                model.stat().st_size
                / (1024 ** 3)
            )

            Terminal.success(
                f"{model.name} ({size_gb:.2f} GB)"
            )

        return True

    # --------------------------------------------------------
    # IMPORT CHECK
    # --------------------------------------------------------

    def check_project_imports(self) -> bool:

        parent = str(ROOT.parent)

        if parent not in sys.path:
            sys.path.insert(0, parent)

        try:
            import veilai

            Terminal.success(
                "veilai package imported."
            )

            Terminal.info(
                f"Package version: "
                f"{getattr(veilai, '__version__', 'unknown')}"
            )

            return True

        except Exception as exc:

            Terminal.error(
                f"Package import failed: {exc}"
            )

            return False

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    def print_report(self):

        Terminal.section(
            "INSTALLATION REPORT"
        )

        for name, result in self.results.items():

            status = (
                "OK"
                if result
                else "NEEDS ATTENTION"
            )

            print(
                f"{name:<25} : {status}"
            )

        print()
        print("=" * 60)

        if all(self.results.values()):
            Terminal.success(
                "All requested setup checks passed."
            )
        else:
            Terminal.warning(
                "Some setup steps need attention."
            )

        print("=" * 60)

        Terminal.info(
            f"Project directory: {ROOT}"
        )


# ============================================================
# CLI
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description="VEIL AI installation utility."
    )

    parser.add_argument(
        "--dev",
        action="store_true",
        help="Install development dependencies.",
    )

    parser.add_argument(
        "--install-llama-cpp",
        action="store_true",
        help="Build llama.cpp and llama-server.",
    )

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Automatically confirm supported installation steps.",
    )

    args = parser.parse_args()

    installer = InstallationManager(
        install_dev=args.dev,
        install_llama=args.install_llama_cpp,
        assume_yes=args.yes,
    )

    return installer.run()


if __name__ == "__main__":
    raise SystemExit(main())
