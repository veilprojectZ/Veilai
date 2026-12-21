#!/usr/bin/env python3
"""VEIL AI Render installer and launcher.

This script is intentionally separate from install.py. It prepares a CPU-only
llama.cpp server, downloads the pinned Qwen3-4B GGUF model, checks Render
resource limits, and launches an authenticated OpenAI-compatible endpoint.

Default model:
    Qwen/Qwen3-4B-GGUF
    Qwen3-4B-Q4_K_M.gguf

Important: Render Free has only 512 MiB RAM. This model cannot run on that
plan. The installer checks the container memory limit and exits before pulling
large files when the machine is undersized.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


APP_NAME = "VEIL AI RENDER INSTALLER"
APP_VERSION = "1.0.0"

MODEL_REPOSITORY = "Qwen/Qwen3-4B-GGUF"
MODEL_FILENAME = "Qwen3-4B-Q4_K_M.gguf"
MODEL_URL = (
    "https://huggingface.co/"
    f"{MODEL_REPOSITORY}/resolve/main/{MODEL_FILENAME}"
)
# SHA-256 published on the official Hugging Face model file page.
MODEL_SHA256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
# Hugging Face reports this quantization as approximately 2.5 GB.
MODEL_MIN_BYTES = 2_300_000_000
GIB = 1024 ** 3

LLAMA_REPOSITORY = "https://github.com/ggml-org/llama.cpp.git"


class InstallerError(RuntimeError):
    """Expected installation or runtime setup failure."""


class Terminal:
    @staticmethod
    def info(message: str) -> None:
        print(f"[INFO] {message}", flush=True)

    @staticmethod
    def success(message: str) -> None:
        print(f"[ OK ] {message}", flush=True)

    @staticmethod
    def warning(message: str) -> None:
        print(f"[WARN] {message}", flush=True)

    @staticmethod
    def error(message: str) -> None:
        print(f"[FAIL] {message}", flush=True)

    @staticmethod
    def section(message: str) -> None:
        print("\n" + "=" * 68, flush=True)
        print(f" {message}", flush=True)
        print("=" * 68, flush=True)


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise InstallerError(f"{name} must be an integer.") from exc
    if not minimum <= value <= maximum:
        raise InstallerError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return value


def detect_memory_limit() -> int | None:
    """Return the container memory limit in bytes where Linux exposes one."""
    candidates = (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    )
    for path in candidates:
        try:
            raw = path.read_text(encoding="ascii").strip()
            if not raw or raw == "max":
                continue
            value = int(raw)
            # cgroup v1 can report a huge sentinel when no limit is applied.
            if 0 < value < (1 << 60):
                return value
        except (OSError, ValueError):
            pass

    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        value = int(pages * page_size)
        return value if value > 0 else None
    except (ValueError, OSError, AttributeError):
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RenderConfig:
    root: Path
    model_dir: Path
    model_path: Path
    tools_dir: Path
    llama_source_dir: Path
    llama_build_dir: Path
    server_binary: Path | None
    is_render: bool
    host: str
    port: int
    context_size: int
    threads: int
    min_ram_bytes: int
    min_disk_bytes: int
    startup_timeout: int
    api_key: str

    @classmethod
    def from_environment(cls, root: Path) -> "RenderConfig":
        render_detected = bool(
            os.getenv("RENDER")
            or os.getenv("RENDER_SERVICE_ID")
            or os.getenv("RENDER_INSTANCE_ID")
        )

        # Set VEIL_MODEL_DIR=/var/data/models when a paid Render disk is
        # mounted at /var/data. Without it, the model uses the app filesystem.
        model_dir = Path(
            os.getenv("VEIL_MODEL_DIR", str(root / "models"))
        ).expanduser().resolve()
        tools_dir = Path(
            os.getenv("VEIL_RENDER_TOOLS", str(root / ".render-tools"))
        ).expanduser().resolve()
        llama_source_dir = Path(
            os.getenv(
                "VEIL_LLAMA_SOURCE",
                str(tools_dir / "llama.cpp"),
            )
        ).expanduser().resolve()
        llama_build_dir = Path(
            os.getenv(
                "VEIL_LLAMA_BUILD_DIR",
                str(llama_source_dir / "build"),
            )
        ).expanduser().resolve()

        server_override = os.getenv("VEIL_SERVER_BIN", "").strip()
        server_binary = (
            Path(server_override).expanduser().resolve()
            if server_override
            else None
        )

        host_default = "0.0.0.0" if render_detected else "127.0.0.1"
        host = os.getenv("VEIL_BIND_HOST", host_default).strip()
        if not host:
            raise InstallerError("VEIL_BIND_HOST cannot be empty.")

        port = _env_int("PORT", 10000 if render_detected else 8080, 1, 65535)
        context_size = _env_int("VEIL_CONTEXT_SIZE", 2048, 512, 32768)
        cpu_count = os.cpu_count() or 1
        threads_default = max(1, min(cpu_count, 2))
        threads = _env_int("VEIL_THREADS", threads_default, 1, 64)
        min_ram_gb = float(os.getenv("VEIL_MIN_RAM_GB", "4.0"))
        min_disk_gb = float(os.getenv("VEIL_MIN_FREE_DISK_GB", "3.2"))
        if min_ram_gb <= 0 or min_disk_gb <= 0:
            raise InstallerError("Resource thresholds must be positive.")
        startup_timeout = _env_int(
            "VEIL_SERVER_STARTUP_TIMEOUT", 180, 15, 1800
        )

        api_key = os.getenv("VEIL_API_KEY", "").strip()
        if host not in {"127.0.0.1", "localhost", "::1"} and not api_key:
            raise InstallerError(
                "VEIL_API_KEY is required when binding to a public interface. "
                "Set it as a Render Environment Variable/Secret."
            )

        return cls(
            root=root.resolve(),
            model_dir=model_dir,
            model_path=model_dir / MODEL_FILENAME,
            tools_dir=tools_dir,
            llama_source_dir=llama_source_dir,
            llama_build_dir=llama_build_dir,
            server_binary=server_binary,
            is_render=render_detected,
            host=host,
            port=port,
            context_size=context_size,
            threads=threads,
            min_ram_bytes=int(min_ram_gb * GIB),
            min_disk_bytes=int(min_disk_gb * GIB),
            startup_timeout=startup_timeout,
            api_key=api_key,
        )


class RenderInstaller:
    def __init__(self, config: RenderConfig, args: argparse.Namespace):
        self.config = config
        self.args = args
        self.server_process: subprocess.Popen[bytes] | None = None

    def banner(self) -> None:
        print("\n" + "=" * 68)
        print(f"             {APP_NAME}")
        print(f"                    v{APP_VERSION}")
        print("=" * 68)
        print(" Runtime: Python + llama.cpp + Qwen3-4B GGUF")
        print(" Model:   Q4_K_M | CPU inference | 2K context default")
        print("=" * 68, flush=True)

    def run(self) -> int:
        self.banner()
        try:
            Terminal.section("ENVIRONMENT AND RESOURCE PREFLIGHT")
            self.check_python()
            self.print_environment()
            self.check_resources()
            self.prepare_directories()

            if self.args.check_only:
                Terminal.success("Preflight checks passed.")
                return 0

            Terminal.section("LLAMA.CPP SERVER")
            server = self.find_server_binary()
            if server is None:
                if self.args.skip_build:
                    raise InstallerError(
                        "llama-server was not found and --skip-build was set. "
                        "Set VEIL_SERVER_BIN or allow the installer to build it."
                    )
                server = self.build_llama_server()
            Terminal.success(f"llama-server: {server}")

            Terminal.section("QWEN3-4B MODEL")
            self.prepare_model()

            if self.args.download_only:
                Terminal.success("Model preparation completed (--download-only).")
                return 0

            Terminal.section("SECURE MODEL SERVER")
            self.launch_server(server)
            return 0

        except KeyboardInterrupt:
            Terminal.warning("Interrupted by signal/user.")
            self.stop_server()
            return 130
        except InstallerError as exc:
            Terminal.error(str(exc))
            return 2
        except subprocess.CalledProcessError as exc:
            Terminal.error(
                f"Command failed with exit code {exc.returncode}: {exc.cmd}"
            )
            return 3
        except Exception as exc:
            Terminal.error(f"Unexpected installer error: {type(exc).__name__}: {exc}")
            return 4

    def check_python(self) -> None:
        Terminal.info(f"Python: {platform.python_version()}")
        if sys.version_info < (3, 10):
            raise InstallerError("VEIL Render requires Python 3.10 or newer.")
        if platform.system() != "Linux":
            Terminal.warning("This profile is designed for Linux/Render.")

    def print_environment(self) -> None:
        Terminal.info(f"Render detected: {'yes' if self.config.is_render else 'no'}")
        Terminal.info(f"Bind address: {self.config.host}:{self.config.port}")
        Terminal.info(f"Model directory: {self.config.model_dir}")
        Terminal.info(f"Model: {MODEL_REPOSITORY}/{MODEL_FILENAME}")
        Terminal.info(f"Context size: {self.config.context_size}")
        Terminal.info(f"CPU threads: {self.config.threads}")
        Terminal.info(
            "API authentication: "
            + ("enabled" if self.config.api_key else "local-only")
        )

    def check_resources(self) -> None:
        memory_limit = detect_memory_limit()
        if memory_limit is None:
            Terminal.warning("Could not determine cgroup RAM limit.")
        else:
            Terminal.info(f"Detected memory limit: {memory_limit / GIB:.2f} GiB")
            if memory_limit < self.config.min_ram_bytes:
                raise InstallerError(
                    "Insufficient RAM for Qwen3-4B Q4_K_M. "
                    f"Detected {memory_limit / GIB:.2f} GiB; "
                    f"configured minimum is {self.config.min_ram_bytes / GIB:.1f} GiB. "
                    "Render Free provides 512 MiB and cannot run this model. "
                    "Use a larger-memory compute plan or choose a hosted inference "
                    "provider instead. You can set VEIL_MIN_RAM_GB to adjust the "
                    "preflight threshold only when you know the workload fits; "
                    "lowering it does not create more RAM."
                )

        usage = shutil.disk_usage(self.config.model_dir.parent if self.config.model_dir.parent.exists() else self.config.root)
        Terminal.info(f"Available disk: {usage.free / GIB:.2f} GiB")
        if usage.free < self.config.min_disk_bytes:
            raise InstallerError(
                "Insufficient free disk space for the Qwen GGUF file and temporary "
                "download. Provide at least "
                f"{self.config.min_disk_bytes / GIB:.1f} GiB free, preferably more."
            )

    def prepare_directories(self) -> None:
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.config.tools_dir.mkdir(parents=True, exist_ok=True)
        Terminal.success("Model and tool directories are ready.")

    @staticmethod
    def _run(command: Sequence[str], cwd: Path | None = None) -> None:
        Terminal.info("$ " + " ".join(str(x) for x in command))
        subprocess.run(
            list(command),
            cwd=str(cwd) if cwd else None,
            check=True,
            text=True,
        )

    def find_server_binary(self) -> Path | None:
        candidates: list[Path] = []
        if self.config.server_binary:
            candidates.append(self.config.server_binary)

        path_server = shutil.which("llama-server")
        if path_server:
            candidates.append(Path(path_server))

        candidates.extend(
            [
                self.config.llama_build_dir / "bin" / "llama-server",
                self.config.llama_build_dir / "bin" / "llama-server.exe",
                self.config.root / ".tools" / "llama.cpp" / "build" / "bin" / "llama-server",
            ]
        )
        for candidate in candidates:
            try:
                resolved = candidate.expanduser().resolve()
                if resolved.is_file() and os.access(resolved, os.X_OK):
                    return resolved
            except OSError:
                continue
        return None

    def ensure_cmake(self) -> str:
        cmake = shutil.which("cmake")
        if cmake:
            return cmake
        Terminal.warning("CMake was not found; attempting pip-based CMake installation.")
        self._run([sys.executable, "-m", "pip", "install", "cmake"])
        cmake = shutil.which("cmake")
        if not cmake:
            user_bin = Path.home() / ".local" / "bin" / "cmake"
            if user_bin.is_file() and os.access(user_bin, os.X_OK):
                cmake = str(user_bin)
        if not cmake:
            raise InstallerError(
                "CMake installation did not produce a usable cmake executable. "
                "Install CMake in the Render build environment."
            )
        return cmake

    def build_llama_server(self) -> Path:
        git = shutil.which("git")
        if not git:
            raise InstallerError("Git is required to obtain llama.cpp source code.")
        cmake = self.ensure_cmake()

        source = self.config.llama_source_dir
        if not (source / "CMakeLists.txt").is_file():
            source.parent.mkdir(parents=True, exist_ok=True)
            if source.exists():
                shutil.rmtree(source)
            self._run(
                [git, "clone", "--depth", "1", LLAMA_REPOSITORY, str(source)]
            )
        else:
            Terminal.info(f"Using existing llama.cpp source: {source}")

        self.config.llama_build_dir.mkdir(parents=True, exist_ok=True)
        build = self.config.llama_build_dir
        configure = [
            cmake,
            "-S", str(source),
            "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_NATIVE=OFF",
            "-DGGML_OPENMP=ON",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_EXAMPLES=OFF",
            "-DLLAMA_BUILD_TOOLS=ON",
        ]
        self._run(configure)

        # One build job limits memory spikes on smaller Render machines.
        self._run(
            [cmake, "--build", str(build), "--config", "Release", "--target", "llama-server", "-j", "1"]
        )

        built = build / "bin" / "llama-server"
        if not built.is_file():
            matches = list(build.rglob("llama-server"))
            matches = [item for item in matches if item.is_file()]
            if not matches:
                raise InstallerError("llama-server build completed but binary was not found.")
            built = matches[0]
        if not os.access(built, os.X_OK):
            built.chmod(built.stat().st_mode | 0o111)
        return built.resolve()

    def _download_with_urllib(self, url: str, destination: Path) -> None:
        """Resumable standard-library downloader used when curl is unavailable."""
        offset = destination.stat().st_size if destination.exists() else 0
        headers = {"User-Agent": f"VEIL-AI-Render/{APP_VERSION}"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(url, headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except urllib.error.URLError as exc:
            raise InstallerError(f"Model download failed: {exc}") from exc

        status = getattr(response, "status", 200)
        mode = "ab" if offset and status == 206 else "wb"
        if offset and status != 206:
            Terminal.warning("Server did not resume the partial file; restarting download.")
        written = offset if mode == "ab" else 0
        last_report = time.monotonic()
        with response, destination.open(mode) as output:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                written += len(chunk)
                now = time.monotonic()
                if now - last_report >= 10:
                    Terminal.info(f"Downloaded {written / GIB:.2f} GiB so far...")
                    last_report = now
            output.flush()
            os.fsync(output.fileno())

    def download_model(self) -> None:
        target = self.config.model_path
        partial = target.with_suffix(target.suffix + ".part")

        if target.is_file():
            if target.stat().st_size >= MODEL_MIN_BYTES:
                existing_hash = sha256_file(target)
                if existing_hash == MODEL_SHA256:
                    Terminal.success("Existing Qwen model passed SHA-256 verification.")
                    return
                if not self.args.force_download:
                    raise InstallerError(
                        "A model file with the expected name exists but its SHA-256 "
                        "does not match the pinned official file. Remove it or use "
                        "--force-download to replace it."
                    )
            elif not self.args.force_download:
                raise InstallerError(
                    "An incomplete/undersized model file exists. Use --force-download "
                    "to replace it."
                )

        if self.args.force_download:
            for path in (target, partial):
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    raise InstallerError(f"Could not remove {path}: {exc}") from exc

        Terminal.info(f"Downloading {MODEL_FILENAME} from Hugging Face...")
        Terminal.info("A partial download is retained so a later start can resume it.")

        curl = shutil.which("curl")
        if curl:
            command = [
                curl,
                "--location",
                "--fail",
                "--show-error",
                "--retry", "5",
                "--retry-delay", "3",
                "--retry-all-errors",
                "--continue-at", "-",
                "--output", str(partial),
                MODEL_URL,
            ]
            self._run(command)
        else:
            self._download_with_urllib(MODEL_URL, partial)

        if not partial.is_file() or partial.stat().st_size < MODEL_MIN_BYTES:
            raise InstallerError(
                "Downloaded model is smaller than expected. The .part file was kept; "
                "restart the installer to retry/resume."
            )

        Terminal.info("Verifying model SHA-256 (this reads the full 2.5 GB file)...")
        actual_hash = sha256_file(partial)
        if actual_hash != MODEL_SHA256:
            raise InstallerError(
                "Model SHA-256 mismatch. The partial file was not promoted to the "
                "active model. Remove the .part file and retry."
            )

        os.replace(partial, target)
        Terminal.success(f"Model downloaded and verified: {target}")

    def prepare_model(self) -> None:
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        self.download_model()

    def _health_check(self, timeout: float = 2.0) -> bool:
        url = f"http://127.0.0.1:{self.config.port}/health"
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "VEIL-healthcheck"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return 200 <= response.status < 300
        except (OSError, urllib.error.URLError, TimeoutError):
            return False

    def launch_server(self, server: Path) -> None:
        model = self.config.model_path
        if not model.is_file():
            raise InstallerError(f"Model file does not exist: {model}")
        if self.config.host not in {"127.0.0.1", "localhost", "::1"} and not self.config.api_key:
            raise InstallerError("Refusing to expose an unauthenticated public model endpoint.")

        command = [
            str(server),
            "--model", str(model),
            "--host", self.config.host,
            "--port", str(self.config.port),
            "--ctx-size", str(self.config.context_size),
            "--threads", str(self.config.threads),
            "--threads-batch", str(self.config.threads),
            "--parallel", "1",
            "--alias", "veil-qwen3-4b",
            "--no-webui",
        ]
        child_env = os.environ.copy()
        if self.config.api_key:
            # llama.cpp reads LLAMA_API_KEY from the environment. This avoids
            # putting the secret in the process command line.
            child_env["LLAMA_API_KEY"] = self.config.api_key

        Terminal.info("Starting authenticated llama-server...")
        Terminal.info(f"Listening on {self.config.host}:{self.config.port}")
        Terminal.info("Health endpoint: /health")
        Terminal.info("OpenAI-compatible endpoint: /v1/chat/completions")
        self.server_process = subprocess.Popen(command, env=child_env)

        deadline = time.monotonic() + self.config.startup_timeout
        while time.monotonic() < deadline:
            if self.server_process.poll() is not None:
                code = self.server_process.returncode
                raise InstallerError(
                    f"llama-server exited during startup with code {code}. "
                    "Review the build/runtime logs above."
                )
            if self._health_check():
                Terminal.success("Qwen3-4B server passed its health check.")
                break
            time.sleep(2)
        else:
            self.stop_server()
            raise InstallerError(
                "llama-server did not become healthy before the startup timeout. "
                "Check RAM, context size, and server logs."
            )

        Terminal.success("VEIL model endpoint is running. Pressing stop will terminate it.")
        try:
            return_code = self.server_process.wait()
        except KeyboardInterrupt:
            self.stop_server()
            raise
        if return_code != 0:
            raise InstallerError(f"llama-server stopped with exit code {return_code}.")

    def stop_server(self) -> None:
        process = self.server_process
        if process is None or process.poll() is not None:
            return
        Terminal.warning("Stopping llama-server...")
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
        Terminal.success("llama-server stopped.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and launch VEIL AI's Qwen3-4B model server on Render."
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check runtime resources and configuration without downloading/building.",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Build/find llama-server and download/verify the model, then exit.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Do not build llama.cpp; require VEIL_SERVER_BIN or an existing binary.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Delete an existing model/partial file and download it again.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    try:
        config = RenderConfig.from_environment(root)
    except (InstallerError, ValueError) as exc:
        Terminal.error(str(exc))
        return 2
    return RenderInstaller(config, args).run()


if __name__ == "__main__":
    raise SystemExit(main())
