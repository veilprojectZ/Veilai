
from __future__ import annotations

import ast
import datetime
import py_compile
import shutil
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

AI_FILE = ROOT / "core" / "ai.py"
MEMORY_FILE = ROOT / "memory" / "manager.py"

BACKUP_ROOT = ROOT / "repair_backups"


def stop(message: str) -> None:
    print(f"\n[HATA] {message}")
    sys.exit(1)


def replace_once(
    source: str,
    old: str,
    new: str,
    description: str,
) -> str:
    count = source.count(old)

    if count != 1:
        stop(
            f"{description}: Beklenen blok 1 kez bulunmalıydı, "
            f"bulunan: {count}. Dosyaya dokunulmadı."
        )

    return source.replace(old, new, 1)


def check_python(path: Path) -> None:
    py_compile.compile(
        str(path),
        doraise=True,
    )

    ast.parse(
        path.read_text(encoding="utf-8")
    )


def get_method_arguments(path: Path, class_name: str, method_name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return {
                        arg.arg
                        for arg in item.args.args
                    } | {
                        arg.arg
                        for arg in item.args.kwonlyargs
                    }

    raise RuntimeError(
        f"{class_name}.{method_name} bulunamadı."
    )


def main() -> None:
    print("=" * 60)
    print("             VEIL AI - SOURCE REPAIR")
    print("=" * 60)

    if not AI_FILE.is_file():
        stop(f"Dosya bulunamadı: {AI_FILE}")

    if not MEMORY_FILE.is_file():
        stop(f"Dosya bulunamadı: {MEMORY_FILE}")

    ai_source = AI_FILE.read_text(encoding="utf-8")
    memory_source = MEMORY_FILE.read_text(encoding="utf-8")

    # Ön kontrol: dosyalar şu an sözdizimsel olarak sağlam mı?
    try:
        ast.parse(ai_source)
        ast.parse(memory_source)
    except SyntaxError as exc:
        stop(f"Başlangıçta sözdizimi hatası var: {exc}")

    # --------------------------------------------------------
    # 1. AI ENGINE: PAYLOAD AYARLARI
    # --------------------------------------------------------

    ai_source = replace_once(
        ai_source,
        """    def _build_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
    ) -> dict[str, Any]:
""",
        """    def _build_payload(
        self,
        messages: list[dict[str, str]],
        stream: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
""",
        "Payload metot imzası",
    )

    ai_source = replace_once(
        ai_source,
        """        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": model_config.temperature,
            "top_p": model_config.top_p,
            "max_tokens": model_config.max_tokens,
            "stream": stream,
        }
""",
        """        effective_temperature = (
            model_config.temperature
            if temperature is None
            else temperature
        )

        effective_max_tokens = (
            model_config.max_tokens
            if max_tokens is None
            else max_tokens
        )

        if (
            isinstance(effective_temperature, bool)
            or not isinstance(effective_temperature, (int, float))
            or not 0.0 <= effective_temperature <= 2.0
        ):
            raise AIConfigurationError(
                "Temperature must be between 0.0 and 2.0."
            )

        if (
            isinstance(effective_max_tokens, bool)
            or not isinstance(effective_max_tokens, int)
            or effective_max_tokens < 1
        ):
            raise AIConfigurationError(
                "max_tokens must be a positive integer."
            )

        if effective_max_tokens > model_config.context_size:
            raise AIConfigurationError(
                "max_tokens cannot exceed the model context size."
            )

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": float(effective_temperature),
            "top_p": model_config.top_p,
            "max_tokens": effective_max_tokens,
            "stream": stream,
        }
""",
        "Payload üretim ayarları",
    )

    # --------------------------------------------------------
    # 2. AI ENGINE: NORMAL CHAT
    # --------------------------------------------------------

    ai_source = replace_once(
        ai_source,
        """    def chat(
        self,
        messages: list[dict[str, Any]],
    ) -> AIResponse:
""",
        """    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AIResponse:
""",
        "AIEngine.chat imzası",
    )

    ai_source = replace_once(
        ai_source,
        """        payload = self._build_payload(
            validated,
            stream=False,
        )
""",
        """        payload = self._build_payload(
            validated,
            stream=False,
            temperature=temperature,
            max_tokens=max_tokens,
        )
""",
        "AIEngine.chat payload çağrısı",
    )

    # --------------------------------------------------------
    # 3. AI ENGINE: STREAM
    # --------------------------------------------------------

    ai_source = replace_once(
        ai_source,
        """    def stream(
        self,
        messages: list[dict[str, Any]],
    ) -> Iterator[str]:
""",
        """    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
""",
        "AIEngine.stream imzası",
    )

    ai_source = replace_once(
        ai_source,
        """        payload = self._build_payload(
            validated,
            stream=True,
        )
""",
        """        payload = self._build_payload(
            validated,
            stream=True,
            temperature=temperature,
            max_tokens=max_tokens,
        )
""",
        "AIEngine.stream payload çağrısı",
    )

    # --------------------------------------------------------
    # 4. MEMORY MANAGER: CONTEXT BUDGET
    # --------------------------------------------------------

    memory_source = replace_once(
        memory_source,
        """    def _context_budget(self) -> int:
        \"\"\"Calculate the approximate available prompt budget.\"\"\"

        context_size = self.engine.config.model.context_size

        generation_limit = self.engine.config.model.max_tokens

        available = (
            context_size
            - generation_limit
            - self.context_reserve
        )
""",
        """    def _context_budget(
        self,
        max_tokens: int | None = None,
    ) -> int:
        \"\"\"Calculate the available prompt budget.\"\"\"

        context_size = self.engine.config.model.context_size

        generation_limit = (
            self.engine.config.model.max_tokens
            if max_tokens is None
            else max_tokens
        )

        if (
            isinstance(generation_limit, bool)
            or not isinstance(generation_limit, int)
            or generation_limit < 1
        ):
            raise ContextLimitError(
                "max_tokens must be a positive integer."
            )

        if generation_limit > context_size:
            raise ContextLimitError(
                "Generation limit exceeds model context size."
            )

        available = (
            context_size
            - generation_limit
            - self.context_reserve
        )
""",
        "Context budget",
    )

    # --------------------------------------------------------
    # 5. MEMORY MANAGER: BUILD CONTEXT
    # --------------------------------------------------------

    memory_source = replace_once(
        memory_source,
        """    def _build_context(
        self,
        session_id: str,
    ) -> list[dict[str, str]]:
""",
        """    def _build_context(
        self,
        session_id: str,
        *,
        max_tokens: int | None = None,
    ) -> list[dict[str, str]]:
""",
        "Build context imzası",
    )

    memory_source = replace_once(
        memory_source,
        """        budget = self._context_budget()
""",
        """        budget = self._context_budget(
            max_tokens=max_tokens
        )
""",
        "Build context bütçe çağrısı",
    )

    # --------------------------------------------------------
    # 6. MEMORY MANAGER: CHAT CONTEXT CALL
    # --------------------------------------------------------

    memory_source = replace_once(
        memory_source,
        """            messages = self._build_context(
                session.id
            )

            response = self.engine.chat(
""",
        """            messages = self._build_context(
                session.id,
                max_tokens=max_tokens,
            )

            response = self.engine.chat(
""",
        "Normal chat context çağrısı",
    )

    # --------------------------------------------------------
    # 7. MEMORY MANAGER: STREAM CONTEXT CALL
    # --------------------------------------------------------

    memory_source = replace_once(
        memory_source,
        """            messages = self._build_context(
                session.id
            )

            fragments: list[str] = []

            for fragment in self.engine.stream(
""",
        """            messages = self._build_context(
                session.id,
                max_tokens=max_tokens,
            )

            fragments: list[str] = []

            for fragment in self.engine.stream(
""",
        "Stream context çağrısı",
    )

    # --------------------------------------------------------
    # 8. BACKUP
    # --------------------------------------------------------

    timestamp = datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_dir = BACKUP_ROOT / f"full_repair_{timestamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    shutil.copy2(
        AI_FILE,
        backup_dir / "ai.py",
    )

    shutil.copy2(
        MEMORY_FILE,
        backup_dir / "manager.py",
    )

    print("\n[OK] Yedek oluşturuldu:")
    print(backup_dir)

    # --------------------------------------------------------
    # 9. ATOMIC WRITE
    # --------------------------------------------------------

    ai_temp = AI_FILE.with_suffix(".py.repair_tmp")
    memory_temp = MEMORY_FILE.with_suffix(".py.repair_tmp")

    changed_files = []

    try:
        ai_temp.write_text(
            ai_source,
            encoding="utf-8",
        )

        memory_temp.write_text(
            memory_source,
            encoding="utf-8",
        )

        os_replace = __import__("os").replace

        os_replace(ai_temp, AI_FILE)
        changed_files.append(AI_FILE)

        os_replace(memory_temp, MEMORY_FILE)
        changed_files.append(MEMORY_FILE)

        # ----------------------------------------------------
        # 10. SYNTAX CHECK
        # ----------------------------------------------------

        check_python(AI_FILE)
        check_python(MEMORY_FILE)

        # ----------------------------------------------------
        # 11. API SIGNATURE CHECK
        # ----------------------------------------------------

        chat_args = get_method_arguments(
            AI_FILE,
            "AIEngine",
            "chat",
        )

        stream_args = get_method_arguments(
            AI_FILE,
            "AIEngine",
            "stream",
        )

        required = {
            "self",
            "messages",
            "temperature",
            "max_tokens",
        }

        if not required.issubset(chat_args):
            raise RuntimeError(
                "AIEngine.chat parametre kontrolü başarısız."
            )

        if not required.issubset(stream_args):
            raise RuntimeError(
                "AIEngine.stream parametre kontrolü başarısız."
            )

        print("\n[OK] AIEngine.chat parametreleri")
        print("[OK] AIEngine.stream parametreleri")
        print("[OK] Python syntax kontrolü")
        print("[OK] Context budget güncellemesi")

    except Exception as exc:
        print("\n[HATA] Onarım doğrulanamadı:")
        print(exc)
        print("[INFO] Önceki dosyalar geri yükleniyor.")

        for path, backup_name in (
            (AI_FILE, "ai.py"),
            (MEMORY_FILE, "manager.py"),
        ):
            backup_file = backup_dir / backup_name

            if backup_file.exists():
                shutil.copy2(
                    backup_file,
                    path,
                )

        for temporary in (ai_temp, memory_temp):
            if temporary.exists():
                temporary.unlink()

        stop("Onarım geri alındı. Orijinal dosyalar korundu.")

    print("\n" + "=" * 60)
    print("             VEIL REPAIR COMPLETED")
    print("=" * 60)
    print("Değiştirilen dosyalar:")
    print("- core/ai.py")
    print("- memory/manager.py")
    print("\nYedek:")
    print(backup_dir)
    print("\nSonraki adım:")
    print('python3 -m veilai.cli')


if __name__ == "__main__":
    main()
