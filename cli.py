
from __future__ import annotations

import argparse
import logging
import sys

from typing import Optional

from .api import VEIL, VEILError


logger = logging.getLogger("veilai.cli")


class VEILCLI:
    """Interactive command-line interface for VEIL AI."""

    def __init__(self, ai: VEIL):
        self.ai = ai
        self.running = True

    def print_banner(self) -> None:
        print()
        print("=" * 55)
        print("              VEIL AI GENESIS")
        print("                 v0.1.0")
        print("=" * 55)
        print("Local AI | Offline-first | SQLite Memory")
        print("Type /help to see available commands.")
        print("=" * 55)
        print()

    def print_help(self) -> None:
        print("""
VEIL COMMANDS
-------------------------------------------------------
/help               Show commands
/exit               Exit VEIL
/quit               Exit VEIL
/new                Create a new conversation
/sessions           List conversations
/switch <id>        Switch conversation
/history            Show conversation history
/clear              Clear current conversation
/model              Show model information
/status             Show VEIL status
-------------------------------------------------------
Any other text will be sent to VEIL AI.
""")

    def print_status(self) -> None:
        print("\nVEIL STATUS")
        print("-" * 40)
        print("Version:", self.ai.config.version)
        print("Started:", self.ai.is_started)
        print("Model:", self.ai.model_path)
        print("Database:", self.ai.database_path)
        print("Server:", self.ai.server_url)
        print("-" * 40)

    def print_history(self) -> None:
        history = self.ai.get_history()

        if not history:
            print("No messages in this conversation.")
            return

        print("\nCONVERSATION HISTORY")
        print("-" * 40)

        for message in history:
            role = getattr(message, "role", "unknown")
            content = getattr(message, "content", "")

            print(f"\n[{role.upper()}]")
            print(content)

        print("-" * 40)

    def list_sessions(self) -> None:
        sessions = self.ai.list_sessions()

        if not sessions:
            print("No conversations found.")
            return

        print("\nCONVERSATIONS")
        print("-" * 40)

        for session in sessions:
            print(
                f"ID: {session.id}\n"
                f"Title: {session.title}\n"
                f"Updated: {session.updated_at}\n"
            )

        print("-" * 40)

    def handle_command(self, command: str) -> bool:
        parts = command.strip().split(maxsplit=1)
        action = parts[0].lower()
        argument = parts[1] if len(parts) > 1 else ""

        try:
            if action == "/help":
                self.print_help()

            elif action in ("/exit", "/quit"):
                self.running = False
                print("Closing VEIL...")

            elif action == "/new":
                title = argument.strip() or "New conversation"

                session = self.ai.create_session(title)

                print("\nNew conversation created.")
                print("ID:", session.id)
                print("Title:", session.title)

            elif action == "/sessions":
                self.list_sessions()

            elif action == "/switch":
                if not argument:
                    print("Usage: /switch <session_id>")
                else:
                    session = self.ai.switch_session(argument)
                    print("Switched to:", session.id)

            elif action == "/history":
                self.print_history()

            elif action == "/clear":
                count = self.ai.clear_history()
                print(f"Deleted {count} messages.")

            elif action == "/model":
                print("Model:", self.ai.model_path)

            elif action == "/status":
                self.print_status()

            else:
                print("Unknown command. Type /help.")

        except VEILError as error:
            print("VEIL error:", error)

        except Exception:
            logger.exception("Command execution failed.")
            print("Command failed. See the application log.")

        return True

    def send_message(self, prompt: str) -> None:
        print("\nVEIL: ", end="", flush=True)

        try:
            for chunk in self.ai.stream(prompt):
                print(chunk, end="", flush=True)

            print("\n")

        except VEILError as error:
            print("\nVEIL error:", error)

        except KeyboardInterrupt:
            print("\nGeneration interrupted.")

        except Exception:
            logger.exception("Message generation failed.")
            print("\nGeneration failed.")

    def run(self) -> None:
        self.print_banner()

        # Initialize or restore the active conversation.
        try:
            sessions = self.ai.list_sessions()

            if sessions:
                # ISO-8601 timestamps are sortable chronologically.
                session = max(
                    sessions,
                    key=lambda item: item.updated_at,
                )

                self.ai.switch_session(session.id)

                print(
                    "Resumed conversation:",
                    session.title,
                )

            else:
                session = self.ai.create_session(
                    "New conversation"
                )

                print(
                    "Created conversation:",
                    session.title,
                )

        except Exception:
            logger.exception(
                "Failed to initialize conversation session."
            )

            print(
                "Unable to initialize a conversation. "
                "VEIL will close."
            )

            self.running = False
            return

        while self.running:
            try:
                prompt = input("\nYou: ").strip()

                if not prompt:
                    continue

                if prompt.startswith("/"):
                    self.handle_command(prompt)
                else:
                    self.send_message(prompt)

            except EOFError:
                self.running = False

            except KeyboardInterrupt:
                print("\nUse /exit to close VEIL.")

        print("\nVEIL session ended.")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="veilai",
        description="VEIL AI Genesis CLI",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to a GGUF model.",
    )

    parser.add_argument(
        "--language",
        choices=["tr", "en"],
        default=None,
        help="Default interaction language.",
    )

    parser.add_argument(
        "--server-binary",
        type=str,
        default=None,
        help="Path to llama-server executable.",
    )

    parser.add_argument(
        "--no-start",
        action="store_true",
        help="Initialize SDK without starting the model server.",
    )

    args = parser.parse_args(argv)

    if args.no_start:
        print(
            "CLI requires a running model server. "
            "Use the Python SDK for manual startup."
        )
        return 1

    ai = None

    try:
        ai = VEIL(
            model_path=args.model,
            language=args.language,
            server_binary=args.server_binary,
            auto_start=True,
        )

        VEILCLI(ai).run()
        return 0

    except VEILError as error:
        print("VEIL startup error:", error)
        return 1

    except Exception:
        logger.exception("Unexpected CLI error.")
        print("Unexpected VEIL error.")
        return 1

    finally:
        if ai is not None:
            try:
                ai.close()
            except Exception:
                logger.exception("VEIL shutdown failed.")


if __name__ == "__main__":
    sys.exit(main())
