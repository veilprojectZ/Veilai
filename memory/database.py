from __future__ import annotations

import sqlite3
import threading

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal


MessageRole = Literal["system", "user", "assistant"]


# ============================================================
# Exceptions
# ============================================================

class DatabaseError(RuntimeError):
    """Base exception for VEIL database errors."""


class DatabaseConnectionError(DatabaseError):
    """Raised when the database cannot be opened."""


class DatabaseOperationError(DatabaseError):
    """Raised when a database operation fails."""


class RecordNotFoundError(DatabaseError):
    """Raised when a requested record does not exist."""


# ============================================================
# Data models
# ============================================================

@dataclass(frozen=True, slots=True)
class Session:
    """Represents a VEIL conversation session."""

    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class Message:
    """Represents a stored conversation message."""

    id: int
    session_id: str
    role: MessageRole
    content: str
    created_at: str


# ============================================================
# Database
# ============================================================

class Database:
    """
    SQLite database manager for VEIL AI.

    Responsibilities:
        - Initialize database schema.
        - Create and manage sessions.
        - Store conversation messages.
        - Retrieve conversation history.
        - Delete sessions and their messages.
        - Provide thread-safe database access.

    SQLite is used as the single persistent storage engine.
    """

    SCHEMA_VERSION = 1

    VALID_ROLES = {
        "system",
        "user",
        "assistant",
    }

    def __init__(
        self,
        database_path: str | Path,
        *,
        timeout: float = 10.0,
    ) -> None:

        if timeout <= 0:
            raise ValueError("Database timeout must be positive.")

        self.database_path = Path(
            database_path
        ).expanduser().resolve()

        self.timeout = timeout

        self._connection: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._closed = False

        self.initialize()

    # ========================================================
    # Connection management
    # ========================================================

    def initialize(self) -> None:
        """Create the database and initialize its schema."""

        with self._lock:
            if self._closed:
                raise DatabaseConnectionError(
                    "Database has already been closed."
                )

            if self._connection is not None:
                return

            try:
                self.database_path.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                connection = sqlite3.connect(
                    str(self.database_path),
                    timeout=self.timeout,
                    isolation_level=None,
                    check_same_thread=False,
                )

                connection.row_factory = sqlite3.Row

                connection.execute(
                    "PRAGMA foreign_keys = ON"
                )

                connection.execute(
                    "PRAGMA journal_mode = WAL"
                )

                connection.execute(
                    f"PRAGMA busy_timeout = "
                    f"{int(self.timeout * 1000)}"
                )

                self._connection = connection

                self._create_schema()

            except (OSError, sqlite3.Error) as exc:
                if self._connection is not None:
                    self._connection.close()
                    self._connection = None

                raise DatabaseConnectionError(
                    f"Could not initialize database: {exc}"
                ) from exc

    def _get_connection(self) -> sqlite3.Connection:
        """Return the active SQLite connection."""

        if self._closed or self._connection is None:
            raise DatabaseConnectionError(
                "Database connection is not available."
            )

        return self._connection

    # ========================================================
    # Schema
    # ========================================================

    def _create_schema(self) -> None:
        """Create all required database tables and indexes."""

        connection = self._get_connection()

        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL
                        CHECK (
                            role IN (
                                'system',
                                'user',
                                'assistant'
                            )
                        ),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,

                    FOREIGN KEY (session_id)
                        REFERENCES sessions(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS
                    idx_messages_session_id
                ON messages(session_id, id);

                CREATE INDEX IF NOT EXISTS
                    idx_sessions_updated_at
                ON sessions(updated_at DESC);
                """
            )

            connection.execute(
                """
                PRAGMA user_version =
                """
                + str(self.SCHEMA_VERSION)
            )

        except sqlite3.Error as exc:
            raise DatabaseOperationError(
                f"Could not create database schema: {exc}"
            ) from exc

    # ========================================================
    # Transaction management
    # ========================================================

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """
        Execute database operations inside a transaction.

        All operations are serialized through the shared lock.
        Failed operations are rolled back.
        """

        with self._lock:
            connection = self._get_connection()

            try:
                connection.execute("BEGIN IMMEDIATE")

                yield connection

                connection.execute("COMMIT")

            except sqlite3.Error as exc:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")

                raise DatabaseOperationError(
                    f"Database transaction failed: {exc}"
                ) from exc

            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")

                raise

    # ========================================================
    # Utility
    # ========================================================

    @staticmethod
    def _timestamp() -> str:
        """Return the current UTC timestamp."""

        return datetime.now(
            timezone.utc
        ).isoformat(timespec="milliseconds")

    @staticmethod
    def _validate_text(
        value: str,
        field_name: str,
    ) -> str:

        if not isinstance(value, str):
            raise ValueError(
                f"{field_name} must be a string."
            )

        if not value.strip():
            raise ValueError(
                f"{field_name} cannot be empty."
            )

        return value

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> Session:
        return Session(
            id=row["id"],
            title=row["title"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> Message:
        return Message(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
        )

    # ========================================================
    # Session operations
    # ========================================================

    def create_session(
        self,
        title: str = "New conversation",
        *,
        session_id: str | None = None,
    ) -> Session:
        """Create a new conversation session."""

        import uuid

        title = self._validate_text(
            title,
            "Session title",
        )

        identifier = session_id or str(uuid.uuid4())
        timestamp = self._timestamp()

        with self._transaction() as connection:
            connection.execute(
                """
                INSERT INTO sessions (
                    id,
                    title,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    identifier,
                    title.strip(),
                    timestamp,
                    timestamp,
                ),
            )

            row = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE id = ?
                """,
                (identifier,),
            ).fetchone()

            if row is None:
                raise DatabaseOperationError(
                    "Created session could not be retrieved."
                )

            return self._row_to_session(row)

    def get_session(self, session_id: str) -> Session:
        """Retrieve a session by its ID."""

        with self._lock:
            connection = self._get_connection()

            try:
                row = connection.execute(
                    """
                    SELECT *
                    FROM sessions
                    WHERE id = ?
                    """,
                    (session_id,),
                ).fetchone()

            except sqlite3.Error as exc:
                raise DatabaseOperationError(
                    f"Could not retrieve session: {exc}"
                ) from exc

        if row is None:
            raise RecordNotFoundError(
                f"Session not found: {session_id}"
            )

        return self._row_to_session(row)

    def list_sessions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Session]:
        """List sessions, newest activity first."""

        if limit < 1 or limit > 1000:
            raise ValueError(
                "Limit must be between 1 and 1000."
            )

        if offset < 0:
            raise ValueError(
                "Offset cannot be negative."
            )

        with self._lock:
            connection = self._get_connection()

            try:
                rows = connection.execute(
                    """
                    SELECT *
                    FROM sessions
                    ORDER BY updated_at DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()

            except sqlite3.Error as exc:
                raise DatabaseOperationError(
                    f"Could not list sessions: {exc}"
                ) from exc

        return [
            self._row_to_session(row)
            for row in rows
        ]

    def update_session_title(
        self,
        session_id: str,
        title: str,
    ) -> Session:
        """Update the title of an existing session."""

        title = self._validate_text(
            title,
            "Session title",
        )

        with self._transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE sessions
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title.strip(),
                    self._timestamp(),
                    session_id,
                ),
            )

            if cursor.rowcount == 0:
                raise RecordNotFoundError(
                    f"Session not found: {session_id}"
                )

            row = connection.execute(
                """
                SELECT *
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()

            return self._row_to_session(row)

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session and all associated messages.

        Foreign key cascading handles message deletion.
        """

        with self._transaction() as connection:
            cursor = connection.execute(
                """
                DELETE FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            )

            return cursor.rowcount > 0

    # ========================================================
    # Message operations
    # ========================================================

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
    ) -> Message:
        """Store a new message in an existing session."""

        content = self._validate_text(
            content,
            "Message content",
        )

        if role not in self.VALID_ROLES:
            raise ValueError(
                f"Unsupported message role: {role}"
            )

        timestamp = self._timestamp()

        with self._transaction() as connection:

            session = connection.execute(
                """
                SELECT id
                FROM sessions
                WHERE id = ?
                """,
                (session_id,),
            ).fetchone()

            if session is None:
                raise RecordNotFoundError(
                    f"Session not found: {session_id}"
                )

            cursor = connection.execute(
                """
                INSERT INTO messages (
                    session_id,
                    role,
                    content,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    timestamp,
                ),
            )

            message_id = cursor.lastrowid

            connection.execute(
                """
                UPDATE sessions
                SET updated_at = ?
                WHERE id = ?
                """,
                (
                    timestamp,
                    session_id,
                ),
            )

            row = connection.execute(
                """
                SELECT *
                FROM messages
                WHERE id = ?
                """,
                (message_id,),
            ).fetchone()

            return self._row_to_message(row)

    def get_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
        before_id: int | None = None,
    ) -> list[Message]:
        """
        Retrieve conversation messages in chronological order.

        Optional parameters:
            limit:
                Maximum number of messages to retrieve.

            before_id:
                Retrieve messages preceding a message ID.
        """

        if limit is not None and limit < 1:
            raise ValueError(
                "Message limit must be positive."
            )

        if before_id is not None and before_id < 1:
            raise ValueError(
                "before_id must be positive."
            )

        with self._lock:
            connection = self._get_connection()

            try:
                session = connection.execute(
                    """
                    SELECT id
                    FROM sessions
                    WHERE id = ?
                    """,
                    (session_id,),
                ).fetchone()

                if session is None:
                    raise RecordNotFoundError(
                        f"Session not found: {session_id}"
                    )

                query = """
                    SELECT *
                    FROM messages
                    WHERE session_id = ?
                """

                parameters: list[object] = [session_id]

                if before_id is not None:
                    query += " AND id < ?"
                    parameters.append(before_id)

                query += " ORDER BY id DESC"

                if limit is not None:
                    query += " LIMIT ?"
                    parameters.append(limit)

                rows = connection.execute(
                    query,
                    parameters,
                ).fetchall()

            except sqlite3.Error as exc:
                raise DatabaseOperationError(
                    f"Could not retrieve messages: {exc}"
                ) from exc

        return [
            self._row_to_message(row)
            for row in reversed(rows)
        ]

    def count_messages(self, session_id: str) -> int:
        """Return the number of messages in a session."""

        with self._lock:
            connection = self._get_connection()

            try:
                row = connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM messages
                    WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()

                return int(row[0])

            except sqlite3.Error as exc:
                raise DatabaseOperationError(
                    f"Could not count messages: {exc}"
                ) from exc

    # ========================================================
    # Lifecycle
    # ========================================================

    def close(self) -> None:
        """Close the database connection safely."""

        with self._lock:
            if self._closed:
                return

            if self._connection is not None:
                try:
                    self._connection.execute(
                        "PRAGMA optimize"
                    )
                    self._connection.close()

                except sqlite3.Error as exc:
                    raise DatabaseOperationError(
                        f"Could not close database: {exc}"
                    ) from exc

                finally:
                    self._connection = None
                    self._closed = True

            else:
                self._closed = True

    def __enter__(self) -> Database:
        if self._closed:
            raise DatabaseConnectionError(
                "Cannot reopen a closed database."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "closed" if self._closed else "connected"

        return (
            f"Database("
            f"path={str(self.database_path)!r}, "
            f"status={status!r})"
        )