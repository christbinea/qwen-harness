"""SQLite persistence for chat sessions, messages, and FTS5 long-term Memory Vault."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import DATA_DIR

DEFAULT_DB_PATH = DATA_DIR / "harness.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _build_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe SQLite FTS5 query string."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    seen: list[str] = []
    for tok in tokens:
        lower = tok.lower()
        if lower not in seen:
            seen.append(lower)
    return " OR ".join(f'"{tok}"*' for tok in seen[:16])


class MemoryStore:
    """Thread-safe SQLite store for sessions, chat history, and FTS5 long-term memory."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    workspace_path TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    thinking TEXT NOT NULL DEFAULT '',
                    tool_calls TEXT NOT NULL DEFAULT '[]',
                    tool_results TEXT NOT NULL DEFAULT '[]',
                    tool_call_id TEXT,
                    tool_name TEXT,
                    attachments TEXT NOT NULL DEFAULT '[]',
                    images TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_created
                    ON messages(session_id, created_at);

                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    tags TEXT NOT NULL DEFAULT '[]',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_pinned_updated
                    ON memories(pinned DESC, updated_at DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    content,
                    category,
                    tags,
                    tokenize='porter unicode61'
                );

                CREATE TABLE IF NOT EXISTS session_plans (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    goal TEXT NOT NULL DEFAULT '',
                    steps TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    message_id TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    files TEXT NOT NULL DEFAULT '[]'
                );

                CREATE INDEX IF NOT EXISTS idx_checkpoints_session_created
                    ON checkpoints(session_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS automations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    interval_minutes INTEGER NOT NULL DEFAULT 60,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    harness_mode TEXT NOT NULL DEFAULT 'agent',
                    last_run_at TEXT,
                    next_run_at TEXT,
                    last_status TEXT NOT NULL DEFAULT '',
                    last_session_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS automation_runs (
                    id TEXT PRIMARY KEY,
                    automation_id TEXT NOT NULL REFERENCES automations(id) ON DELETE CASCADE,
                    session_id TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'done',
                    summary TEXT NOT NULL DEFAULT '',
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_automation_runs_auto_started
                    ON automation_runs(automation_id, started_at DESC);
                """
            )
            sess_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "pinned" not in sess_cols:
                cur.execute("ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "checkpoint_id" not in cols:
                cur.execute("ALTER TABLE messages ADD COLUMN checkpoint_id TEXT NOT NULL DEFAULT ''")
            if "meta" not in cols:
                cur.execute("ALTER TABLE messages ADD COLUMN meta TEXT NOT NULL DEFAULT '{}'")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(self, title: str = "New Session", workspace_path: str = "") -> dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        clean_title = (title or "New Session").strip() or "New Session"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (id, title, workspace_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, clean_title, workspace_path, now, now),
            )
            self._conn.commit()
        return {
            "id": session_id,
            "title": clean_title,
            "workspace_path": workspace_path,
            "pinned": False,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "messages": [],
        }

    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    s.id,
                    s.title,
                    s.workspace_path,
                    s.pinned,
                    s.created_at,
                    s.updated_at,
                    COUNT(m.id) AS message_count
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.pinned DESC, s.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["pinned"] = bool(d.get("pinned", 0))
                out.append(d)
            return out

    def get_session(self, session_id: str, *, include_messages: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, workspace_path, pinned, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            session = dict(row)
            session["pinned"] = bool(session.get("pinned", 0))
            if include_messages:
                msgs = self.get_messages(session_id)
                session["messages"] = msgs
                session["message_count"] = len(msgs)
            else:
                cnt = self._conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
                session["message_count"] = int(cnt)
            return session

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        workspace_path: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_session(session_id, include_messages=False)
            if existing is None:
                return None
            new_title = title.strip() if isinstance(title, str) and title.strip() else existing["title"]
            new_ws = workspace_path if workspace_path is not None else existing["workspace_path"]
            new_pinned = int(bool(pinned)) if pinned is not None else int(bool(existing.get("pinned", False)))
            now = _utc_now()
            self._conn.execute(
                "UPDATE sessions SET title = ?, workspace_path = ?, pinned = ?, updated_at = ? WHERE id = ?",
                (new_title, new_ws, new_pinned, now, session_id),
            )
            self._conn.commit()
            return self.get_session(session_id, include_messages=False)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str = "",
        *,
        thinking: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        tool_results: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        images: list[dict[str, Any]] | None = None,
        checkpoint_id: str = "",
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = uuid.uuid4().hex[:14]
        now = _utc_now()
        tc = tool_calls or []
        tr = tool_results or []
        att = attachments or []
        imgs = images or []
        meta_obj = meta or {}
        cp_id = str(checkpoint_id or "")
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO messages (
                    id, session_id, role, content, thinking,
                    tool_calls, tool_results, tool_call_id, tool_name,
                    attachments, images, checkpoint_id, meta, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    session_id,
                    role,
                    content or "",
                    thinking or "",
                    _json_dumps(tc),
                    _json_dumps(tr),
                    tool_call_id,
                    tool_name,
                    _json_dumps(att),
                    _json_dumps(imgs),
                    cp_id,
                    _json_dumps(meta_obj),
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            self._conn.commit()
        return {
            "id": msg_id,
            "session_id": session_id,
            "role": role,
            "content": content or "",
            "thinking": thinking or "",
            "tool_calls": tc,
            "tool_results": tr,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "attachments": att,
            "images": imgs,
            "checkpoint_id": cp_id,
            "meta": meta_obj,
            "created_at": now,
        }

    def get_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if limit is not None:
                rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT rowid AS _rowid, * FROM messages
                        WHERE session_id = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT ?
                    ) sub
                    ORDER BY created_at ASC, _rowid ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM messages
                    WHERE session_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (session_id,),
                ).fetchall()
            return [self._row_to_message(row) for row in rows]

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "role": row["role"],
            "content": row["content"],
            "thinking": row["thinking"],
            "tool_calls": _json_loads(row["tool_calls"], []),
            "tool_results": _json_loads(row["tool_results"], []),
            "tool_call_id": row["tool_call_id"],
            "tool_name": row["tool_name"],
            "attachments": _json_loads(row["attachments"], []),
            "images": _json_loads(row["images"], []),
            "checkpoint_id": row["checkpoint_id"] if "checkpoint_id" in keys else "",
            "meta": _json_loads(row["meta"], {}) if "meta" in keys else {},
            "created_at": row["created_at"],
        }

    def truncate_messages_from(
        self,
        session_id: str,
        message_id: str,
        *,
        inclusive: bool = True,
    ) -> int:
        """Delete `message_id` (optionally) and all subsequent messages in `session_id`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT rowid FROM messages WHERE id = ? AND session_id = ?",
                (message_id, session_id),
            ).fetchone()
            if row is None:
                return 0
            target_rowid = int(row["rowid"])
            op = ">=" if inclusive else ">"
            cur = self._conn.execute(
                f"DELETE FROM messages WHERE session_id = ? AND rowid {op} ?",
                (session_id, target_rowid),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (_utc_now(), session_id),
            )
            self._conn.commit()
            return int(cur.rowcount)

    def fork_session(
        self,
        session_id: str,
        *,
        up_to_message_id: str | None = None,
        new_title: str | None = None,
    ) -> dict[str, Any] | None:
        """Clone `session_id` (optionally up to `up_to_message_id`) into a new session."""
        with self._lock:
            orig = self.get_session(session_id, include_messages=True)
            if orig is None:
                return None

            title = (new_title or "").strip() or f"{orig['title']} (fork)"
            forked = self.create_session(title=title, workspace_path=orig.get("workspace_path", ""))
            fork_id = forked["id"]

            msgs = orig.get("messages", [])
            if up_to_message_id:
                cutoff: list[dict[str, Any]] = []
                found = False
                for m in msgs:
                    cutoff.append(m)
                    if m["id"] == up_to_message_id:
                        found = True
                        break
                if found:
                    msgs = cutoff

            for m in msgs:
                self.add_message(
                    fork_id,
                    m["role"],
                    m.get("content", ""),
                    thinking=m.get("thinking", ""),
                    tool_calls=m.get("tool_calls", []),
                    tool_results=m.get("tool_results", []),
                    tool_call_id=m.get("tool_call_id"),
                    tool_name=m.get("tool_name"),
                    attachments=m.get("attachments", []),
                    images=m.get("images", []),
                    checkpoint_id=m.get("checkpoint_id", ""),
                    meta=m.get("meta", {}),
                )

            plan = self.get_plan(session_id)
            if plan.get("steps") or plan.get("goal"):
                self.set_plan(fork_id, plan.get("steps", []), goal=plan.get("goal", ""))

            return self.get_session(fork_id, include_messages=True)

    # ------------------------------------------------------------------
    # Session Plans
    # ------------------------------------------------------------------

    def get_plan(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id, goal, steps, updated_at FROM session_plans WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return {"session_id": session_id, "goal": "", "steps": [], "updated_at": ""}
            return {
                "session_id": row["session_id"],
                "goal": row["goal"],
                "steps": _json_loads(row["steps"], []),
                "updated_at": row["updated_at"],
            }

    def set_plan(
        self,
        session_id: str,
        steps: list[dict[str, Any]],
        goal: str = "",
    ) -> dict[str, Any]:
        now = _utc_now()
        clean_steps: list[dict[str, Any]] = []
        valid_statuses = {"pending", "in_progress", "done", "skipped", "failed"}
        for idx, item in enumerate(steps or []):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title", "") or "").strip()
            if not title:
                continue
            status = str(item.get("status", "pending") or "pending").strip().lower()
            if status not in valid_statuses:
                status = "pending"
            clean_steps.append(
                {
                    "id": str(item.get("id") or f"step-{idx + 1}"),
                    "title": title,
                    "status": status,
                }
            )
        clean_goal = str(goal or "").strip()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO session_plans (session_id, goal, steps, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    goal = excluded.goal,
                    steps = excluded.steps,
                    updated_at = excluded.updated_at
                """,
                (session_id, clean_goal, _json_dumps(clean_steps), now),
            )
            self._conn.commit()
        return {
            "session_id": session_id,
            "goal": clean_goal,
            "steps": clean_steps,
            "updated_at": now,
        }

    # ------------------------------------------------------------------
    # Workspace File Checkpoints
    # ------------------------------------------------------------------

    def create_checkpoint(
        self,
        session_id: str,
        message_id: str,
        label: str,
        files: list[dict[str, Any]],
    ) -> dict[str, Any]:
        cp_id = f"cp_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO checkpoints (id, session_id, message_id, label, created_at, files)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cp_id, session_id, message_id, label, now, _json_dumps(files)),
            )
            self._conn.commit()
        return {
            "id": cp_id,
            "session_id": session_id,
            "message_id": message_id,
            "label": label,
            "created_at": now,
            "files": files,
        }

    def get_checkpoint(self, checkpoint_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE id = ?",
                (checkpoint_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "id": row["id"],
                "session_id": row["session_id"],
                "message_id": row["message_id"],
                "label": row["label"],
                "created_at": row["created_at"],
                "files": _json_loads(row["files"], []),
            }

    def list_checkpoints(
        self,
        session_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE session_id = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM checkpoints
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                files = _json_loads(row["files"], [])
                out.append(
                    {
                        "id": row["id"],
                        "session_id": row["session_id"],
                        "message_id": row["message_id"],
                        "label": row["label"],
                        "created_at": row["created_at"],
                        "file_count": len(files),
                        "files": [
                            {
                                "path": f.get("path", ""),
                                "action": f.get("action", "modified"),
                                "diff": f.get("diff", ""),
                            }
                            for f in files
                        ],
                    }
                )
            return out

    # ------------------------------------------------------------------
    # Long-Term Memory Vault (SQLite + FTS5)
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "content": row["content"],
            "category": row["category"],
            "tags": _json_loads(row["tags"], []),
            "pinned": bool(row["pinned"]),
            "source": row["source"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def _sync_fts_locked(self, memory_id: str, content: str, category: str, tags: list[str]) -> None:
        self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
        self._conn.execute(
            "INSERT INTO memories_fts (memory_id, content, category, tags) VALUES (?, ?, ?, ?)",
            (memory_id, content, category, " ".join(tags)),
        )

    def add_memory(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | None = None,
        pinned: bool = False,
        source: str = "user",
    ) -> dict[str, Any]:
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Memory content cannot be empty")
        clean_category = (category or "general").strip() or "general"
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        clean_source = (source or "user").strip() or "user"
        mem_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (id, content, category, tags, pinned, source, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem_id,
                    clean_content,
                    clean_category,
                    _json_dumps(clean_tags),
                    1 if pinned else 0,
                    clean_source,
                    now,
                    now,
                ),
            )
            self._sync_fts_locked(mem_id, clean_content, clean_category, clean_tags)
            self._conn.commit()
        return {
            "id": mem_id,
            "content": clean_content,
            "category": clean_category,
            "tags": clean_tags,
            "pinned": bool(pinned),
            "source": clean_source,
            "created_at": now,
            "updated_at": now,
        }

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        category: str | None = None,
        pinned_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category.strip())
        if pinned_only:
            clauses.append("pinned = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM memories
                {where}
                ORDER BY pinned DESC, updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def search_memory(
        self,
        query: str,
        category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        clean_query = (query or "").strip()
        if not clean_query:
            return self.list_memories(category=category, limit=limit)

        fts_query = _build_fts_query(clean_query)
        with self._lock:
            rows: list[sqlite3.Row] = []
            if fts_query:
                try:
                    if category:
                        rows = self._conn.execute(
                            """
                            SELECT m.*
                            FROM memories_fts f
                            JOIN memories m ON m.id = f.memory_id
                            WHERE memories_fts MATCH ? AND m.category = ?
                            ORDER BY bm25(memories_fts), m.pinned DESC, m.updated_at DESC
                            LIMIT ?
                            """,
                            (fts_query, category.strip(), limit),
                        ).fetchall()
                    else:
                        rows = self._conn.execute(
                            """
                            SELECT m.*
                            FROM memories_fts f
                            JOIN memories m ON m.id = f.memory_id
                            WHERE memories_fts MATCH ?
                            ORDER BY bm25(memories_fts), m.pinned DESC, m.updated_at DESC
                            LIMIT ?
                            """,
                            (fts_query, limit),
                        ).fetchall()
                except sqlite3.OperationalError:
                    rows = []

            if not rows:
                like_pat = f"%{clean_query}%"
                if category:
                    rows = self._conn.execute(
                        """
                        SELECT * FROM memories
                        WHERE category = ? AND (content LIKE ? OR tags LIKE ?)
                        ORDER BY pinned DESC, updated_at DESC
                        LIMIT ?
                        """,
                        (category.strip(), like_pat, like_pat, limit),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        """
                        SELECT * FROM memories
                        WHERE content LIKE ? OR tags LIKE ? OR category LIKE ?
                        ORDER BY pinned DESC, updated_at DESC
                        LIMIT ?
                        """,
                        (like_pat, like_pat, like_pat, limit),
                    ).fetchall()

            return [self._row_to_memory(r) for r in rows]

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        category: str | None = None,
        tags: list[str] | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_memory(memory_id)
            if existing is None:
                return None

            new_content = content.strip() if isinstance(content, str) and content.strip() else existing["content"]
            new_category = category.strip() if isinstance(category, str) and category.strip() else existing["category"]
            new_tags = (
                [str(t).strip() for t in tags if str(t).strip()]
                if tags is not None
                else existing["tags"]
            )
            new_pinned = bool(pinned) if pinned is not None else existing["pinned"]
            now = _utc_now()

            self._conn.execute(
                """
                UPDATE memories
                SET content = ?, category = ?, tags = ?, pinned = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_content,
                    new_category,
                    _json_dumps(new_tags),
                    1 if new_pinned else 0,
                    now,
                    memory_id,
                ),
            )
            self._sync_fts_locked(memory_id, new_content, new_category, new_tags)
            self._conn.commit()
            return self.get_memory(memory_id)

    def delete_memory(self, memory_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def get_pinned_and_relevant(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        """Return pinned memories first, then FTS5-relevant memories up to limit."""
        if limit <= 0:
            return []
        pinned = self.list_memories(pinned_only=True, limit=limit)
        results: list[dict[str, Any]] = list(pinned)
        seen_ids = {m["id"] for m in results}

        remaining = limit - len(results)
        if remaining > 0 and (query or "").strip():
            relevant = self.search_memory(query, limit=limit)
            for item in relevant:
                if item["id"] not in seen_ids:
                    results.append(item)
                    seen_ids.add(item["id"])
                    if len(results) >= limit:
                        break
        return results

    def export_memories(self) -> list[dict[str, Any]]:
        """Export all memories ordered by pinned status and recency."""
        return self.list_memories(limit=5000)

    def import_memories(self, items: list[dict[str, Any]]) -> int:
        """Import memories, skipping empty entries and exact content duplicates."""
        existing_contents = {
            m["content"].strip() for m in self.list_memories(limit=5000)
        }
        added = 0
        for item in items or []:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "") or "").strip()
            if not content or content in existing_contents:
                continue
            self.add_memory(
                content=content,
                category=str(item.get("category", "general") or "general"),
                tags=item.get("tags") if isinstance(item.get("tags"), list) else [],
                pinned=bool(item.get("pinned", False)),
                source=str(item.get("source", "import") or "import"),
            )
            existing_contents.add(content)
            added += 1
        return added

    # ------------------------------------------------------------------
    # Scheduled Automations
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_automation(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["enabled"] = bool(d.get("enabled", 1))
        return d

    def list_automations(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM automations ORDER BY created_at DESC"
            ).fetchall()
            return [self._row_to_automation(r) for r in rows]

    def get_automation(self, automation_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM automations WHERE id = ?", (automation_id,)
            ).fetchone()
            return self._row_to_automation(row) if row is not None else None

    def create_automation(
        self,
        name: str,
        prompt: str,
        interval_minutes: int = 60,
        harness_mode: str = "agent",
        enabled: bool = True,
    ) -> dict[str, Any]:
        from datetime import timedelta

        aid = uuid.uuid4().hex[:12]
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat()
        interval = max(1, min(10080, int(interval_minutes or 60)))
        next_run = (now_dt + timedelta(minutes=interval)).isoformat()
        mode = harness_mode if harness_mode in ("agent", "plan", "ask") else "agent"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO automations (
                    id, name, prompt, interval_minutes, enabled, harness_mode,
                    last_run_at, next_run_at, last_status, last_session_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, '', '', ?)
                """,
                (aid, name.strip(), prompt.strip(), interval, int(bool(enabled)), mode, next_run, now),
            )
            self._conn.commit()
        return self.get_automation(aid)  # type: ignore[return-value]

    def update_automation(
        self,
        automation_id: str,
        **fields: Any,
    ) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_automation(automation_id)
            if existing is None:
                return None
            allowed = {
                "name",
                "prompt",
                "interval_minutes",
                "enabled",
                "harness_mode",
                "last_run_at",
                "next_run_at",
                "last_status",
                "last_session_id",
            }
            updates: list[str] = []
            params: list[Any] = []
            for k, v in fields.items():
                if k not in allowed or v is None:
                    continue
                if k == "enabled":
                    v = int(bool(v))
                elif k == "interval_minutes":
                    v = max(1, min(10080, int(v)))
                updates.append(f"{k} = ?")
                params.append(v)
            if updates:
                params.append(automation_id)
                self._conn.execute(
                    f"UPDATE automations SET {', '.join(updates)} WHERE id = ?",
                    params,
                )
                self._conn.commit()
            return self.get_automation(automation_id)

    def delete_automation(self, automation_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM automations WHERE id = ?", (automation_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def record_automation_run(
        self,
        automation_id: str,
        session_id: str,
        status: str,
        summary: str,
        started_at: str,
        finished_at: str,
    ) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:12]
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO automation_runs (
                    id, automation_id, session_id, status, summary, started_at, finished_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (rid, automation_id, session_id, status, summary, started_at, finished_at),
            )
            self._conn.commit()
        return {
            "id": rid,
            "automation_id": automation_id,
            "session_id": session_id,
            "status": status,
            "summary": summary,
            "started_at": started_at,
            "finished_at": finished_at,
        }

    def list_automation_runs(self, automation_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM automation_runs
                WHERE automation_id = ?
                ORDER BY started_at DESC
                LIMIT ?
                """,
                (automation_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]
