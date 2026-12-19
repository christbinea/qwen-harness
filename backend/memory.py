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

                CREATE TABLE IF NOT EXISTS rpg_codex (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    category TEXT NOT NULL DEFAULT 'character',
                    name TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    appearance TEXT NOT NULL DEFAULT '',
                    attributes TEXT NOT NULL DEFAULT '{}',
                    reference_image_path TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rpg_codex_session_cat
                    ON rpg_codex(session_id, category, pinned DESC, updated_at DESC);

                CREATE TABLE IF NOT EXISTS rpg_session_settings (
                    session_id TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
                    premise TEXT NOT NULL DEFAULT '',
                    art_style TEXT NOT NULL DEFAULT 'cinematic dark fantasy illustration, dramatic chiaroscuro lighting, detailed brushwork, crisp facial fidelity, subtle film grain',
                    negative_prompt TEXT NOT NULL DEFAULT 'blurry, deformed hands, extra limbs, inconsistent face, watermark, text overlay, lowres',
                    aspect_ratio TEXT NOT NULL DEFAULT '1:1',
                    auto_track_memory INTEGER NOT NULL DEFAULT 1,
                    image_consistency_mode TEXT NOT NULL DEFAULT 'omni',
                    seed_base INTEGER,
                    updated_at TEXT NOT NULL
                );
                """
            )
            sess_cols = {
                row["name"]
                for row in cur.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "pinned" not in sess_cols:
                cur.execute("ALTER TABLE sessions ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            if "kind" not in sess_cols:
                cur.execute("ALTER TABLE sessions ADD COLUMN kind TEXT NOT NULL DEFAULT 'harness'")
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

    def create_session(
        self,
        title: str = "New Session",
        workspace_path: str = "",
        kind: str = "harness",
    ) -> dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        clean_title = (title or "New Session").strip() or "New Session"
        clean_kind = "rpg" if kind == "rpg" else "harness"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (id, title, workspace_path, kind, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, clean_title, workspace_path, clean_kind, now, now),
            )
            self._conn.commit()
        return {
            "id": session_id,
            "title": clean_title,
            "workspace_path": workspace_path,
            "kind": clean_kind,
            "pinned": False,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
            "messages": [],
        }

    def list_sessions(self, limit: int = 100, kind: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if kind in ("harness", "rpg"):
                rows = self._conn.execute(
                    """
                    SELECT
                        s.id,
                        s.title,
                        s.workspace_path,
                        s.kind,
                        s.pinned,
                        s.created_at,
                        s.updated_at,
                        COUNT(m.id) AS message_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE s.kind = ?
                    GROUP BY s.id
                    ORDER BY s.pinned DESC, s.updated_at DESC
                    LIMIT ?
                    """,
                    (kind, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT
                        s.id,
                        s.title,
                        s.workspace_path,
                        s.kind,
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
                d["kind"] = d.get("kind") or "harness"
                out.append(d)
            return out

    def get_session(self, session_id: str, *, include_messages: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, workspace_path, kind, pinned, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            session = dict(row)
            session["pinned"] = bool(session.get("pinned", 0))
            session["kind"] = session.get("kind") or "harness"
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
            self._conn.execute("DELETE FROM rpg_codex WHERE session_id = ?", (session_id,))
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

    def get_message(self, session_id: str, message_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND session_id = ?",
                (message_id, session_id),
            ).fetchone()
            return self._row_to_message(row) if row is not None else None

    def append_message_image(
        self,
        session_id: str,
        message_id: str,
        image_record: dict[str, Any],
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND session_id = ?",
                (message_id, session_id),
            ).fetchone()
            if row is None:
                return None
            images = _json_loads(row["images"], [])
            if not isinstance(images, list):
                images = []
            record = dict(image_record)
            if not record.get("id"):
                record["id"] = uuid.uuid4().hex[:12]
            images.append(record)
            now = _utc_now()
            self._conn.execute(
                "UPDATE messages SET images = ? WHERE id = ? AND session_id = ?",
                (_json_dumps(images), message_id, session_id),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            self._conn.commit()
            return self.get_message(session_id, message_id)

    def remove_message_image(
        self,
        session_id: str,
        message_id: str,
        image_id: str,
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM messages WHERE id = ? AND session_id = ?",
                (message_id, session_id),
            ).fetchone()
            if row is None:
                return None
            images = _json_loads(row["images"], [])
            if not isinstance(images, list):
                images = []
            filtered = [
                img for img in images
                if isinstance(img, dict)
                and str(img.get("id") or "") != image_id
                and str(img.get("path") or "") != image_id
            ]
            if len(filtered) == len(images):
                return self._row_to_message(row)
            now = _utc_now()
            self._conn.execute(
                "UPDATE messages SET images = ? WHERE id = ? AND session_id = ?",
                (_json_dumps(filtered), message_id, session_id),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            self._conn.commit()
            return self.get_message(session_id, message_id)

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
            forked = self.create_session(
                title=title,
                workspace_path=orig.get("workspace_path", ""),
                kind=orig.get("kind", "harness"),
            )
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

    # ------------------------------------------------------------------
    # Isolated RPG Codex & Session Settings (mode: "???")
    # ------------------------------------------------------------------

    RPG_CODEX_CATEGORIES = {"character", "inventory", "location", "quest", "lore"}
    DEFAULT_RPG_ART_STYLE = (
        "cinematic dark fantasy illustration, dramatic chiaroscuro lighting, "
        "detailed brushwork, crisp facial fidelity, subtle film grain"
    )
    DEFAULT_RPG_NEGATIVE_PROMPT = (
        "blurry, deformed hands, extra limbs, inconsistent face, watermark, text overlay, lowres"
    )

    @staticmethod
    def _row_to_rpg_codex(row: sqlite3.Row) -> dict[str, Any]:
        from urllib.parse import quote

        ref_path = str(row["reference_image_path"] or "")
        ref_url = f"/api/files/raw?path={quote(ref_path, safe='/')}" if ref_path else ""
        attrs = _json_loads(row["attributes"], {})
        if not isinstance(attrs, dict):
            attrs = {}
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "category": row["category"],
            "name": row["name"],
            "summary": row["summary"],
            "appearance": row["appearance"],
            "attributes": attrs,
            "reference_image_path": ref_path,
            "reference_image_url": ref_url,
            "pinned": bool(row["pinned"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def list_rpg_codex(
        self,
        session_id: str | None = None,
        category: str | None = None,
        include_global: bool = True,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            if include_global:
                clauses.append("session_id IN (?, '')")
                params.append(session_id)
            else:
                clauses.append("session_id = ?")
                params.append(session_id)
        if category:
            cat = category.strip().lower()
            if cat in self.RPG_CODEX_CATEGORIES:
                clauses.append("category = ?")
                params.append(cat)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT * FROM rpg_codex
                {where}
                ORDER BY pinned DESC, category ASC, updated_at DESC
                """,
                params,
            ).fetchall()
            return [self._row_to_rpg_codex(r) for r in rows]

    def get_rpg_codex_entry(self, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rpg_codex WHERE id = ?", (entry_id,)
            ).fetchone()
            return self._row_to_rpg_codex(row) if row is not None else None

    def add_rpg_codex_entry(
        self,
        *,
        session_id: str = "",
        category: str = "character",
        name: str,
        summary: str = "",
        appearance: str = "",
        attributes: dict[str, Any] | None = None,
        reference_image_path: str = "",
        pinned: bool = True,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Codex entry name cannot be empty")
        cat = (category or "character").strip().lower()
        if cat not in self.RPG_CODEX_CATEGORIES:
            cat = "character"
        attrs = attributes if isinstance(attributes, dict) else {}
        eid = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rpg_codex (
                    id, session_id, category, name, summary, appearance,
                    attributes, reference_image_path, pinned, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    str(session_id or ""),
                    cat,
                    clean_name,
                    str(summary or "").strip(),
                    str(appearance or "").strip(),
                    _json_dumps(attrs),
                    str(reference_image_path or "").strip(),
                    1 if pinned else 0,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            return self.get_rpg_codex_entry(eid)  # type: ignore[return-value]

    def update_rpg_codex_entry(self, entry_id: str, **patch: Any) -> dict[str, Any] | None:
        with self._lock:
            existing = self.get_rpg_codex_entry(entry_id)
            if existing is None:
                return None
            allowed = {
                "category",
                "name",
                "summary",
                "appearance",
                "attributes",
                "reference_image_path",
                "pinned",
                "session_id",
            }
            updates: list[str] = []
            params: list[Any] = []
            for key, val in patch.items():
                if key not in allowed or val is None:
                    continue
                if key == "category":
                    cat = str(val).strip().lower()
                    val = cat if cat in self.RPG_CODEX_CATEGORIES else existing["category"]
                elif key == "name":
                    cleaned = str(val).strip()
                    if not cleaned:
                        continue
                    val = cleaned
                elif key in ("summary", "appearance", "reference_image_path", "session_id"):
                    val = str(val).strip()
                elif key == "attributes":
                    val = _json_dumps(val if isinstance(val, dict) else {})
                elif key == "pinned":
                    val = 1 if val else 0
                updates.append(f"{key} = ?")
                params.append(val)
            if updates:
                updates.append("updated_at = ?")
                params.append(_utc_now())
                params.append(entry_id)
                self._conn.execute(
                    f"UPDATE rpg_codex SET {', '.join(updates)} WHERE id = ?",
                    params,
                )
                self._conn.commit()
            return self.get_rpg_codex_entry(entry_id)

    def upsert_rpg_codex_by_name(
        self,
        *,
        session_id: str,
        category: str,
        name: str,
        summary: str | None = None,
        appearance: str | None = None,
        attributes: dict[str, Any] | None = None,
        reference_image_path: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Codex entry name cannot be empty")
        cat = (category or "character").strip().lower()
        if cat not in self.RPG_CODEX_CATEGORIES:
            cat = "character"
        with self._lock:
            row = self._conn.execute(
                """
                SELECT * FROM rpg_codex
                WHERE session_id = ? AND category = ? AND LOWER(name) = LOWER(?)
                LIMIT 1
                """,
                (str(session_id or ""), cat, clean_name),
            ).fetchone()
            if row is None:
                return self.add_rpg_codex_entry(
                    session_id=session_id,
                    category=cat,
                    name=clean_name,
                    summary=summary or "",
                    appearance=appearance or "",
                    attributes=attributes if isinstance(attributes, dict) else {},
                    reference_image_path=reference_image_path or "",
                    pinned=True if pinned is None else bool(pinned),
                )
            existing = self._row_to_rpg_codex(row)
            merged_attrs = dict(existing.get("attributes") or {})
            if isinstance(attributes, dict):
                merged_attrs.update(attributes)
            patch: dict[str, Any] = {"attributes": merged_attrs}
            if summary is not None and str(summary).strip():
                patch["summary"] = str(summary).strip()
            if appearance is not None and str(appearance).strip():
                patch["appearance"] = str(appearance).strip()
            if reference_image_path is not None and str(reference_image_path).strip():
                patch["reference_image_path"] = str(reference_image_path).strip()
            if pinned is not None:
                patch["pinned"] = bool(pinned)
            return self.update_rpg_codex_entry(existing["id"], **patch)  # type: ignore[return-value]

    def delete_rpg_codex_entry(self, entry_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM rpg_codex WHERE id = ?", (entry_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def delete_rpg_codex_by_name(self, session_id: str, category: str, name: str) -> bool:
        clean_name = (name or "").strip()
        if not clean_name:
            return False
        cat = (category or "character").strip().lower()
        with self._lock:
            cur = self._conn.execute(
                """
                DELETE FROM rpg_codex
                WHERE session_id = ? AND category = ? AND LOWER(name) = LOWER(?)
                """,
                (str(session_id or ""), cat, clean_name),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_rpg_settings(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rpg_session_settings WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return {
                    "session_id": session_id,
                    "premise": "",
                    "art_style": self.DEFAULT_RPG_ART_STYLE,
                    "negative_prompt": self.DEFAULT_RPG_NEGATIVE_PROMPT,
                    "aspect_ratio": "1:1",
                    "auto_track_memory": True,
                    "image_consistency_mode": "omni",
                    "seed_base": None,
                    "updated_at": "",
                }
            return {
                "session_id": row["session_id"],
                "premise": row["premise"],
                "art_style": row["art_style"] or self.DEFAULT_RPG_ART_STYLE,
                "negative_prompt": row["negative_prompt"],
                "aspect_ratio": row["aspect_ratio"] or "1:1",
                "auto_track_memory": bool(row["auto_track_memory"]),
                "image_consistency_mode": row["image_consistency_mode"] or "omni",
                "seed_base": row["seed_base"],
                "updated_at": row["updated_at"],
            }

    def update_rpg_settings(self, session_id: str, **patch: Any) -> dict[str, Any]:
        current = self.get_rpg_settings(session_id)
        premise = str(patch["premise"]) if patch.get("premise") is not None else current["premise"]
        art_style = str(patch["art_style"]).strip() if patch.get("art_style") is not None else current["art_style"]
        if not art_style:
            art_style = self.DEFAULT_RPG_ART_STYLE
        negative_prompt = (
            str(patch["negative_prompt"])
            if patch.get("negative_prompt") is not None
            else current["negative_prompt"]
        )
        aspect_ratio = str(patch["aspect_ratio"]) if patch.get("aspect_ratio") is not None else current["aspect_ratio"]
        if aspect_ratio not in ("1:1", "16:9", "3:4", "4:3"):
            aspect_ratio = "1:1"
        auto_track = (
            bool(patch["auto_track_memory"])
            if patch.get("auto_track_memory") is not None
            else current["auto_track_memory"]
        )
        consistency = (
            str(patch["image_consistency_mode"])
            if patch.get("image_consistency_mode") is not None
            else current["image_consistency_mode"]
        )
        if consistency not in ("omni", "prompt"):
            consistency = "omni"
        seed_base = current["seed_base"]
        if "seed_base" in patch:
            raw_seed = patch["seed_base"]
            if raw_seed in (None, ""):
                seed_base = None
            else:
                try:
                    seed_base = int(raw_seed)
                except (TypeError, ValueError):
                    seed_base = None
        now = _utc_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO rpg_session_settings (
                    session_id, premise, art_style, negative_prompt, aspect_ratio,
                    auto_track_memory, image_consistency_mode, seed_base, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    premise = excluded.premise,
                    art_style = excluded.art_style,
                    negative_prompt = excluded.negative_prompt,
                    aspect_ratio = excluded.aspect_ratio,
                    auto_track_memory = excluded.auto_track_memory,
                    image_consistency_mode = excluded.image_consistency_mode,
                    seed_base = excluded.seed_base,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    premise,
                    art_style,
                    negative_prompt,
                    aspect_ratio,
                    1 if auto_track else 0,
                    consistency,
                    seed_base,
                    now,
                ),
            )
            self._conn.commit()
        return self.get_rpg_settings(session_id)
