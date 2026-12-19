"""Turn-level workspace file checkpoints, diff capture, and git inspection."""

from __future__ import annotations

import base64
import difflib
import subprocess
from pathlib import Path
from typing import Any

from backend.memory import MemoryStore
from backend.tools.filesystem import resolve_workspace_path
from backend.workspace import WorkspaceManager

MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024


def _build_text_diff(path: str, before: bytes | None, after: bytes | None) -> str:
    try:
        before_txt = (before or b"").decode("utf-8")
        after_txt = (after or b"").decode("utf-8")
    except UnicodeDecodeError:
        return f"Binary file changed: {path}"
    lines = list(
        difflib.unified_diff(
            before_txt.splitlines(),
            after_txt.splitlines(),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="",
            n=2,
        )
    )
    diff = "\n".join(lines)
    if len(diff) > 8000:
        diff = diff[:8000] + "\n...[diff truncated]"
    return diff


class CheckpointManager:
    """Stores per-turn workspace snapshots and restores previous file states safely."""

    def __init__(self, workspace_manager: WorkspaceManager, memory_store: MemoryStore) -> None:
        self.workspace_manager = workspace_manager
        self.memory_store = memory_store

    def commit_turn_checkpoint(
        self,
        session_id: str,
        message_id: str,
        label: str,
        raw_changes: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not raw_changes:
            return None

        # Deduplicate by path: keep earliest pre-turn state and latest post-turn state.
        by_path: dict[str, dict[str, Any]] = {}
        for ch in raw_changes:
            path = str(ch.get("path", "") or "").strip()
            if not path:
                continue
            if path not in by_path:
                by_path[path] = {
                    "path": path,
                    "action": str(ch.get("action", "modified")),
                    "existed": bool(ch.get("existed", False)),
                    "before_bytes": ch.get("before_bytes"),
                    "after_bytes": ch.get("after_bytes"),
                    "diff": ch.get("diff", ""),
                }
            else:
                entry = by_path[path]
                entry["after_bytes"] = ch.get("after_bytes")
                entry["action"] = str(ch.get("action", entry["action"]))
                if ch.get("diff"):
                    entry["diff"] = ch["diff"]

        if not by_path:
            return None

        stored_files: list[dict[str, Any]] = []
        for path, entry in by_path.items():
            before_bytes: bytes | None = entry.get("before_bytes")
            after_bytes: bytes | None = entry.get("after_bytes")

            if before_bytes is not None and len(before_bytes) > MAX_SNAPSHOT_BYTES:
                before_b64 = None
                too_large = True
            elif before_bytes is not None:
                before_b64 = base64.b64encode(before_bytes).decode("ascii")
                too_large = False
            else:
                before_b64 = None
                too_large = False

            diff_text = str(entry.get("diff") or "")
            if not diff_text:
                diff_text = _build_text_diff(path, before_bytes, after_bytes)

            stored_files.append(
                {
                    "path": path,
                    "action": entry["action"],
                    "existed": bool(entry["existed"]),
                    "before_b64": before_b64,
                    "too_large": too_large,
                    "diff": diff_text,
                }
            )

        cp = self.memory_store.create_checkpoint(
            session_id=session_id,
            message_id=message_id,
            label=(label or "Agent turn")[:120],
            files=stored_files,
        )
        return {
            "id": cp["id"],
            "session_id": cp["session_id"],
            "message_id": cp["message_id"],
            "label": cp["label"],
            "created_at": cp["created_at"],
            "file_count": len(stored_files),
            "files": [
                {
                    "path": f["path"],
                    "action": f["action"],
                    "diff": f["diff"],
                }
                for f in stored_files
            ],
        }

    def restore_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        cp = self.memory_store.get_checkpoint(checkpoint_id)
        if cp is None:
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_id}")

        root = self.workspace_manager.root
        restored: list[str] = []
        deleted: list[str] = []
        skipped: list[str] = []

        for f in cp.get("files", []):
            rel = str(f.get("path", "") or "").strip()
            if not rel:
                continue
            target = resolve_workspace_path(root, rel, allow_root=False)
            existed = bool(f.get("existed", False))
            if not existed:
                if target.exists() and target.is_file():
                    target.unlink()
                    deleted.append(rel)
                continue

            if f.get("too_large"):
                skipped.append(rel)
                continue

            b64 = f.get("before_b64")
            if b64 is None:
                skipped.append(rel)
                continue
            raw = base64.b64decode(b64)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
            restored.append(rel)

        return {
            "ok": True,
            "checkpoint_id": checkpoint_id,
            "restored": restored,
            "deleted": deleted,
            "skipped": skipped,
        }

    def get_git_overview(self) -> dict[str, Any]:
        root = self.workspace_manager.root
        if not (root / ".git").exists():
            # Also check parent git repo if workspace is inside one
            try:
                chk = subprocess.run(
                    ["git", "rev-parse", "--is-inside-work-tree"],
                    cwd=str(root),
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if chk.returncode != 0 or chk.stdout.strip() != "true":
                    return {"is_git": False, "branch": "", "dirty_files": [], "diff": ""}
            except Exception:
                return {"is_git": False, "branch": "", "dirty_files": [], "diff": ""}

        try:
            branch_proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            status_proc = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=4,
                check=False,
            )
            diff_proc = subprocess.run(
                ["git", "diff", "--no-color"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            dirty = [line for line in status_proc.stdout.splitlines() if line.strip()]
            diff_text = diff_proc.stdout
            if len(diff_text) > 30000:
                diff_text = diff_text[:30000] + "\n...[diff truncated]"
            return {
                "is_git": True,
                "branch": branch_proc.stdout.strip() or "HEAD",
                "dirty_files": dirty,
                "diff": diff_text,
            }
        except Exception:
            return {"is_git": False, "branch": "", "dirty_files": [], "diff": ""}

    def get_changes_overview(self, session_id: str | None = None) -> dict[str, Any]:
        return {
            "checkpoints": self.memory_store.list_checkpoints(session_id=session_id, limit=40),
            "git": self.get_git_overview(),
        }
