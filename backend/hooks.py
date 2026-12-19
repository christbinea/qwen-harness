"""Lifecycle hooks (`PreToolUse`, `PostToolUse`, `Stop`) scoped to the active workspace."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from backend.tools.shell import _run_subprocess_sync
from backend.workspace import WorkspaceManager

VALID_HOOK_EVENTS = {"PreToolUse", "PostToolUse", "Stop"}

STARTER_HOOK_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "tpl-block-rm-rf",
        "name": "Block destructive rm -rf",
        "event": "PreToolUse",
        "matcher": "^run_command$",
        "command": (
            "python -c \"import os,json,sys; p=json.loads(os.environ.get('HARNESS_HOOK_PAYLOAD','{}')); "
            "cmd=str((p.get('arguments') or {}).get('command','')); "
            "sys.exit(1) if 'rm -rf' in cmd.lower() else sys.exit(0)\""
        ),
        "enabled": True,
        "timeout": 30,
    },
    {
        "id": "tpl-audit-log",
        "name": "Log tool calls to .harness/audit.log",
        "event": "PostToolUse",
        "matcher": "*",
        "command": (
            "python -c \"import os,pathlib,datetime; "
            "p=pathlib.Path(os.environ['HARNESS_WORKSPACE'])/'.harness'/'audit.log'; "
            "p.parent.mkdir(parents=True,exist_ok=True); "
            "p.open('a',encoding='utf-8').write(f\\\"{datetime.datetime.utcnow().isoformat()} {os.environ.get('HARNESS_TOOL_NAME','')}\\n\\\")\""
        ),
        "enabled": True,
        "timeout": 30,
    },
    {
        "id": "tpl-py-compile",
        "name": "Syntax-check Python files after edit",
        "event": "PostToolUse",
        "matcher": "^(write_file|edit_file|multi_edit_file)$",
        "command": (
            "python -c \"import os,json,py_compile,pathlib; "
            "p=json.loads(os.environ.get('HARNESS_HOOK_PAYLOAD','{}')); "
            "rel=str((p.get('arguments') or {}).get('path','')); "
            "fp=pathlib.Path(os.environ['HARNESS_WORKSPACE'])/rel; "
            "py_compile.compile(str(fp), doraise=True) if rel.endswith('.py') and fp.exists() else None\""
        ),
        "enabled": True,
        "timeout": 30,
    },
]


def _run_hook_with_env(
    command: str,
    cwd_path: str,
    timeout: int,
    extra_env: dict[str, str],
) -> dict[str, Any]:
    """Run a hook subprocess with HARNESS_* env vars without mutating process env."""
    merged_env = {**os.environ, **extra_env}
    return _run_subprocess_sync(command, cwd_path, timeout, env=merged_env)


class HookManager:
    """Loads, persists, and executes workspace lifecycle hooks."""

    def __init__(self, data_dir: Path | str, workspace_manager: WorkspaceManager) -> None:
        self.data_dir = Path(data_dir)
        self.workspace_manager = workspace_manager

    def _hooks_file(self) -> Path:
        ws_file = self.workspace_manager.root / ".harness" / "hooks.json"
        if ws_file.exists():
            return ws_file
        return ws_file

    def _fallback_file(self) -> Path:
        return self.data_dir / "hooks.json"

    def list_hooks(self) -> list[dict[str, Any]]:
        path = self._hooks_file()
        if not path.exists():
            fb = self._fallback_file()
            if not fb.exists():
                return []
            path = fb
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw.get("hooks", []) if isinstance(raw, dict) else []
            out: list[dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                ev = str(item.get("event", "PreToolUse"))
                if ev not in VALID_HOOK_EVENTS:
                    continue
                out.append(
                    {
                        "id": str(item.get("id") or f"hook-{uuid.uuid4().hex[:8]}"),
                        "name": str(item.get("name") or item.get("command", "")[:40] or "Hook"),
                        "event": ev,
                        "matcher": str(item.get("matcher") or "*"),
                        "command": str(item.get("command") or ""),
                        "enabled": bool(item.get("enabled", True)),
                        "timeout": max(1, min(60, int(item.get("timeout", 15) or 15))),
                    }
                )
            return out
        except Exception:
            return []

    def save_hooks(self, hooks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for item in hooks:
            if not isinstance(item, dict):
                continue
            ev = str(item.get("event", "PreToolUse"))
            if ev not in VALID_HOOK_EVENTS:
                raise ValueError(f"Invalid hook event: {ev}")
            cmd = str(item.get("command") or "").strip()
            if not cmd:
                continue
            cleaned.append(
                {
                    "id": str(item.get("id") or f"hook-{uuid.uuid4().hex[:8]}"),
                    "name": str(item.get("name") or cmd[:40]).strip(),
                    "event": ev,
                    "matcher": str(item.get("matcher") or "*").strip() or "*",
                    "command": cmd,
                    "enabled": bool(item.get("enabled", True)),
                    "timeout": max(1, min(60, int(item.get("timeout", 15) or 15))),
                }
            )
        target = self.workspace_manager.root / ".harness" / "hooks.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"hooks": cleaned}, indent=2), encoding="utf-8")
        return cleaned

    def get_templates(self) -> list[dict[str, Any]]:
        return [dict(t) for t in STARTER_HOOK_TEMPLATES]

    @staticmethod
    def _matches(matcher: str, tool_name: str) -> bool:
        m = (matcher or "*").strip()
        if not m or m == "*":
            return True
        if not tool_name:
            return True
        try:
            return bool(re.search(m, tool_name))
        except re.error:
            return m == tool_name

    async def run_hooks(
        self,
        event: str,
        *,
        tool_name: str = "",
        arguments: dict[str, Any] | None = None,
        result: Any = None,
        session_id: str = "",
    ) -> dict[str, Any]:
        if event not in VALID_HOOK_EVENTS:
            return {"blocked": False, "outputs": []}

        hooks = [
            h
            for h in self.list_hooks()
            if h.get("enabled", True)
            and h.get("event") == event
            and (event == "Stop" or self._matches(str(h.get("matcher", "*")), tool_name))
        ]
        if not hooks:
            return {"blocked": False, "outputs": []}

        payload_dict: dict[str, Any] = {
            "event": event,
            "tool_name": tool_name,
            "session_id": session_id,
            "arguments": arguments or {},
        }
        if result is not None:
            payload_dict["result"] = result
        payload_str = json.dumps(payload_dict, ensure_ascii=False, default=str)[:8000]

        extra_env = {
            "HARNESS_HOOK_EVENT": event,
            "HARNESS_TOOL_NAME": tool_name,
            "HARNESS_SESSION_ID": session_id,
            "HARNESS_WORKSPACE": str(self.workspace_manager.root),
            "HARNESS_HOOK_PAYLOAD": payload_str,
        }

        outputs: list[dict[str, Any]] = []
        for h in hooks:
            res = await asyncio.to_thread(
                _run_hook_with_env,
                h["command"],
                str(self.workspace_manager.root),
                int(h.get("timeout", 15)),
                extra_env,
            )
            stdout_txt = str(res.get("stdout", "") or "").strip()
            stderr_txt = str(res.get("stderr", "") or "").strip()
            entry = {
                "hook_id": h["id"],
                "name": h.get("name", h["id"]),
                "ok": bool(res.get("ok", False)),
                "exit_code": int(res.get("exit_code", -1)),
                "stdout": stdout_txt[:500],
                "stderr": stderr_txt[:500],
            }
            outputs.append(entry)
            if event == "PreToolUse" and not entry["ok"]:
                reason = stderr_txt or stdout_txt or f"Blocked by PreToolUse hook '{entry['name']}'"
                return {
                    "blocked": True,
                    "hook_id": h["id"],
                    "hook_name": entry["name"],
                    "reason": reason[:600],
                    "outputs": outputs,
                }
        return {"blocked": False, "outputs": outputs}
