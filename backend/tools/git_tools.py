"""Git inspection and commit tools scoped to the active workspace."""

from __future__ import annotations

import asyncio
import subprocess
from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec


def _run_git(cwd: str, args: list[str], timeout: int = 15) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


async def _handle_git_status(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del args

    def _run() -> dict[str, Any]:
        cwd = str(ctx.workspace_root)
        chk = _run_git(cwd, ["rev-parse", "--is-inside-work-tree"])
        if chk.returncode != 0 or chk.stdout.strip() != "true":
            return {"ok": False, "error": "Active workspace is not a git repository."}
        branch = _run_git(cwd, ["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
        status = _run_git(cwd, ["status", "--porcelain"]).stdout
        lines = [line for line in status.splitlines() if line.strip()]
        return {
            "ok": True,
            "branch": branch,
            "dirty_count": len(lines),
            "entries": lines,
        }

    return await asyncio.to_thread(_run)


async def _handle_git_diff(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    rel_path = str(args.get("path", "") or "").strip()
    staged = bool(args.get("staged", False))

    def _run() -> dict[str, Any]:
        cwd = str(ctx.workspace_root)
        cmd = ["diff", "--no-color"]
        if staged:
            cmd.append("--staged")
        if rel_path:
            cmd.extend(["--", rel_path])
        proc = _run_git(cwd, cmd)
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or "git diff failed").strip()}
        diff_text = proc.stdout
        truncated = False
        if len(diff_text) > 20000:
            diff_text = diff_text[:20000] + "\n...[diff truncated at 20KB]"
            truncated = True
        return {"ok": True, "diff": diff_text, "truncated": truncated}

    return await asyncio.to_thread(_run)


async def _handle_git_log(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    limit = max(1, min(int(args.get("limit", 15) or 15), 50))

    def _run() -> dict[str, Any]:
        cwd = str(ctx.workspace_root)
        proc = _run_git(cwd, ["log", f"-n{limit}", "--oneline", "--decorate"])
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or "git log failed").strip()}
        commits = [line for line in proc.stdout.splitlines() if line.strip()]
        return {"ok": True, "commits": commits, "count": len(commits)}

    return await asyncio.to_thread(_run)


async def _handle_git_commit(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    message = str(args.get("message", "") or "").strip()
    if not message:
        return {"ok": False, "error": "Missing required argument: message"}
    add_all = bool(args.get("add_all", True))

    def _run() -> dict[str, Any]:
        cwd = str(ctx.workspace_root)
        if add_all:
            add_proc = _run_git(cwd, ["add", "-A"])
            if add_proc.returncode != 0:
                return {"ok": False, "error": (add_proc.stderr or "git add failed").strip()}
        proc = _run_git(cwd, ["commit", "-m", message])
        if proc.returncode != 0:
            return {"ok": False, "error": (proc.stderr or proc.stdout or "git commit failed").strip()}
        return {"ok": True, "output": proc.stdout.strip()}

    return await asyncio.to_thread(_run)


def register_git_tools(registry: ToolRegistry) -> None:
    """Register git inspection and commit tools."""
    specs = [
        ToolSpec(
            name="git_status",
            description="Show the current git branch and modified/untracked files in the workspace.",
            category="git",
            parameters={"type": "object", "properties": {}},
            handler=_handle_git_status,
            read_only=True,
        ),
        ToolSpec(
            name="git_diff",
            description="Show unified git diff for the workspace or a specific relative path.",
            category="git",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional relative file path."},
                    "staged": {"type": "boolean", "description": "Show staged diff.", "default": False},
                },
            },
            handler=_handle_git_diff,
            read_only=True,
        ),
        ToolSpec(
            name="git_log",
            description="Show recent git commit history in the workspace.",
            category="git",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of commits (default 15).", "default": 15},
                },
            },
            handler=_handle_git_log,
            read_only=True,
        ),
        ToolSpec(
            name="git_commit",
            description="Stage workspace changes and create a git commit (requires user approval).",
            category="git",
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Commit message."},
                    "add_all": {"type": "boolean", "description": "Run git add -A first (default true).", "default": True},
                },
                "required": ["message"],
            },
            handler=_handle_git_commit,
            require_approval=True,
            read_only=False,
        ),
    ]
    for spec in specs:
        registry.register(spec)
