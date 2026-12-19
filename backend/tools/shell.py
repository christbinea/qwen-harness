"""Approval-gated shell execution tool confined to the active workspace."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from typing import Any

from .filesystem import resolve_workspace_path, to_rel_posix
from .registry import ToolContext, ToolRegistry, ToolSpec

MAX_OUTPUT_BYTES = 12 * 1024
DEFAULT_TIMEOUT = 60
MAX_TIMEOUT = 300


def _truncate_bytes(data: bytes, limit: int) -> tuple[str, bool]:
    if len(data) <= limit:
        return data.decode("utf-8", errors="replace"), False
    sliced = data[:limit].decode("utf-8", errors="replace")
    return sliced + "\n...[output truncated at 12KB]", True


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
                check=False,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_subprocess_sync(
    command: str,
    cwd_path: str,
    timeout: int,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    if sys.platform == "win32":
        argv = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            command,
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        argv = ["/bin/sh", "-c", command]
        creationflags = 0

    proc = subprocess.Popen(
        argv,
        cwd=cwd_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        env=env,
        creationflags=creationflags,
    )

    timed_out = False
    try:
        raw_out, raw_err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(proc)
        try:
            raw_out, raw_err = proc.communicate(timeout=3)
        except Exception:
            raw_out, raw_err = b"", b""

    # Allocate up to 12KB across stdout + stderr (prioritizing stdout, reserving up to 4KB for stderr when needed)
    if len(raw_out) + len(raw_err) <= MAX_OUTPUT_BYTES:
        stdout_str, out_trunc = _truncate_bytes(raw_out, MAX_OUTPUT_BYTES)
        stderr_str, err_trunc = _truncate_bytes(raw_err, MAX_OUTPUT_BYTES)
    else:
        err_budget = min(len(raw_err), MAX_OUTPUT_BYTES // 3)
        out_budget = MAX_OUTPUT_BYTES - err_budget
        stdout_str, out_trunc = _truncate_bytes(raw_out, out_budget)
        stderr_str, err_trunc = _truncate_bytes(raw_err, err_budget)

    exit_code = -1 if timed_out else int(proc.returncode or 0)
    result: dict[str, Any] = {
        "ok": (not timed_out) and (exit_code == 0),
        "exit_code": exit_code,
        "stdout": stdout_str,
        "stderr": stderr_str,
        "timed_out": timed_out,
        "truncated": out_trunc or err_trunc,
    }
    if timed_out:
        result["error"] = f"Command timed out after {timeout}s."
    return result


async def _handle_run_command(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    command = str(args.get("command", "") or "").strip()
    if not command:
        return {"ok": False, "error": "Missing required argument: command"}

    cwd_arg = str(args.get("cwd", ".") or ".")
    try:
        timeout = int(args.get("timeout", DEFAULT_TIMEOUT) or DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    timeout = max(1, min(timeout, MAX_TIMEOUT))

    target_cwd = resolve_workspace_path(ctx.workspace_root, cwd_arg, allow_root=True)
    if not target_cwd.exists() or not target_cwd.is_dir():
        return {"ok": False, "error": f"Working directory does not exist: {cwd_arg}"}

    result = await asyncio.to_thread(_run_subprocess_sync, command, str(target_cwd), timeout)
    result["cwd"] = to_rel_posix(ctx.workspace_root, target_cwd)
    return result


def register_shell_tools(
    registry: ToolRegistry,
    *,
    auto_approve_shell: bool = False,
) -> None:
    """Register the approval-gated workspace shell tool."""
    registry.register(
        ToolSpec(
            name="run_command",
            description=(
                "Execute a PowerShell/shell command inside the active workspace directory. "
                "Captures stdout, stderr, and exit code (truncated safely to 12KB)."
            ),
            category="shell",
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell/PowerShell command string to execute.",
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Working directory relative to workspace root (default '.').",
                        "default": ".",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds (1-300, default 60).",
                        "default": 60,
                    },
                },
                "required": ["command"],
            },
            handler=_handle_run_command,
            enabled=True,
            require_approval=not auto_approve_shell,
            source="builtin",
        )
    )
