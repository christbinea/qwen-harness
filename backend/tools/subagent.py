"""Isolated read-only subagent delegation tool."""

from __future__ import annotations

from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec


async def _handle_delegate_subagent(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    role = str(args.get("role", "Researcher") or "Researcher").strip()
    task = str(args.get("task", "") or "").strip()
    if not task:
        return {"ok": False, "error": "Missing required argument: task"}
    if ctx.subagent_runner is None:
        return {"ok": False, "error": "Subagent runner is not configured in this context."}

    return await ctx.subagent_runner(
        role=role,
        task=task,
        workspace_root=ctx.workspace_root,
    )


def register_subagent_tools(registry: ToolRegistry) -> None:
    """Register subagent delegation tool."""
    registry.register(
        ToolSpec(
            name="delegate_subagent",
            description=(
                "Delegate a focused read-only investigation or research subtask to an isolated subagent "
                "with a fresh context window (can search files, read code, inspect git, and search the web)."
            ),
            category="subagent",
            parameters={
                "type": "object",
                "properties": {
                    "role": {
                        "type": "string",
                        "description": "Short job title for the subagent (e.g. 'Codebase Auditor').",
                    },
                    "task": {
                        "type": "string",
                        "description": "Clear task description and what summary to return.",
                    },
                },
                "required": ["role", "task"],
            },
            handler=_handle_delegate_subagent,
            read_only=True,
        )
    )
