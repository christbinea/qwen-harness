"""Core tool registry, execution context, and policy gating for Qwen Harness."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Optional

logger = logging.getLogger(__name__)

ToolCategory = Literal[
    "filesystem",
    "shell",
    "web",
    "browser",
    "memory",
    "image",
    "mcp",
    "git",
    "planning",
    "subagent",
]

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "filesystem",
        "shell",
        "web",
        "browser",
        "memory",
        "image",
        "mcp",
        "git",
        "planning",
        "subagent",
    }
)


@dataclass
class ToolContext:
    """Execution context injected into every tool call by the agent loop."""

    workspace_root: Path
    memory_store: Any = None
    colab_client: Any = None
    browser_manager: Any = None
    session_id: str = ""
    emit: Optional[Callable[..., Any]] = None
    request_approval: Optional[Callable[..., Any]] = None
    auto_approve_shell: Optional[bool] = None
    auto_approve_browser: Optional[bool] = None
    config: Any = None
    checkpoint_collector: Optional[list[dict[str, Any]]] = None
    skill_manager: Any = None
    subagent_runner: Optional[Callable[..., Any]] = None
    harness_mode: str = "agent"

    def __post_init__(self) -> None:
        self.workspace_root = Path(self.workspace_root).resolve()

    async def emit_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Safely invoke `ctx.emit(event_type, data)` whether sync or async."""
        if self.emit is None:
            return
        try:
            result = self.emit(event_type, data)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # pragma: no cover - telemetry must never crash tools
            logger.warning("Failed to emit tool event %r: %s", event_type, exc)

    async def ask_approval(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        reason: str = "",
    ) -> bool:
        """Request user approval via `ctx.request_approval`. Fails closed if absent."""
        if self.request_approval is None:
            return False

        fn = self.request_approval
        try:
            sig = inspect.signature(fn)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            has_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            if has_varargs or len(params) >= 3:
                outcome = fn(tool_name, arguments, reason)
            else:
                outcome = fn(tool_name, arguments)

            if inspect.isawaitable(outcome):
                outcome = await outcome

            if isinstance(outcome, dict):
                return bool(outcome.get("approved", False))
            return bool(outcome)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Approval callback raised for %s: %s", tool_name, exc)
            return False


@dataclass
class ToolSpec:
    """Declarative specification and async handler for a single harness tool."""

    name: str
    description: str
    category: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[dict[str, Any]]]
    enabled: bool = True
    require_approval: bool = False
    read_only: bool = False
    source: str = "builtin"

    def __post_init__(self) -> None:
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid tool category {self.category!r}; expected one of {sorted(VALID_CATEGORIES)}"
            )
        if not isinstance(self.parameters, dict) or not self.parameters:
            self.parameters = {"type": "object", "properties": {}}
        elif "type" not in self.parameters:
            self.parameters = {"type": "object", **self.parameters}

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata for REST APIs and UI tool tables."""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "parameters": self.parameters,
            "enabled": self.enabled,
            "require_approval": self.require_approval,
            "read_only": self.read_only,
            "source": self.source,
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Convert to OpenAI-compatible function tool schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Central registry for built-in and MCP tools with policy gating and safe execution."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}
        self._saved_policies: dict[str, dict[str, bool]] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register or replace a tool specification, preserving saved user policy toggles."""
        saved = self._saved_policies.get(spec.name)
        if saved:
            if "enabled" in saved:
                spec.enabled = saved["enabled"]
            if "require_approval" in saved:
                spec.require_approval = saved["require_approval"]
        self._tools[spec.name] = spec

    def unregister(self, name: str) -> bool:
        """Remove a single tool by name."""
        return self._tools.pop(name, None) is not None

    def unregister_by_source(self, source: str) -> int:
        """Remove all tools belonging to a given source (e.g., an MCP server name)."""
        to_remove = [name for name, spec in self._tools.items() if spec.source == source]
        for name in to_remove:
            self._tools.pop(name, None)
        return len(to_remove)

    def get(self, name: str) -> Optional[ToolSpec]:
        """Look up a registered ToolSpec by name."""
        return self._tools.get(name)

    def list_specs(
        self,
        include_disabled: bool = True,
        category: Optional[str] = None,
        source: Optional[str] = None,
    ) -> list[ToolSpec]:
        """Return registered ToolSpec objects filtered optionally by status/category/source."""
        specs: list[ToolSpec] = []
        for spec in self._tools.values():
            if not include_disabled and not spec.enabled:
                continue
            if category is not None and spec.category != category:
                continue
            if source is not None and spec.source != source:
                continue
            specs.append(spec)
        return specs

    def list_tools(
        self,
        include_disabled: bool = True,
        category: Optional[str] = None,
        source: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return JSON-serializable metadata dicts for registered tools."""
        return [
            spec.to_dict()
            for spec in self.list_specs(
                include_disabled=include_disabled,
                category=category,
                source=source,
            )
        ]

    def set_tool_policy(
        self,
        name: str,
        enabled: Optional[bool] = None,
        require_approval: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Update enabled and/or require_approval policy for a tool."""
        spec = self._tools.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: {name}")

        policy = self._saved_policies.setdefault(name, {})
        if enabled is not None:
            spec.enabled = bool(enabled)
            policy["enabled"] = spec.enabled
        if require_approval is not None:
            spec.require_approval = bool(require_approval)
            policy["require_approval"] = spec.require_approval
        return spec.to_dict()

    def set_category_approval(self, category: str, require_approval: bool) -> int:
        """Update require_approval across all currently registered tools in a category."""
        updated = 0
        for spec in self._tools.values():
            if spec.category == category:
                spec.require_approval = bool(require_approval)
                self._saved_policies.setdefault(spec.name, {})[
                    "require_approval"
                ] = spec.require_approval
                updated += 1
        return updated

    def openai_tools(
        self,
        categories: Optional[list[str]] = None,
        *,
        read_only_only: bool = False,
        exclude_names: Optional[set[str]] = None,
    ) -> list[dict[str, Any]]:
        """Return OpenAI tool definitions for enabled tools only."""
        allowed = set(categories) if categories is not None else None
        excluded = exclude_names or set()
        result: list[dict[str, Any]] = []
        for spec in self._tools.values():
            if not spec.enabled:
                continue
            if spec.name in excluded:
                continue
            if allowed is not None and spec.category not in allowed:
                continue
            if read_only_only and not spec.read_only:
                continue
            result.append(spec.to_openai_tool())
        return result

    def needs_approval(self, name: str, ctx: Optional[ToolContext] = None) -> bool:
        """Determine whether executing `name` under `ctx` requires user approval."""
        spec = self._tools.get(name)
        if spec is None:
            return False

        if ctx is not None:
            if spec.category == "shell" and ctx.auto_approve_shell is True:
                return False
            if spec.category == "browser" and ctx.auto_approve_browser is True:
                return False

        return bool(spec.require_approval)

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | str | None,
        ctx: ToolContext,
        *,
        skip_approval: bool = False,
    ) -> dict[str, Any]:
        """Safely parse args, enforce enabled/approval policies, and run tool handler.

        Never raises normal tool exceptions so a single failing tool cannot crash the agent loop.
        Propagates `asyncio.CancelledError` so session cancellation works cleanly.
        """
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}

        if not spec.enabled:
            return {"ok": False, "error": f"Tool '{name}' is currently disabled."}

        if ctx.harness_mode in ("plan", "ask") and not spec.read_only:
            return {
                "ok": False,
                "error": (
                    f"Tool '{name}' modifies state and is blocked in {ctx.harness_mode.upper()} mode. "
                    "Use read-only tools or update_plan, or ask the user to switch to Agent mode."
                ),
            }

        parsed_args, parse_error = self._normalize_arguments(arguments)
        if parse_error is not None:
            return {"ok": False, "error": parse_error}

        if not skip_approval and self.needs_approval(name, ctx):
            reason = self._build_approval_reason(spec, parsed_args)
            if ctx.request_approval is None:
                return {
                    "ok": False,
                    "denied": True,
                    "approval_required": True,
                    "error": (
                        f"Approval required to run '{name}', but no approval handler "
                        "is available."
                    ),
                }
            approved = await ctx.ask_approval(name, parsed_args, reason)
            if not approved:
                return {
                    "ok": False,
                    "denied": True,
                    "approval_required": True,
                    "error": f"Execution of tool '{name}' was denied by the user.",
                }

        try:
            outcome = spec.handler(parsed_args, ctx)
            if inspect.isawaitable(outcome):
                outcome = await outcome
        except asyncio.CancelledError:
            raise
        except ValueError as exc:
            logger.warning("Tool %s rejected invalid input: %s", name, exc)
            return {
                "ok": False,
                "error": str(exc),
            }
        except Exception as exc:
            logger.exception("Tool %s failed with unhandled exception", name)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

        if isinstance(outcome, dict):
            if "ok" not in outcome:
                outcome = {"ok": "error" not in outcome, **outcome}
            return outcome

        return {"ok": True, "result": outcome}

    @staticmethod
    def _normalize_arguments(
        arguments: dict[str, Any] | str | None,
    ) -> tuple[dict[str, Any], Optional[str]]:
        if arguments is None:
            return {}, None
        if isinstance(arguments, dict):
            return dict(arguments), None
        if isinstance(arguments, str):
            stripped = arguments.strip()
            if not stripped:
                return {}, None
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return {}, f"Invalid JSON arguments: {exc}"
            if not isinstance(decoded, dict):
                return {}, "Tool arguments must decode to a JSON object."
            return decoded, None
        return {}, f"Unsupported arguments type: {type(arguments).__name__}"

    @staticmethod
    def _build_approval_reason(spec: ToolSpec, arguments: dict[str, Any]) -> str:
        if spec.name == "run_command":
            cmd = str(arguments.get("command", "")).strip()
            cwd = str(arguments.get("cwd", ".")).strip() or "."
            preview = cmd if len(cmd) <= 140 else cmd[:137] + "..."
            return f"Run shell command in '{cwd}': {preview}"
        return f"Execute {spec.category} tool '{spec.name}'"
