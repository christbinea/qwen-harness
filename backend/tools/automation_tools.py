"""Agent tools for listing and creating scheduled workspace automations."""

from __future__ import annotations

from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec


async def _handle_list_automations(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del args
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store unavailable."}
    items = ctx.memory_store.list_automations()
    return {"ok": True, "automations": items, "count": len(items)}


async def _handle_create_automation(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store unavailable."}
    name = str(args.get("name", "") or "").strip()
    prompt = str(args.get("prompt", "") or "").strip()
    if not name or not prompt:
        return {"ok": False, "error": "Both 'name' and 'prompt' are required."}
    interval_minutes = max(1, min(10080, int(args.get("interval_minutes", 60) or 60)))
    harness_mode = str(args.get("harness_mode", "agent") or "agent").strip().lower()
    if harness_mode not in ("agent", "plan", "ask"):
        harness_mode = "agent"
    enabled = bool(args.get("enabled", True))
    item = ctx.memory_store.create_automation(
        name=name,
        prompt=prompt,
        interval_minutes=interval_minutes,
        harness_mode=harness_mode,
        enabled=enabled,
    )
    return {"ok": True, "automation": item}


def register_automation_tools(registry: ToolRegistry) -> None:
    """Register scheduled automation inspection and creation tools."""
    specs = [
        ToolSpec(
            name="list_automations",
            description="List all configured recurring workspace automations and their last run status.",
            category="planning",
            parameters={"type": "object", "properties": {}},
            handler=_handle_list_automations,
            read_only=True,
        ),
        ToolSpec(
            name="create_automation",
            description="Schedule a recurring autonomous harness prompt at a fixed minute interval.",
            category="planning",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short automation name."},
                    "prompt": {"type": "string", "description": "Prompt to execute each run."},
                    "interval_minutes": {
                        "type": "integer",
                        "description": "Interval in minutes (1 to 10080, default 60).",
                        "default": 60,
                    },
                    "harness_mode": {
                        "type": "string",
                        "enum": ["agent", "plan", "ask"],
                        "default": "agent",
                    },
                    "enabled": {"type": "boolean", "default": True},
                },
                "required": ["name", "prompt"],
            },
            handler=_handle_create_automation,
        ),
    ]
    for spec in specs:
        registry.register(spec)
