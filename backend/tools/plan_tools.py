"""Live session plan tracking and SKILL.md reader tools."""

from __future__ import annotations

from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec


async def _handle_update_plan(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    steps = args.get("steps")
    if not isinstance(steps, list):
        return {"ok": False, "error": "Argument 'steps' must be an array of {title, status} objects."}
    goal = str(args.get("goal", "") or "").strip()

    if ctx.memory_store is None or not ctx.session_id:
        return {"ok": False, "error": "Session plan store unavailable."}

    plan = ctx.memory_store.set_plan(ctx.session_id, steps, goal=goal)
    await ctx.emit_event("plan", plan)
    return {"ok": True, "plan": plan}


async def _handle_read_skill(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    name = str(args.get("name", "") or "").strip()
    if not name:
        return {"ok": False, "error": "Missing required argument: name"}
    if ctx.skill_manager is None:
        return {"ok": False, "error": "Skill manager unavailable."}
    skill = ctx.skill_manager.get_skill(name)
    if skill is None:
        available = [s["name"] for s in ctx.skill_manager.list_skills()]
        return {
            "ok": False,
            "error": f"Skill '{name}' not found. Available: {', '.join(available) or 'none'}",
        }
    return {
        "ok": True,
        "name": skill["name"],
        "description": skill["description"],
        "source": skill["source"],
        "content": skill["content"],
    }


def register_plan_tools(registry: ToolRegistry) -> None:
    """Register structured planning and skill-loading tools."""
    specs = [
        ToolSpec(
            name="update_plan",
            description=(
                "Create or update the live checklist plan pinned at the top of the current thread. "
                "Use this for multi-step tasks and update statuses ('pending', 'in_progress', 'done', 'skipped', 'failed')."
            ),
            category="planning",
            parameters={
                "type": "object",
                "properties": {
                    "goal": {"type": "string", "description": "Optional short summary of the overall goal."},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "Short imperative step title."},
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "done", "skipped", "failed"],
                                },
                            },
                            "required": ["title", "status"],
                        },
                    },
                },
                "required": ["steps"],
            },
            handler=_handle_update_plan,
            read_only=True,
        ),
        ToolSpec(
            name="read_skill",
            description="Read the full instructions of an installed SKILL.md skill by name.",
            category="planning",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill name to load (e.g. 'taste-skill')."},
                },
                "required": ["name"],
            },
            handler=_handle_read_skill,
            read_only=True,
        ),
    ]
    for spec in specs:
        registry.register(spec)
