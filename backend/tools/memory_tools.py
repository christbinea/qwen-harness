"""Persistent long-term memory tools backed by ctx.memory_store."""

from __future__ import annotations

import inspect
from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _handle_memory_save(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store is not configured."}

    content = str(args.get("content", "") or "").strip()
    if not content:
        return {"ok": False, "error": "Missing required argument: content"}

    category = str(args.get("category", "general") or "general").strip()
    raw_tags = args.get("tags")
    if isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    elif isinstance(raw_tags, str) and raw_tags.strip():
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    else:
        tags = []
    pinned = bool(args.get("pinned", False))

    item = await _maybe_await(
        ctx.memory_store.add_memory(
            content=content,
            category=category,
            tags=tags,
            pinned=pinned,
            source="agent",
        )
    )
    await ctx.emit_event("memory", {"action": "saved", "memory": item})
    return {"ok": True, "memory": item}


async def _handle_memory_search(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store is not configured."}

    query = str(args.get("query", "") or "").strip()
    if not query:
        return {"ok": False, "error": "Missing required argument: query"}

    category = args.get("category")
    category_str = str(category).strip() if category else None
    limit = max(1, min(int(args.get("limit", 8) or 8), 50))

    sig = inspect.signature(ctx.memory_store.search_memory)
    kwargs: dict[str, Any] = {"query": query, "limit": limit}
    if "category" in sig.parameters and category_str:
        kwargs["category"] = category_str

    items = await _maybe_await(ctx.memory_store.search_memory(**kwargs))
    memories = list(items or [])
    return {
        "ok": True,
        "query": query,
        "memories": memories,
        "count": len(memories),
    }


async def _handle_memory_list(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store is not configured."}

    category = args.get("category")
    category_str = str(category).strip() if category else None
    pinned_only = bool(args.get("pinned_only", False))
    limit = max(1, min(int(args.get("limit", 50) or 50), 200))

    sig = inspect.signature(ctx.memory_store.list_memories)
    kwargs: dict[str, Any] = {}
    if "category" in sig.parameters:
        kwargs["category"] = category_str
    if "pinned_only" in sig.parameters:
        kwargs["pinned_only"] = pinned_only
    if "limit" in sig.parameters:
        kwargs["limit"] = limit

    items = await _maybe_await(ctx.memory_store.list_memories(**kwargs))
    memories = list(items or [])
    return {
        "ok": True,
        "memories": memories,
        "count": len(memories),
    }


async def _handle_memory_delete(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.memory_store is None:
        return {"ok": False, "error": "Memory store is not configured."}

    mem_id = args.get("memory_id")
    if mem_id is None:
        mem_id = args.get("id")
    if mem_id is None or str(mem_id).strip() == "":
        return {"ok": False, "error": "Missing required argument: memory_id"}

    deleted = await _maybe_await(ctx.memory_store.delete_memory(mem_id))
    deleted_bool = bool(deleted)
    if deleted_bool:
        await ctx.emit_event("memory", {"action": "deleted", "id": mem_id})
    return {
        "ok": deleted_bool,
        "id": mem_id,
        "deleted": deleted_bool,
        **({} if deleted_bool else {"error": f"Memory '{mem_id}' not found."}),
    }


def register_memory_tools(registry: ToolRegistry) -> None:
    """Register persistent long-term memory vault tools."""
    specs = [
        ToolSpec(
            name="memory_save",
            description=(
                "Save an important fact, preference, decision, or project note into the "
                "persistent long-term Memory Vault."
            ),
            category="memory",
            parameters={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Concise fact or note to remember.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Category label (e.g. 'preference', 'project', 'fact', 'general').",
                        "default": "general",
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of searchable tags.",
                    },
                    "pinned": {
                        "type": "boolean",
                        "description": "Pin this memory so it is included in every conversation turn.",
                        "default": False,
                    },
                },
                "required": ["content"],
            },
            handler=_handle_memory_save,
        ),
        ToolSpec(
            name="memory_search",
            description="Search the persistent long-term Memory Vault using full-text search.",
            category="memory",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords or phrase.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category filter.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of memories to return (default 8).",
                        "default": 8,
                    },
                },
                "required": ["query"],
            },
            handler=_handle_memory_search,
            read_only=True,
        ),
        ToolSpec(
            name="memory_list",
            description="List stored memories from the persistent Memory Vault.",
            category="memory",
            parameters={
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Optional category filter.",
                    },
                    "pinned_only": {
                        "type": "boolean",
                        "description": "Return only pinned memories (default false).",
                        "default": False,
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of memories to return (default 50).",
                        "default": 50,
                    },
                },
            },
            handler=_handle_memory_list,
            read_only=True,
        ),
        ToolSpec(
            name="memory_delete",
            description="Delete a memory entry by its ID from the persistent Memory Vault.",
            category="memory",
            parameters={
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "string",
                        "description": "ID of the memory entry to remove.",
                    },
                },
                "required": ["memory_id"],
            },
            handler=_handle_memory_delete,
        ),
    ]
    for spec in specs:
        registry.register(spec)
