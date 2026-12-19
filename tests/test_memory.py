"""Tests for backend/memory.py: SQLite FTS5 Memory Vault + session/message persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.memory import MemoryStore


@pytest.fixture()
def store(tmp_path: Path):
    mem = MemoryStore(db_path=tmp_path / "test_harness.db")
    yield mem
    mem.close()


def test_memory_add_get_list_pin_update_delete(store: MemoryStore) -> None:
    m1 = store.add_memory(
        "Primary Colab GPU target is NVIDIA L4 with 24GB VRAM.",
        category="hardware",
        tags=["colab", "gpu", "l4"],
        pinned=True,
        source="user",
    )
    m2 = store.add_memory(
        "Use port 4173 for local Qwen harness server and 18080 for llama.cpp.",
        category="networking",
        tags=["ports", "server"],
        pinned=False,
        source="agent",
    )

    assert m1["id"] != m2["id"]
    assert m1["pinned"] is True
    assert m1["tags"] == ["colab", "gpu", "l4"]

    fetched = store.get_memory(m1["id"])
    assert fetched is not None
    assert fetched["content"] == m1["content"]

    all_mems = store.list_memories()
    assert len(all_mems) == 2
    # Pinned memory should be ordered first
    assert all_mems[0]["id"] == m1["id"]

    pinned_only = store.list_memories(pinned_only=True)
    assert [m["id"] for m in pinned_only] == [m1["id"]]

    hw_only = store.list_memories(category="hardware")
    assert [m["id"] for m in hw_only] == [m1["id"]]

    # Update content, tags, pin state and confirm FTS stays synchronized
    updated = store.update_memory(
        m2["id"],
        content="Local harness listens on 127.0.0.1:4173 with live website preview.",
        category="architecture",
        tags=["fastapi", "preview"],
        pinned=True,
    )
    assert updated is not None
    assert updated["pinned"] is True
    assert updated["category"] == "architecture"
    assert updated["tags"] == ["fastapi", "preview"]

    # Search for new term succeeds, old term no longer matches m2
    found_new = store.search_memory("website preview")
    assert any(m["id"] == m2["id"] for m in found_new)

    found_old = store.search_memory("18080")
    assert all(m["id"] != m2["id"] for m in found_old)

    # Delete removes from both memories and FTS5
    assert store.delete_memory(m2["id"]) is True
    assert store.delete_memory(m2["id"]) is False
    assert store.get_memory(m2["id"]) is None
    assert all(m["id"] != m2["id"] for m in store.search_memory("website preview"))


def test_memory_fts5_search_and_pinned_relevant(store: MemoryStore) -> None:
    pinned = store.add_memory("Always keep UI palette neutral with zero violet.", category="design", pinned=True)
    rel_1 = store.add_memory("Qwen-Image-2.1 supports 4-step turbo LoRA generation.", category="models", tags=["image", "turbo"])
    rel_2 = store.add_memory("Playwright Chromium captures live screenshots into .harness/browser.", category="tools", tags=["browser"])

    # Empty content rejected
    with pytest.raises(ValueError):
        store.add_memory("   ")

    # FTS5 stem/prefix search
    hits = store.search_memory("turb")
    assert any(h["id"] == rel_1["id"] for h in hits)

    # Category-scoped search
    scoped = store.search_memory("browser", category="tools")
    assert [h["id"] for h in scoped] == [rel_2["id"]]
    assert store.search_memory("browser", category="models") == []

    # Punctuation-heavy query shouldn't crash FTS5
    safe_hits = store.search_memory('What about "turbo-LoRA" (Qwen-Image)?!')
    assert any(h["id"] == rel_1["id"] for h in safe_hits)

    # get_pinned_and_relevant returns pinned first, then relevant matches without duplicates
    context_mems = store.get_pinned_and_relevant("Playwright screenshots", limit=3)
    ids = [m["id"] for m in context_mems]
    assert ids[0] == pinned["id"]
    assert rel_2["id"] in ids
    assert len(ids) == len(set(ids))


def test_sessions_and_messages_persistence_and_cascade(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"
    store = MemoryStore(db_path=db_file)
    try:
        sess = store.create_session(title="Build Harness", workspace_path="C:/work/demo")
        sid = sess["id"]

        user_msg = store.add_message(
            sid,
            "user",
            "Create an index.html preview page.",
            attachments=[{"path": "brief.md", "mime_type": "text/markdown"}],
        )
        asst_msg = store.add_message(
            sid,
            "assistant",
            "Created the preview page.",
            thinking="Planning layout and styles.",
            tool_calls=[{"id": "call_1", "name": "write_file", "arguments": {"path": "index.html"}}],
            tool_results=[{"id": "call_1", "name": "write_file", "ok": True}],
            images=[{"path": ".harness/images/gen_1.png", "url": "/api/files/raw?path=.harness/images/gen_1.png"}],
        )
        assert user_msg["session_id"] == sid
        assert asst_msg["thinking"] == "Planning layout and styles."

        renamed = store.update_session(sid, title="Harness Preview Thread")
        assert renamed is not None
        assert renamed["title"] == "Harness Preview Thread"
    finally:
        store.close()

    # Re-open SQLite DB from disk to verify true persistence across restarts
    reopened = MemoryStore(db_path=db_file)
    try:
        sessions = reopened.list_sessions()
        assert len(sessions) == 1
        assert sessions[0]["title"] == "Harness Preview Thread"
        assert sessions[0]["message_count"] == 2

        full = reopened.get_session(sid, include_messages=True)
        assert full is not None
        assert len(full["messages"]) == 2
        assert full["messages"][0]["attachments"][0]["path"] == "brief.md"
        assert full["messages"][1]["tool_calls"][0]["name"] == "write_file"
        assert full["messages"][1]["images"][0]["path"] == ".harness/images/gen_1.png"

        # Limit returns latest N messages in chronological order
        latest_one = reopened.get_messages(sid, limit=1)
        assert len(latest_one) == 1
        assert latest_one[0]["role"] == "assistant"

        # Deleting session cascades messages cleanly
        assert reopened.delete_session(sid) is True
        assert reopened.get_session(sid) is None
        assert reopened.get_messages(sid) == []
    finally:
        reopened.close()
