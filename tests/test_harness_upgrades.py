"""Comprehensive tests for all upgraded Qwen Harness features.

Covers:
- Live session plan persistence (`update_plan`, GET/PUT `/api/sessions/{id}/plan`)
- Automatic turn checkpoints and `POST /api/checkpoints/{id}/restore`
- Plan/Ask mode read-only tool enforcement in `ToolRegistry`
- New filesystem tools (`glob_files`, `multi_edit_file`, `move_file`)
- Git tools (`git_status`, `git_diff`, `git_log`) & `/api/workspace/git`
- Skills & workspace rules (`AGENTS.md`, `read_skill`, `/api/skills`, `/api/workspace/rules`)
- Thread fork, message truncation, manual compaction, and Markdown export
- Workspace mkdir, text search, terminal exec, memory export/import, and image prompt enhance
- Read-only `delegate_subagent`
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.checkpoints import CheckpointManager
from backend.memory import MemoryStore
from backend.server import create_app
from backend.skills import SkillManager
from backend.tools import build_default_registry
from backend.tools.registry import ToolContext
from tests.mock_colab_bridge import MockColabServer


@pytest.fixture
def upgraded_env(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    # Initialize a real git repo in workspace for git tool tests
    subprocess.run(["git", "init"], cwd=str(ws_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(ws_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(ws_dir), check=True, capture_output=True)
    (ws_dir / "README.md").write_text("# Demo Repo\nLine 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=str(ws_dir), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "initial commit"], cwd=str(ws_dir), check=True, capture_output=True)

    app = create_app(
        config_path=data_dir / "config.json",
        db_path=data_dir / "harness.db",
        mcp_config_path=data_dir / "mcp.json",
        workspace_root=ws_dir,
        connect_mcp_on_startup=False,
    )
    with TestClient(app) as client:
        yield client, app, ws_dir, data_dir


def test_session_fork_truncate_export_and_plan(upgraded_env):
    client, app, _ws_dir, _data_dir = upgraded_env

    res = client.post("/api/sessions", json={"title": "Upgrade Test"})
    assert res.status_code == 200
    sid = res.json()["id"]

    memory: MemoryStore = app.state.memory_store
    m1 = memory.add_message(sid, "user", "First question")
    m2 = memory.add_message(sid, "assistant", "First answer")
    m3 = memory.add_message(sid, "user", "Second question")
    memory.add_message(sid, "assistant", "Second answer")

    # Plan PUT / GET
    plan_res = client.put(
        f"/api/sessions/{sid}/plan",
        json={
            "goal": "Ship upgrades",
            "steps": [
                {"id": "1", "title": "Build backend", "status": "done"},
                {"id": "2", "title": "Verify UI", "status": "in_progress"},
            ],
        },
    )
    assert plan_res.status_code == 200
    fetched_plan = client.get(f"/api/sessions/{sid}/plan").json()
    assert fetched_plan["goal"] == "Ship upgrades"
    assert len(fetched_plan["steps"]) == 2

    # Fork up to m2
    fork_res = client.post(f"/api/sessions/{sid}/fork", json={"up_to_message_id": m2["id"]})
    assert fork_res.status_code == 200
    forked_id = fork_res.json()["id"]
    forked_detail = client.get(f"/api/sessions/{forked_id}").json()
    assert len(forked_detail["messages"]) == 2
    assert forked_detail["messages"][1]["content"] == "First answer"

    # Export Markdown
    exp_res = client.get(f"/api/sessions/{sid}/export")
    assert exp_res.status_code == 200
    assert "# Upgrade Test" in exp_res.text
    assert "Second answer" in exp_res.text

    # Truncate from m3
    del_res = client.delete(f"/api/sessions/{sid}/messages/{m3['id']}")
    assert del_res.status_code == 200
    after_trunc = client.get(f"/api/sessions/{sid}").json()
    assert [m["id"] for m in after_trunc["messages"]] == [m1["id"], m2["id"]]


def test_checkpoints_and_restore(upgraded_env):
    client, app, ws_dir, _data_dir = upgraded_env
    cp_mgr: CheckpointManager = app.state.checkpoint_manager

    sid = client.post("/api/sessions", json={"title": "Checkpoint Thread"}).json()["id"]
    target = ws_dir / "notes.txt"
    target.write_text("original content\n", encoding="utf-8")

    # Simulate a turn mutating notes.txt and creating temp.txt
    raw_changes = [
        {
            "path": "notes.txt",
            "action": "modified",
            "existed": True,
            "before_bytes": b"original content\n",
            "after_bytes": b"edited content\n",
        },
        {
            "path": "temp.txt",
            "action": "created",
            "existed": False,
            "before_bytes": None,
            "after_bytes": b"new file\n",
        },
    ]
    target.write_text("edited content\n", encoding="utf-8")
    (ws_dir / "temp.txt").write_text("new file\n", encoding="utf-8")

    cp = cp_mgr.commit_turn_checkpoint(
        session_id=sid,
        message_id="msg-cp-1",
        label="Edit notes & add temp",
        raw_changes=raw_changes,
    )
    assert cp is not None

    overview = client.get("/api/changes").json()
    assert any(c["id"] == cp["id"] for c in overview["checkpoints"])

    # Restore checkpoint
    restore_res = client.post(f"/api/checkpoints/{cp['id']}/restore")
    assert restore_res.status_code == 200
    assert target.read_text(encoding="utf-8") == "original content\n"
    assert not (ws_dir / "temp.txt").exists()


def test_workspace_rules_skills_mkdir_search_terminal_and_memory_io(upgraded_env):
    client, _app, ws_dir, _data_dir = upgraded_env

    # Rules (AGENTS.md)
    put_rules = client.put("/api/workspace/rules", json={"content": "# Rules\nAlways write tests.\n"})
    assert put_rules.status_code == 200
    assert (ws_dir / "AGENTS.md").exists()
    assert "Always write tests." in client.get("/api/workspace/rules").json()["content"]

    # Skills CRUD
    sk_res = client.post(
        "/api/skills",
        json={"name": "audit-api", "description": "Audit FastAPI routes", "content": "Check status codes."},
    )
    assert sk_res.status_code == 200
    skills = client.get("/api/skills").json()["skills"]
    assert any(s["name"] == "audit-api" for s in skills)
    assert client.delete("/api/skills/audit-api").status_code == 200

    # Mkdir & text search
    assert client.post("/api/files/mkdir", json={"path": "src/nested"}).status_code == 200
    (ws_dir / "src" / "nested" / "app.py").write_text("def greet():\n    return 'hello_qwen_harness'\n", encoding="utf-8")
    search_res = client.get("/api/files/search", params={"q": "hello_qwen_harness"}).json()
    assert len(search_res["matches"]) == 1
    assert search_res["matches"][0]["path"] == "src/nested/app.py"

    # Terminal exec
    term_http = client.post("/api/terminal/exec", json={"command": "python -c \"print(40+2)\""})
    assert term_http.status_code == 200, term_http.text
    term_res = term_http.json()
    assert term_res["exit_code"] == 0
    assert "42" in term_res["stdout"]

    # Memory export & import
    m_imp = client.post(
        "/api/memory/import",
        json={"memories": [{"content": "User prefers sharp green-black-bone UI", "category": "preference", "pinned": True}]},
    )
    assert m_imp.status_code == 200
    assert m_imp.json()["added"] == 1
    exported = client.get("/api/memory/export").json()
    assert any("green-black-bone" in item["content"] for item in exported["memories"])


async def test_tools_plan_mode_readonly_and_new_tools(upgraded_env):
    client, app, ws_dir, _data_dir = upgraded_env
    registry = build_default_registry()
    memory: MemoryStore = app.state.memory_store
    skills: SkillManager = app.state.skill_manager

    sid = client.post("/api/sessions", json={"title": "Tool Test Thread"}).json()["id"]

    ctx_agent = ToolContext(
        workspace_root=ws_dir,
        memory_store=memory,
        session_id=sid,
        harness_mode="agent",
        skill_manager=skills,
        checkpoint_collector=[],
    )
    (ws_dir / "alpha.txt").write_text("foo\nbar\nbaz\n", encoding="utf-8")

    # glob_files
    g_res = await registry.execute("glob_files", {"pattern": "**/*.txt"}, ctx_agent)
    assert g_res["ok"] is True
    assert "alpha.txt" in g_res["matches"]

    # multi_edit_file
    me_res = await registry.execute(
        "multi_edit_file",
        {
            "path": "alpha.txt",
            "edits": [
                {"target": "foo", "replacement": "FOO"},
                {"target": "baz", "replacement": "BAZ"},
            ],
        },
        ctx_agent,
    )
    assert me_res["ok"] is True
    assert (ws_dir / "alpha.txt").read_text(encoding="utf-8") == "FOO\nbar\nBAZ\n"

    # move_file
    mv_res = await registry.execute("move_file", {"source": "alpha.txt", "destination": "beta.txt"}, ctx_agent)
    assert mv_res["ok"] is True
    assert (ws_dir / "beta.txt").exists() and not (ws_dir / "alpha.txt").exists()

    # git_status, git_log, git_diff
    gs = await registry.execute("git_status", {}, ctx_agent)
    assert gs["ok"] is True
    assert gs["branch"] != ""
    gl = await registry.execute("git_log", {"limit": 5}, ctx_agent)
    assert gl["ok"] is True
    assert any("initial commit" in c for c in gl["commits"])
    gd = await registry.execute("git_diff", {}, ctx_agent)
    assert gd["ok"] is True

    # read_skill & delegate_subagent
    skills.create_skill("demo-skill", "Demo", "Do X")
    emitted: list[tuple[str, dict[str, Any]]] = []

    async def fake_runner(role: str, task: str, workspace_root: Path) -> dict[str, Any]:
        return {"ok": True, "summary": f"[{role}] Checked: {task}"}

    ctx_plan = ToolContext(
        workspace_root=ws_dir,
        memory_store=memory,
        session_id=sid,
        harness_mode="plan",
        skill_manager=skills,
        subagent_runner=fake_runner,
        emit=lambda name, data: emitted.append((name, data)),
    )

    rs = await registry.execute("read_skill", {"name": "demo-skill"}, ctx_plan)
    assert rs["ok"] is True
    assert "Do X" in rs["content"]

    sub_res = await registry.execute("delegate_subagent", {"task": "Inspect README"}, ctx_plan)
    assert sub_res["ok"] is True
    assert "Checked: Inspect README" in sub_res["summary"]

    # Plan mode blocks write_file
    blocked = await registry.execute("write_file", {"path": "hack.txt", "content": "nope"}, ctx_plan)
    assert blocked["ok"] is False
    assert "blocked in plan mode" in blocked["error"].lower()

    # update_plan works in Plan mode
    up_res = await registry.execute(
        "update_plan",
        {"goal": "Plan only", "steps": [{"title": "Inspect", "status": "in_progress"}]},
        ctx_plan,
    )
    assert up_res["ok"] is True
    assert any(ev[0] == "plan" for ev in emitted)

    # Personas endpoint
    personas = client.get("/api/personas").json()["personas"]
    assert "engineer" in personas and "default" in personas


def test_compact_and_enhance_prompt_with_mock_colab(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    with MockColabServer(token="test-tok", scenario="ui_demo") as bridge:
        app = create_app(
            config_path=data_dir / "config.json",
            db_path=data_dir / "harness.db",
            mcp_config_path=data_dir / "mcp.json",
            workspace_root=ws_dir,
            connect_mcp_on_startup=False,
        )
        with TestClient(app) as client:
            cfg_res = client.put(
                "/api/config",
                json={"colab_base_url": bridge.base_url, "colab_api_key": "test-tok"},
            )
            assert cfg_res.status_code == 200

            sid = client.post("/api/sessions", json={"title": "Compact Thread"}).json()["id"]
            memory: MemoryStore = app.state.memory_store
            for i in range(6):
                memory.add_message(sid, "user" if i % 2 == 0 else "assistant", f"Turn message {i}")

            comp_res = client.post(f"/api/sessions/{sid}/compact")
            assert comp_res.status_code == 200
            assert comp_res.json()["ok"] is True

            enh_res = client.post("/api/images/enhance-prompt", json={"prompt": "a red teapot"})
            assert enh_res.status_code == 200
            enh_json = enh_res.json()
            assert enh_json["ok"] is True
            assert bool(enh_json["prompt"].strip())
