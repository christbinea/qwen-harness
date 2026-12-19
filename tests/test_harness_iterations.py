"""Tests for Iteration 1, 2, and 3 Qwen Harness upgrades."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.hooks import HookManager
from backend.server import create_app
from backend.tools.registry import ToolContext, ToolSpec
from backend.workflows import WorkflowManager
from tests.mock_colab_bridge import MockColabServer


@pytest.fixture
def iter_env(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "sample.py").write_text("x = 1\n", encoding="utf-8")

    app = create_app(
        config_path=data_dir / "config.json",
        db_path=data_dir / "harness.db",
        mcp_config_path=data_dir / "mcp.json",
        workspace_root=ws_dir,
        connect_mcp_on_startup=False,
        enable_scheduler=False,
    )
    with TestClient(app) as client:
        yield client, app, ws_dir, data_dir


async def test_hooks_pretool_block_and_posttool_and_api(iter_env):
    client, app, _ws_dir, _data_dir = iter_env
    hook_mgr: HookManager = app.state.hook_manager

    # Templates endpoint
    tpl_res = client.get("/api/hooks/templates")
    assert tpl_res.status_code == 200
    assert len(tpl_res.json()["templates"]) >= 2

    # Save a PreToolUse hook that blocks `rm -rf` and a PostToolUse hook that logs
    hooks_payload = [
        {
            "id": "h-block",
            "name": "Block rm -rf",
            "event": "PreToolUse",
            "matcher": "^run_command$",
            "command": (
                "python -c \"import os,json,sys; p=json.loads(os.environ['HARNESS_HOOK_PAYLOAD']); "
                "sys.exit(1) if 'rm -rf' in str((p.get('arguments') or {}).get('command','')) else sys.exit(0)\""
            ),
            "enabled": True,
            "timeout": 30,
        },
        {
            "id": "h-post",
            "name": "Post echo",
            "event": "PostToolUse",
            "matcher": "*",
            "command": "python -c \"import os; print('POST:' + os.environ.get('HARNESS_TOOL_NAME',''))\"",
            "enabled": True,
            "timeout": 30,
        },
    ]
    put_res = client.put("/api/hooks", json={"hooks": hooks_payload})
    assert put_res.status_code == 200
    assert len(client.get("/api/hooks").json()["hooks"]) == 2

    blocked = await hook_mgr.run_hooks(
        "PreToolUse",
        tool_name="run_command",
        arguments={"command": "rm -rf /"},
        session_id="s1",
    )
    assert blocked["blocked"] is True, blocked

    allowed = await hook_mgr.run_hooks(
        "PreToolUse",
        tool_name="run_command",
        arguments={"command": "echo hi"},
        session_id="s1",
    )
    assert allowed["blocked"] is False, allowed

    post = await hook_mgr.run_hooks(
        "PostToolUse",
        tool_name="read_file",
        arguments={"path": "sample.py"},
        result={"ok": True},
        session_id="s1",
    )
    assert post["blocked"] is False
    assert "POST:read_file" in post["outputs"][0]["stdout"]


def test_terminal_stream_sse_and_session_allowlist(iter_env):
    client, app, _ws_dir, _data_dir = iter_env

    # Streaming terminal SSE
    with client.stream(
        "POST",
        "/api/terminal/stream",
        json={"command": "python -c \"print('STREAM_LINE_1'); print('STREAM_LINE_2')\""},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: start" in body
    assert "event: stdout" in body
    assert "STREAM_LINE_1" in body
    assert "event: done" in body

    # Session allow-list approval tracking on orchestrator
    orch = app.state.orchestrator
    assert "run_command" not in orch._session_approved_tools.get("sess-allow", set())
    from backend.agent import _PendingApproval, _SessionRunState

    run_state = _SessionRunState()
    pending = _PendingApproval(approval_id="ap-1")
    run_state.approvals["ap-1"] = pending
    run_state.pending_tool_names["ap-1"] = "run_command"
    run_state.current_approval_id = "ap-1"
    orch._active_runs["sess-allow"] = run_state

    ok = orch.resolve_approval("sess-allow", approved=True, approval_id="ap-1", approve_for_session=True)
    assert ok is True
    assert "run_command" in orch._session_approved_tools["sess-allow"]
    orch._active_runs.pop("sess-allow", None)


async def test_parallel_readonly_tools_concurrency(iter_env):
    _client, app, _ws_dir, _data_dir = iter_env
    registry = app.state.tool_registry

    async def slow_read(args: dict[str, Any], _ctx: Any) -> dict[str, Any]:
        await asyncio.sleep(0.15)
        return {"ok": True, "val": args.get("id")}

    registry.register(
        ToolSpec(
            name="slow_ro_probe",
            description="Test parallel read-only execution",
            category="filesystem",
            parameters={"type": "object", "properties": {"id": {"type": "string"}}},
            handler=slow_read,
            read_only=True,
        )
    )
    ctx = ToolContext(workspace_root=app.state.workspace_manager.root)
    t0 = time.perf_counter()
    results = await asyncio.gather(
        registry.execute("slow_ro_probe", {"id": "a"}, ctx),
        registry.execute("slow_ro_probe", {"id": "b"}, ctx),
        registry.execute("slow_ro_probe", {"id": "c"}, ctx),
    )
    elapsed = time.perf_counter() - t0
    assert [r["val"] for r in results] == ["a", "b", "c"]
    assert elapsed < 0.35


def test_workflows_builtins_crud_and_render(iter_env):
    client, app, _ws_dir, _data_dir = iter_env
    wf_mgr: WorkflowManager = app.state.workflow_manager

    # Built-ins present
    wfs = client.get("/api/workflows").json()["workflows"]
    names = {w["name"] for w in wfs}
    assert {"review", "test", "refactor", "explain"}.issubset(names)

    # Create custom workflow
    c_res = client.post(
        "/api/workflows",
        json={
            "name": "sec-check",
            "description": "Audit target module",
            "mode": "plan",
            "content": "Inspect {{arg}} for injection and traversal bugs.",
        },
    )
    assert c_res.status_code == 200
    rendered = wf_mgr.render_workflow("sec-check", "backend/server.py")
    assert rendered is not None
    prompt_txt, mode = rendered
    assert "backend/server.py" in prompt_txt
    assert mode == "plan"

    # Delete custom workflow
    d_res = client.delete("/api/workflows/sec-check")
    assert d_res.status_code == 200


async def test_automations_crud_run_now_pinning_and_diagnostics(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)

    with MockColabServer(token="auto-tok", scenario="ui_demo") as bridge:
        app = create_app(
            config_path=data_dir / "config.json",
            db_path=data_dir / "harness.db",
            mcp_config_path=data_dir / "mcp.json",
            workspace_root=ws_dir,
            connect_mcp_on_startup=False,
            enable_scheduler=False,
        )
        with TestClient(app) as client:
            client.put(
                "/api/config",
                json={"colab_base_url": bridge.base_url, "colab_api_key": "auto-tok"},
            )

            # Create & run automation
            a_res = client.post(
                "/api/automations",
                json={
                    "name": "Daily Audit",
                    "prompt": "Summarize workspace health.",
                    "interval_minutes": 120,
                    "harness_mode": "ask",
                },
            )
            assert a_res.status_code == 200
            aid = a_res.json()["id"]

            run_res = client.post(f"/api/automations/{aid}/run")
            assert run_res.status_code == 200
            assert run_res.json()["ok"] is True

            runs = client.get(f"/api/automations/{aid}/runs").json()["runs"]
            assert len(runs) == 1
            assert runs[0]["status"] == "done"

            # Tools list_automations & create_automation
            ctx = ToolContext(workspace_root=ws_dir, memory_store=app.state.memory_store)
            t_list = await app.state.tool_registry.execute("list_automations", {}, ctx)
            assert t_list["ok"] is True and t_list["count"] == 1
            t_create = await app.state.tool_registry.execute(
                "create_automation",
                {"name": "Tool Auto", "prompt": "Check logs", "interval_minutes": 30},
                ctx,
            )
            assert t_create["ok"] is True

            # Session pinning sorts pinned first
            s1 = client.post("/api/sessions", json={"title": "Older Thread"}).json()["id"]
            s2 = client.post("/api/sessions", json={"title": "Newer Thread"}).json()["id"]
            pin_res = client.patch(f"/api/sessions/{s1}", json={"pinned": True})
            assert pin_res.status_code == 200
            assert pin_res.json()["pinned"] is True
            sess_list = client.get("/api/sessions").json()["sessions"]
            assert sess_list[0]["id"] == s1

            # Diagnostics endpoint
            diag = client.get("/api/diagnostics")
            assert diag.status_code == 200
            dj = diag.json()
            assert dj["counts"]["automations"] == 2
            assert dj["counts"]["workflows"] >= 4
            assert dj["colab_latency_ms"] is not None


def test_remote_access_token_and_github_pages_cors(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    ws_dir = tmp_path / "workspace"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "note.txt").write_text("hello remote", encoding="utf-8")

    app = create_app(
        config_path=data_dir / "config.json",
        db_path=data_dir / "harness.db",
        mcp_config_path=data_dir / "mcp.json",
        workspace_root=ws_dir,
        connect_mcp_on_startup=False,
        enable_scheduler=False,
        access_token="secret-remote-token",
    )
    with TestClient(app) as client:
        # Unauthenticated rejected
        assert client.get("/api/sessions").status_code == 401
        assert client.get("/api/files/raw", params={"path": "note.txt"}).status_code == 401

        # Bearer header accepted
        ok_hdr = client.get("/api/sessions", headers={"Authorization": "Bearer secret-remote-token"})
        assert ok_hdr.status_code == 200

        # Query token accepted (for <img>, <iframe>, export links)
        ok_qs = client.get("/api/files/raw", params={"path": "note.txt", "token": "secret-remote-token"})
        assert ok_qs.status_code == 200
        assert ok_qs.text == "hello remote"

        # CORS preflight allowed from *.github.io
        preflight = client.options(
            "/api/sessions",
            headers={
                "Origin": "https://example-user.github.io",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://example-user.github.io"
