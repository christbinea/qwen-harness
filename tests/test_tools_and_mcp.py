"""End-to-end tests for backend/tools/: filesystem, shell + approval gate,
web_fetch, Playwright browser tools, and real stdio MCP client integration.
"""

from __future__ import annotations

import functools
import http.server
import io
import json
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.tools import BrowserManager, MCPManager, ToolContext, build_default_registry

MOCK_MCP_SERVER_PATH = Path(__file__).resolve().parent / "mock_mcp_server.py"


class _LocalTestWebServer:
    """Tiny local HTTP server serving a test HTML page for web_fetch and Playwright tests."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self._httpd: socketserver.TCPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def __enter__(self) -> "_LocalTestWebServer":
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(self.root_dir))

        class _QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, directory=str(self_outer.root_dir), **kwargs)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self_outer = self
        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), _QuietHandler)
        port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


async def test_filesystem_tools_and_scaffold_and_traversal_block(tmp_path: Path) -> None:
    ws = tmp_path / "ws_fs"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("DO NOT READ", encoding="utf-8")

    registry = build_default_registry(auto_approve_shell=False)
    ctx = ToolContext(workspace_root=ws)

    # write_file + read_file + edit_file + search_files + list_dir + delete_file
    w_res = await registry.execute(
        "write_file",
        {"path": "docs/notes.txt", "content": "line 1: alpha\nline 2: bravo\nline 3: charlie\n"},
        ctx,
    )
    assert w_res["ok"] is True
    assert w_res["path"] == "docs/notes.txt"

    r_res = await registry.execute("read_file", {"path": "docs/notes.txt", "start_line": 2, "end_line": 3}, ctx)
    assert r_res["ok"] is True
    assert "bravo" in r_res["content"]
    assert "alpha" not in r_res["content"]

    e_res = await registry.execute(
        "edit_file",
        {"path": "docs/notes.txt", "target": "bravo", "replacement": "BRV_UPDATED"},
        ctx,
    )
    assert e_res["ok"] is True
    assert "BRV_UPDATED" in e_res.get("diff", "")

    s_res = await registry.execute("search_files", {"query": "BRV_UPDATED"}, ctx)
    assert s_res["ok"] is True
    assert s_res["total_matches"] == 1
    assert s_res["matches"][0]["path"] == "docs/notes.txt"

    ls_res = await registry.execute("list_dir", {"path": "docs"}, ctx)
    assert ls_res["ok"] is True
    assert any(ent["name"] == "notes.txt" for ent in ls_res["entries"])

    # Website scaffold
    scaf = await registry.execute(
        "create_website_scaffold",
        {"folder": "landing", "title": "Drafting Bench", "description": "Clean preview site."},
        ctx,
    )
    assert scaf["ok"] is True
    assert scaf["preview_url"] == "/preview/landing/index.html"
    assert (ws / "landing" / "index.html").is_file()
    assert (ws / "landing" / "styles.css").is_file()
    assert (ws / "landing" / "app.js").is_file()

    # Traversal attempts MUST return ok=False without crashing
    for tool_name, bad_args in [
        ("read_file", {"path": "../outside.txt"}),
        ("write_file", {"path": "../pwn.txt", "content": "nope"}),
        ("list_dir", {"path": ".."}),
        ("delete_file", {"path": "../outside.txt"}),
    ]:
        bad_res = await registry.execute(tool_name, bad_args, ctx)
        assert bad_res["ok"] is False, f"{tool_name} should reject {bad_args}"

    # Delete file inside workspace
    d_res = await registry.execute("delete_file", {"path": "docs/notes.txt"}, ctx)
    assert d_res["ok"] is True
    assert not (ws / "docs" / "notes.txt").exists()


async def test_shell_tool_and_approval_gate(tmp_path: Path) -> None:
    ws = tmp_path / "ws_shell"
    ws.mkdir()

    registry = build_default_registry(auto_approve_shell=False)
    assert registry.needs_approval("run_command") is True

    # 1. No approval callback -> denied fail-closed
    ctx_none = ToolContext(workspace_root=ws)
    res_none = await registry.execute("run_command", {"command": "Write-Output 'SHOULD_NOT_RUN'"}, ctx_none)
    assert res_none["ok"] is False
    assert res_none.get("denied") is True

    # 2. Approval callback returns False -> denied
    seen_calls: list[tuple[str, dict[str, Any]]] = []

    async def deny_cb(name: str, args: dict[str, Any]) -> bool:
        seen_calls.append((name, args))
        return False

    ctx_deny = ToolContext(workspace_root=ws, request_approval=deny_cb)
    res_deny = await registry.execute("run_command", {"command": "Write-Output 'DENIED_RUN'"}, ctx_deny)
    assert res_deny["ok"] is False
    assert res_deny.get("denied") is True
    assert seen_calls and seen_calls[0][0] == "run_command"

    # 3. Approval callback returns True -> executes cleanly inside workspace
    async def allow_cb(name: str, args: dict[str, Any]) -> bool:
        return True

    ctx_allow = ToolContext(workspace_root=ws, request_approval=allow_cb)
    res_ok = await registry.execute("run_command", {"command": "Write-Output 'SHELL_GATE_PASSED'"}, ctx_allow)
    assert res_ok["ok"] is True
    assert res_ok["exit_code"] == 0
    assert "SHELL_GATE_PASSED" in res_ok["stdout"]

    # 4. Path traversal on cwd is blocked
    res_bad_cwd = await registry.execute("run_command", {"command": "Write-Output hi", "cwd": ".."}, ctx_allow)
    assert res_bad_cwd["ok"] is False


async def test_web_fetch_and_ssrf_block(tmp_path: Path) -> None:
    site_dir = tmp_path / "local_web"
    site_dir.mkdir()
    (site_dir / "article.html").write_text(
        """<!doctype html>
        <html lang="en">
        <head><title>Harness Specimen</title><script>var secret = 1;</script></head>
        <body>
          <h1>Architectural Notes</h1>
          <p>Clean markdown extraction removes scripts and styles.</p>
          <ul><li>First point</li><li>Second point</li></ul>
        </body>
        </html>""",
        encoding="utf-8",
    )

    registry = build_default_registry()
    ctx = ToolContext(workspace_root=tmp_path)

    with _LocalTestWebServer(site_dir) as srv:
        res = await registry.execute("web_fetch", {"url": f"{srv.base_url}/article.html"}, ctx)
        assert res["ok"] is True
        assert res["title"] == "Harness Specimen"
        assert "Architectural Notes" in res["content"]
        assert "First point" in res["content"]
        assert "var secret" not in res["content"]

    # Blocked cloud metadata IP / non-HTTP schemes
    for bad_url in ("http://169.254.169.254/latest/meta-data/", "file:///C:/Windows/win.ini"):
        blocked = await registry.execute("web_fetch", {"url": bad_url}, ctx)
        assert blocked["ok"] is False


async def test_playwright_browser_tools_end_to_end(tmp_path: Path) -> None:
    ws = tmp_path / "ws_browser"
    ws.mkdir()
    site_dir = tmp_path / "site_browser"
    site_dir.mkdir()
    (site_dir / "index.html").write_text(
        """<!doctype html>
        <html lang="en">
        <head><meta charset="utf-8"><title>Browser Tool Target</title></head>
        <body>
          <h1>Interactive Test Page</h1>
          <input id="name-input" type="text" placeholder="Project name" />
          <button id="apply-btn" type="button">Apply Label</button>
          <p id="output">Idle</p>
          <script>
            document.getElementById('apply-btn').addEventListener('click', () => {
              const v = document.getElementById('name-input').value || 'Empty';
              document.getElementById('output').textContent = 'Applied: ' + v;
            });
          </script>
        </body>
        </html>""",
        encoding="utf-8",
    )

    registry = build_default_registry(auto_approve_browser=True)
    browser_mgr = BrowserManager(ws)
    emitted: list[tuple[str, dict[str, Any]]] = []

    async def on_emit(ev: str, data: dict[str, Any]) -> None:
        emitted.append((ev, data))

    ctx = ToolContext(
        workspace_root=ws,
        browser_manager=browser_mgr,
        emit=on_emit,
        auto_approve_browser=True,
    )

    try:
        with _LocalTestWebServer(site_dir) as srv:
            nav = await registry.execute("browser_navigate", {"url": f"{srv.base_url}/index.html"}, ctx)
            assert nav["ok"] is True, nav
            assert nav["title"] == "Browser Tool Target"
            assert "Interactive Test Page" in nav["text"]
            assert any(el["tag"] == "button" for el in nav["elements"])

            latest_png = ws / ".harness" / "browser" / "latest.png"
            assert latest_png.is_file()
            with Image.open(latest_png) as im:
                assert im.format == "PNG"
                assert im.width > 100 and im.height > 100

            typed = await registry.execute(
                "browser_type",
                {"selector": "#name-input", "text": "QwenWorkbench", "submit": False},
                ctx,
            )
            assert typed["ok"] is True, typed

            clicked = await registry.execute("browser_click", {"selector_or_text": "Apply Label"}, ctx)
            assert clicked["ok"] is True, clicked
            assert "Applied: QwenWorkbench" in clicked["text"]

            ev_js = await registry.execute(
                "browser_eval",
                {"script": "document.getElementById('output').textContent"},
                ctx,
            )
            assert ev_js["ok"] is True
            assert ev_js["result"] == "Applied: QwenWorkbench"

            shot = await registry.execute("browser_screenshot", {"full_page": False}, ctx)
            assert shot["ok"] is True
            assert (ws / shot["screenshot_path"]).is_file()

            state = browser_mgr.get_state()
            assert state["active"] is True
            assert state["title"] == "Browser Tool Target"
            assert ".harness/browser/latest.png" in state["screenshot_url"]
    finally:
        await browser_mgr.close()


async def test_real_stdio_mcp_manager_discovery_call_and_import(tmp_path: Path) -> None:
    """Spawn tests/mock_mcp_server.py over real stdio MCP and verify tool discovery + execution."""
    ws = tmp_path / "ws_mcp"
    ws.mkdir()
    mcp_cfg_path = tmp_path / "mcp_servers.json"

    registry = build_default_registry()
    mgr = MCPManager(registry=registry, config_path=mcp_cfg_path, connect_timeout=20.0)
    ctx = ToolContext(workspace_root=ws)

    try:
        # 1. Upsert & connect real local stdio MCP server
        summary = await mgr.upsert_server(
            "local_demo",
            {
                "command": sys.executable,
                "args": [str(MOCK_MCP_SERVER_PATH)],
                "enabled": True,
            },
            connect=True,
        )
        assert summary["status"] == "connected", summary
        assert summary["tool_count"] == 2
        assert "mcp__local_demo__echo_upper" in summary["tools"]
        assert "mcp__local_demo__add_numbers" in summary["tools"]

        # Verify OpenAI tool schemas include MCP tools
        openai_names = {t["function"]["name"] for t in registry.openai_tools()}
        assert "mcp__local_demo__echo_upper" in openai_names
        assert "mcp__local_demo__add_numbers" in openai_names

        # 2. Execute both discovered MCP tools end-to-end
        res_upper = await registry.execute(
            "mcp__local_demo__echo_upper",
            {"text": "dual model harness"},
            ctx,
        )
        assert res_upper["ok"] is True, res_upper
        parsed_upper = json.loads(res_upper["content"])
        assert parsed_upper == {"upper": "DUAL MODEL HARNESS", "length": 18}

        res_add = await registry.execute(
            "mcp__local_demo__add_numbers",
            {"a": 19.5, "b": 23.0},
            ctx,
        )
        assert res_add["ok"] is True, res_add
        parsed_add = json.loads(res_add["content"])
        assert parsed_add == {"sum": 42.5}

        # 3. Reconnect keeps tools healthy
        reconn = await mgr.reconnect_server("local_demo")
        assert reconn["status"] == "connected"
        assert reconn["tool_count"] == 2

        # 4. Import from synthetic Antigravity mcp_config.json (active + disabled server)
        agy_cfg = tmp_path / "antigravity_mcp_config.json"
        agy_cfg.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "imported_stdio": {
                            "command": sys.executable,
                            "args": [str(MOCK_MCP_SERVER_PATH)],
                        },
                        "disabled_srv": {
                            "command": "nonexistent-binary-xyz",
                            "disabled": True,
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        imp = await mgr.import_from_antigravity(path=agy_cfg, connect=True)
        assert imp["ok"] is True
        assert "imported_stdio" in imp["imported"]
        assert any(s["name"] == "disabled_srv" for s in imp["skipped"])
        assert registry.get("mcp__imported_stdio__echo_upper") is not None

        # 5. Delete server cleanly disconnects and unregisters tools
        assert await mgr.delete_server("local_demo") is True
        assert registry.get("mcp__local_demo__echo_upper") is None
    finally:
        await mgr.close_all()


async def test_mcp_http_api_partial_toggle_and_tool_policy(tmp_path: Path) -> None:
    """Verify POST/PUT/DELETE /api/mcp/servers and PATCH /api/tools/{name} via FastAPI."""
    import httpx
    from backend.server import create_app

    app = create_app(
        config_path=tmp_path / "config.json",
        db_path=tmp_path / "harness.db",
        mcp_config_path=tmp_path / "mcp_servers.json",
        workspace_root=tmp_path / "ws_mcp_http",
        connect_mcp_on_startup=False,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
        try:
            create_r = await client.post(
                "/api/mcp/servers",
                json={
                    "name": "http_stdio_srv",
                    "command": sys.executable,
                    "args": [str(MOCK_MCP_SERVER_PATH)],
                    "enabled": True,
                },
            )
            assert create_r.status_code == 200, create_r.text
            assert create_r.json()["status"] == "connected"

            # Partial update toggling enabled=False MUST preserve command/args from config
            toggle_r = await client.put(
                "/api/mcp/servers/http_stdio_srv",
                json={"enabled": False},
            )
            assert toggle_r.status_code == 200, toggle_r.text
            assert toggle_r.json()["enabled"] is False
            assert toggle_r.json()["status"] == "disconnected"

            # Re-enable
            reenable_r = await client.put(
                "/api/mcp/servers/http_stdio_srv",
                json={"enabled": True},
            )
            assert reenable_r.status_code == 200, reenable_r.text
            assert reenable_r.json()["status"] == "connected"

            # PATCH /api/tools/{name} toggles enabled & require_approval
            patch_tool = await client.patch(
                "/api/tools/mcp__http_stdio_srv__echo_upper",
                json={"enabled": True, "require_approval": True},
            )
            assert patch_tool.status_code == 200, patch_tool.text
            assert patch_tool.json()["require_approval"] is True

            # Clean delete
            del_r = await client.delete("/api/mcp/servers/http_stdio_srv")
            assert del_r.status_code == 200
        finally:
            await app.state.mcp_manager.close_all()
            app.state.memory_store.close()

