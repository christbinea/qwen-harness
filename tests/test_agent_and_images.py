"""End-to-end tests of the full FastAPI harness server against a live Mock Colab GPU Bridge.

Verifies:
- Colab Bearer auth enforcement and graceful offline degradation
- GPU status & mode switching (/api/gpu/status, /api/gpu/mode)
- Multi-step agent loop via SSE:
  - OpenAI structured delta.tool_calls -> write_file + memory_save -> generate_image -> final streamed answer
  - Qwen XML <tool_call> fallback + <think> tag parsing
  - Human-in-the-loop approval gate (approval_required -> POST /api/sessions/{id}/approve -> run_command)
- Image Studio endpoints: POST /api/images/generate, POST /api/images/edit (JSON & multipart), GET /api/images
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image

from backend.server import create_app
from tests.mock_colab_bridge import MockColabServer


class _LiveHarnessServer:
    """Run the real FastAPI harness app on an ephemeral local TCP port for live SSE tests."""

    def __init__(self, app: Any) -> None:
        self.app = app
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = int(sock.getsockname()[1])
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_LiveHarnessServer":
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.time() + 10.0
        while not self._server.started and time.time() < deadline:
            time.sleep(0.05)
        if not self._server.started:
            raise RuntimeError("Live harness server failed to start")
        return self

    def __exit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    cur_data_lines: list[str] = []
    for line in raw_text.splitlines():
        if line == "":
            if cur_data_lines:
                raw_data = "\n".join(cur_data_lines)
                try:
                    payload = json.loads(raw_data)
                except json.JSONDecodeError:
                    payload = {"raw": raw_data}
                events.append((cur_event, payload))
            cur_event = "message"
            cur_data_lines = []
        elif line.startswith("event:"):
            cur_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            cur_data_lines.append(line.split(":", 1)[1].strip())
    if cur_data_lines:
        raw_data = "\n".join(cur_data_lines)
        try:
            payload = json.loads(raw_data)
        except json.JSONDecodeError:
            payload = {"raw": raw_data}
        events.append((cur_event, payload))
    return events


async def _collect_sse_stream(
    client: httpx.AsyncClient,
    url: str,
    json_body: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    async with client.stream("POST", url, json=json_body) as resp:
        assert resp.status_code == 200, await resp.aread()
        raw = (await resp.aread()).decode("utf-8")
    return _parse_sse_events(raw)


def _make_harness_app(tmp_path: Path):
    return create_app(
        config_path=tmp_path / "config.json",
        db_path=tmp_path / "harness.db",
        mcp_config_path=tmp_path / "mcp_servers.json",
        workspace_root=tmp_path / "workspace",
        connect_mcp_on_startup=False,
    )


async def test_graceful_offline_degradation_and_gpu_link(tmp_path: Path) -> None:
    app = _make_harness_app(tmp_path)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://harness.test") as client:
        # Before Colab is configured, /api/gpu/status MUST degrade cleanly (200, connected=False)
        offline = await client.get("/api/gpu/status")
        assert offline.status_code == 200
        off_data = offline.json()
        assert off_data.get("connected") is False or off_data.get("ok") is False

        with MockColabServer(token="secret-gpu-token", scenario="plain") as bridge:
            # Wrong token fails auth cleanly without crashing harness
            bad_cfg = await client.put(
                "/api/config",
                json={"colab_base_url": bridge.base_url, "colab_api_key": "wrong-token"},
            )
            assert bad_cfg.status_code == 200
            bad_status = await client.get("/api/gpu/status")
            assert bad_status.status_code == 200
            assert bad_status.json().get("ok") is False

            # Valid token connects and allows mode switching
            good_cfg = await client.put(
                "/api/config",
                json={"colab_base_url": bridge.base_url, "colab_api_key": "secret-gpu-token"},
            )
            assert good_cfg.status_code == 200

            status_resp = await client.get("/api/gpu/status")
            assert status_resp.status_code == 200
            s = status_resp.json()
            assert s["ok"] is True
            assert s["gpu_name"] == "NVIDIA L4"
            assert s["active_mode"] == "llm"

            mode_resp = await client.post("/api/gpu/mode", json={"mode": "image"})
            assert mode_resp.status_code == 200
            assert mode_resp.json()["active_mode"] == "image"

            mode_back = await client.post("/api/gpu/mode", json={"mode": "llm"})
            assert mode_back.status_code == 200
            assert mode_back.json()["active_mode"] == "llm"


async def test_end_to_end_multi_step_agent_loop_openai_and_xml(tmp_path: Path) -> None:
    app = _make_harness_app(tmp_path)
    ws_root = tmp_path / "workspace"

    with MockColabServer(token="agent-secret", scenario="multi_step_openai") as bridge:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
            await client.put(
                "/api/config",
                json={
                    "colab_base_url": bridge.base_url,
                    "colab_api_key": "agent-secret",
                    "enable_thinking": True,
                },
            )

            # 1. Multi-step OpenAI tool_calls loop: write_file + memory_save -> generate_image -> final streamed text
            sess = (await client.post("/api/sessions", json={"title": "E2E Loop"})).json()
            sid = sess["id"]

            events = await _collect_sse_stream(
                client,
                f"/api/sessions/{sid}/chat",
                {"message": "[SCENARIO:MULTI_STEP] Write report, save memory, and render studio compass."},
            )
            ev_names = [name for name, _ in events]
            assert "thinking" in ev_names
            assert "tool_call" in ev_names
            assert "tool_result" in ev_names
            assert "image" in ev_names
            assert "token" in ev_names
            assert "done" in ev_names

            called_tools = [p["name"] for n, p in events if n == "tool_call"]
            assert called_tools == ["write_file", "memory_save", "generate_image"]

            tool_results = {p["name"]: p for n, p in events if n == "tool_result"}
            assert tool_results["write_file"]["ok"] is True
            assert tool_results["memory_save"]["ok"] is True
            assert tool_results["generate_image"]["ok"] is True

            # Verify side effects on disk, Memory Vault, Image Gallery, and Session persistence
            assert (ws_root / "notes" / "summary.md").is_file()
            assert "All subsystems active" in (ws_root / "notes" / "summary.md").read_text(encoding="utf-8")

            mems = (await client.get("/api/memory", params={"q": "4173"})).json()["memories"]
            assert len(mems) >= 1
            assert mems[0]["pinned"] is True

            gallery = (await client.get("/api/images")).json()["images"]
            assert len(gallery) >= 1
            img_raw = await client.get(gallery[0]["url"])
            assert img_raw.status_code == 200
            with Image.open(io.BytesIO(img_raw.content)) as im:
                assert im.format == "PNG"
                assert im.size == (256, 256)

            saved_sess = (await client.get(f"/api/sessions/{sid}")).json()
            assert len(saved_sess["messages"]) == 2
            assert "Completed multi-step workflow" in saved_sess["messages"][1]["content"]
            assert len(saved_sess["messages"][1]["tool_calls"]) == 3
            assert len(saved_sess["messages"][1]["images"]) >= 1

            # 2. Qwen XML <tool_call> + <think> fallback parser
            sess_xml = (await client.post("/api/sessions", json={"title": "XML Fallback"})).json()
            xml_events = await _collect_sse_stream(
                client,
                f"/api/sessions/{sess_xml['id']}/chat",
                {"message": "[SCENARIO:XML_FALLBACK] List the files in workspace."},
            )
            xml_names = [n for n, _ in xml_events]
            assert "thinking" in xml_names
            assert "tool_call" in xml_names
            assert "tool_result" in xml_names
            assert "done" in xml_names
            assert any(p["name"] == "list_dir" for n, p in xml_events if n == "tool_call")
            done_payload = [p for n, p in xml_events if n == "done"][-1]
            assert "XML tool call succeeded" in done_payload["content"]


async def test_shell_approval_gate_live_approve_flow(tmp_path: Path) -> None:
    app = _make_harness_app(tmp_path)

    with MockColabServer(token="approve-secret", scenario="shell_approval") as bridge, _LiveHarnessServer(app) as harness:
        async with httpx.AsyncClient(base_url=harness.base_url, timeout=30.0) as client:
            await client.put(
                "/api/config",
                json={
                    "colab_base_url": bridge.base_url,
                    "colab_api_key": "approve-secret",
                    "auto_approve_shell": False,
                },
            )
            sess = (await client.post("/api/sessions", json={"title": "Approval Gate"})).json()
            sid = sess["id"]

            collected: list[tuple[str, dict[str, Any]]] = []
            approved_sent = False

            async with client.stream(
                "POST",
                f"/api/sessions/{sid}/chat",
                json={"message": "[SCENARIO:SHELL_APPROVAL] Run a shell command."},
            ) as resp:
                assert resp.status_code == 200
                cur_event = "message"
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        cur_event = line.split(":", 1)[1].strip()
                    elif line.startswith("data:"):
                        payload = json.loads(line.split(":", 1)[1].strip())
                        collected.append((cur_event, payload))
                        if cur_event == "approval_required" and not approved_sent:
                            approved_sent = True
                            ap_resp = await client.post(
                                f"/api/sessions/{sid}/approve",
                                json={"approval_id": payload["approval_id"], "approved": True},
                            )
                            assert ap_resp.status_code == 200

            assert approved_sent is True, "Expected approval_required SSE event for run_command"
            tool_res = [p for n, p in collected if n == "tool_result" and p["name"] == "run_command"]
            assert len(tool_res) == 1
            assert tool_res[0]["ok"] is True
            assert "HARNESS_SHELL_OK" in tool_res[0]["result"]["stdout"]
            done_evs = [p for n, p in collected if n == "done"]
            assert done_evs and "HARNESS_SHELL_OK" in done_evs[-1]["content"]


async def test_image_studio_generate_and_edit_endpoints(tmp_path: Path) -> None:
    app = _make_harness_app(tmp_path)

    with MockColabServer(token="img-secret", scenario="plain") as bridge:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
            await client.put(
                "/api/config",
                json={"colab_base_url": bridge.base_url, "colab_api_key": "img-secret"},
            )

            # 1. Text-to-Image generation
            gen_resp = await client.post(
                "/api/images/generate",
                json={
                    "prompt": "Minimalist brushed aluminum desk lamp on oak table",
                    "negative_prompt": "blurry, watermark",
                    "width": 384,
                    "height": 256,
                    "steps": 4,
                    "turbo": True,
                    "seed": 2026,
                },
            )
            assert gen_resp.status_code == 200, gen_resp.text
            gen = gen_resp.json()
            assert gen["mode"] == "generate"
            assert gen["width"] == 384
            assert gen["height"] == 256
            assert gen["seed"] == 2026

            raw_gen = await client.get(gen["url"])
            assert raw_gen.status_code == 200
            with Image.open(io.BytesIO(raw_gen.content)) as im:
                assert im.format == "PNG"
                assert im.size == (384, 256)

            # 2. Image-to-Image edit via workspace image_path (JSON)
            edit_json_resp = await client.post(
                "/api/images/edit",
                json={
                    "prompt": "Shift lighting to late afternoon amber shadows",
                    "image_path": gen["path"],
                    "steps": 4,
                    "turbo": True,
                    "seed": 3030,
                },
            )
            assert edit_json_resp.status_code == 200, edit_json_resp.text
            edited = edit_json_resp.json()
            assert edited["mode"] == "edit"
            assert edited["source_path"] == gen["path"]
            assert edited["seed"] == 3030

            raw_edit = await client.get(edited["url"])
            assert raw_edit.status_code == 200
            assert raw_edit.content != raw_gen.content
            with Image.open(io.BytesIO(raw_edit.content)) as im:
                assert im.format == "PNG"

            # 3. Image-to-Image edit via multipart upload
            edit_mp_resp = await client.post(
                "/api/images/edit",
                data={"prompt": "Add slate architectural grid overlay", "steps": "4", "turbo": "true"},
                files={"file": ("source.png", raw_gen.content, "image/png")},
            )
            assert edit_mp_resp.status_code == 200, edit_mp_resp.text
            assert edit_mp_resp.json()["mode"] == "edit"

            # 4. GET /api/images returns all 3 workspace gallery images
            gallery = (await client.get("/api/images")).json()["images"]
            assert len(gallery) == 3


async def test_colab_client_async_image_jobs_and_404_fallback() -> None:
    """Verify ColabClient async /v1/images/jobs submit+poll (generate, edit, transient 502, error)
    and transparent fallback to sync endpoints when /v1/images/jobs returns 404.
    """
    from backend.colab_client import ColabBridgeError, ColabClient
    from tests.mock_colab_bridge import _edit_test_png, _render_test_png

    # --- 1. Async jobs bridge (queued -> running -> transient 502 -> done, plus edit & error) ---
    async_app = FastAPI()
    token = "async-job-secret"
    jobs: dict[str, dict[str, Any]] = {}
    poll_counts: dict[str, int] = {}
    job_counter = {"n": 0}

    def _auth(authorization: str | None) -> None:
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")

    @async_app.post("/v1/images/jobs")
    async def submit_job(request: Request, authorization: str | None = Header(default=None)):
        _auth(authorization)
        body = await request.json()
        job_counter["n"] += 1
        jid = f"job_{job_counter['n']}"
        jobs[jid] = {"body": body, "kind": body.get("kind", "generate")}
        poll_counts[jid] = 0
        return JSONResponse(status_code=202, content={"job_id": jid, "status": "queued", "stage": "queued"})

    @async_app.get("/v1/images/jobs/{job_id}")
    async def get_job(job_id: str, authorization: str | None = Header(default=None)):
        _auth(authorization)
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Unknown job")
        poll_counts[job_id] += 1
        n = poll_counts[job_id]
        entry = jobs[job_id]
        body = entry["body"]

        if "FAIL_WORKER" in str(body.get("prompt", "")):
            return {"job_id": job_id, "status": "error", "stage": "error", "error": "Image worker OOM cleanly isolated"}

        if n == 1:
            return {"job_id": job_id, "status": "running", "stage": "loading_model"}
        if n == 2:
            # Simulate a transient Cloudflare 502 blip during cold load — client must retry cleanly
            return JSONResponse(status_code=502, content={"detail": "Transient upstream gateway hiccup"})

        if entry["kind"] == "edit":
            png_bytes, w, h = _edit_test_png(body["image_b64"], body.get("width"), body.get("height"), int(body.get("seed") or 88))
            seed = int(body.get("seed") or 88)
        else:
            w = int(body.get("width") or 256)
            h = int(body.get("height") or 256)
            seed = int(body.get("seed") or 77)
            png_bytes = _render_test_png(w, h, seed)

        return {
            "job_id": job_id,
            "status": "done",
            "stage": "done",
            "result": {
                "created": 1700000000,
                "data": [
                    {
                        "b64_json": base64.b64encode(png_bytes).decode("ascii"),
                        "seed": seed,
                        "width": w,
                        "height": h,
                        "elapsed_s": 0.25,
                    }
                ],
            },
        }

    with _LiveHarnessServer(async_app) as async_srv:
        client = ColabClient(
            base_url=async_srv.base_url,
            api_key=token,
            job_poll_interval=0.05,
            job_timeout_s=10.0,
        )

        # Generate via async jobs (queued -> running -> 502 blip -> done)
        gen = await client.generate_image(prompt="Async studio lamp", width=256, height=256, seed=901)
        assert gen["width"] == 256
        assert gen["seed"] == 901
        with Image.open(io.BytesIO(base64.b64decode(gen["b64_json"]))) as im:
            assert im.format == "PNG"
            assert im.size == (256, 256)

        # Edit via async jobs
        edited = await client.edit_image(prompt="Make it dusk", image_b64=gen["b64_json"], seed=902)
        assert edited["seed"] == 902
        assert edited["b64_json"] != gen["b64_json"]

        # Worker error propagates cleanly as ColabBridgeError
        with pytest.raises(ColabBridgeError, match="Image worker OOM cleanly isolated"):
            await client.generate_image(prompt="FAIL_WORKER test", width=256, height=256)

    # --- 2. Legacy bridge without /v1/images/jobs (returns 404 -> falls back to sync) ---
    with MockColabServer(token="legacy-secret", scenario="plain") as legacy_bridge:
        legacy_client = ColabClient(
            base_url=legacy_bridge.base_url,
            api_key="legacy-secret",
            job_poll_interval=0.05,
        )
        gen_fb = await legacy_client.generate_image(prompt="Legacy fallback render", width=256, height=256, seed=123)
        assert gen_fb["seed"] == 123
        assert any(r["path"] == "/v1/images/generations" for r in legacy_bridge.state.requests_log)

        edit_fb = await legacy_client.edit_image(prompt="Legacy edit", image_b64=gen_fb["b64_json"], seed=124)
        assert edit_fb["seed"] == 124
        assert any(r["path"] == "/v1/images/edits" for r in legacy_bridge.state.requests_log)


async def test_proactive_context_compaction_on_long_tool_history(tmp_path: Path) -> None:
    """Verify estimate_request_tokens + proactive context compaction on a long tool-heavy history."""
    from backend.agent import compact_messages_to_budget, estimate_request_tokens
    from backend.tools import build_default_registry

    registry = build_default_registry()
    tools_schema = registry.openai_tools()

    # Build a synthetic long tool-heavy history (>12K tokens)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful local coding agent."},
    ]
    for i in range(12):
        messages.append(
            {
                "role": "user",
                "content": f"Turn {i}: update `src/module_{i}.py` and inspect https://example.com/docs/{i} " + ("detail " * 80),
            }
        )
        messages.append(
            {
                "role": "assistant",
                "content": f"Checked src/module_{i}.py and wrote output.",
                "tool_calls": [
                    {
                        "id": f"tc_{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/module_{i}.py"})},
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": f"tc_{i}",
                "name": "read_file",
                "content": json.dumps({"ok": True, "path": f"src/module_{i}.py", "content": ("x = 1\n" * 400)}),
            }
        )
    messages.append({"role": "user", "content": "Final question: summarize all updated modules."})

    before_tokens = estimate_request_tokens(messages, tools_schema)
    assert before_tokens > 10000

    budget = 6000
    compacted, changed = compact_messages_to_budget(messages, tools_schema, budget)
    after_tokens = estimate_request_tokens(compacted, tools_schema)
    assert changed is True
    assert after_tokens <= budget
    assert compacted[0]["role"] == "system"
    assert compacted[-1]["content"] == "Final question: summarize all updated modules."
    joined = "\n".join(str(m.get("content") or "") for m in compacted)
    assert "Compacted earlier project context" in joined

    # Also verify live proactive compaction inside AgentOrchestrator when bridge reports llm_ctx_size=8192
    app = _make_harness_app(tmp_path)
    seen_requests: list[dict[str, Any]] = []
    ctx_app = FastAPI()
    token = "proactive-ctx-secret"

    @ctx_app.get("/api/gpu/status")
    async def gpu_status(authorization: str | None = Header(default=None)):
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        return {
            "ok": True,
            "gpu_name": "Tesla T4",
            "vram_used_mb": 9800,
            "vram_total_mb": 15360,
            "gpu_util": 12,
            "active_mode": "llm",
            "llm_model": "Qwen4-35B-A3B",
            "image_model": "Qwen-Image-2.1",
            "llm_ready": True,
            "image_ready": False,
            "llm_ctx_size": 8192,
        }

    @ctx_app.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        seen_requests.append(body)
        return JSONResponse(
            {
                "id": "chatcmpl-compact-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen4-35b-a3b-uncensored",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Proactive compaction succeeded."}, "finish_reason": "stop"}],
            }
        )

    with _LiveHarnessServer(ctx_app) as bridge_srv:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
            await client.put(
                "/api/config",
                json={"colab_base_url": bridge_srv.base_url, "colab_api_key": token, "max_tokens": 1024},
            )
            # Confirm /api/gpu/status preserves llm_ctx_size
            st = (await client.get("/api/gpu/status")).json()
            assert st["llm_ctx_size"] == 8192

            sess = (await client.post("/api/sessions", json={"title": "Long Horizon"})).json()
            sid = sess["id"]
            # Seed a large prior conversation in SQLite (>8192 tokens)
            for i in range(10):
                app.state.memory_store.add_message(
                    sid, "user", f"Step {i}: edit `app/feature_{i}.py` " + ("context_block " * 150)
                )
                app.state.memory_store.add_message(
                    sid, "assistant", f"Completed `app/feature_{i}.py` " + ("analysis_output " * 150)
                )

            events = await _collect_sse_stream(
                client,
                f"/api/sessions/{sid}/chat",
                {"message": "Give a short final status.", "use_tools": True, "use_memory": False},
            )
            assert any(
                n == "status" and "compact" in str(p.get("stage", "") + " " + p.get("message", "")).lower()
                for n, p in events
            ), f"Expected compacting status SSE event, got: {events}"
            assert not any(n == "error" for n, _ in events)
            assert any(n == "done" and "Proactive compaction succeeded" in p.get("content", "") for n, p in events)
            assert len(seen_requests) == 1
            sent_tokens = estimate_request_tokens(seen_requests[0]["messages"], seen_requests[0].get("tools"))
            assert sent_tokens < 8192


async def test_reactive_context_compaction_and_transparent_retry_on_8192_error(tmp_path: Path) -> None:
    """Verify reactive auto-compaction + transparent retry when Colab returns HTTP 400:
    'request (8266 tokens) exceeds the available context size (8192 tokens), try increasing it'.
    """
    app = _make_harness_app(tmp_path)
    attempts: list[dict[str, Any]] = []
    reactive_app = FastAPI()
    token = "reactive-ctx-secret"

    @reactive_app.get("/api/gpu/status")
    async def gpu_status(authorization: str | None = Header(default=None)):
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        # Report a larger ctx_size initially so proactive compaction does not fire on attempt 1
        return {
            "ok": True,
            "gpu_name": "Tesla T4",
            "vram_used_mb": 9500,
            "vram_total_mb": 15360,
            "gpu_util": 10,
            "active_mode": "llm",
            "llm_model": "Qwen4-35B-A3B",
            "image_model": "Qwen-Image-2.1",
            "llm_ready": True,
            "image_ready": False,
            "llm_ctx_size": 32768,
        }

    @reactive_app.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        attempts.append(body)
        if len(attempts) == 1:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "request (8266 tokens) exceeds the available context size (8192 tokens), try increasing it",
                        "type": "exceed_context_size_error",
                    }
                },
            )
        return JSONResponse(
            {
                "id": "chatcmpl-reactive-ok",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen4-35b-a3b-uncensored",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Recovered cleanly after reactive 8192 compaction."},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    with _LiveHarnessServer(reactive_app) as bridge_srv:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
            await client.put(
                "/api/config",
                json={"colab_base_url": bridge_srv.base_url, "colab_api_key": token, "max_tokens": 2048},
            )
            sess = (await client.post("/api/sessions", json={"title": "Reactive Retry"})).json()
            sid = sess["id"]
            # Seed moderate history (~6K tokens: under 32768 proactive budget, over 8192 reactive limit)
            for i in range(6):
                app.state.memory_store.add_message(
                    sid, "user", f"Note {i}: check `backend/file_{i}.py` " + ("history_text " * 140)
                )
                app.state.memory_store.add_message(
                    sid, "assistant", f"Reviewed `backend/file_{i}.py` " + ("summary_text " * 140)
                )

            events = await _collect_sse_stream(
                client,
                f"/api/sessions/{sid}/chat",
                {"message": "Proceed with next step.", "use_tools": True, "use_memory": False},
            )

            assert len(attempts) == 2, f"Expected 1 initial call + 1 compacted retry, got {len(attempts)}"
            size_1 = len(json.dumps(attempts[0]["messages"]))
            size_2 = len(json.dumps(attempts[1]["messages"]))
            assert size_2 < size_1, f"Retry payload should be compacted ({size_2} < {size_1})"
            assert any(
                n == "status" and "compact" in str(p.get("stage", "") + " " + p.get("message", "")).lower()
                for n, p in events
            )
            assert not any(n == "error" for n, _ in events), f"Unexpected error SSE events: {events}"
            done_evs = [p for n, p in events if n == "done"]
            assert done_evs and "Recovered cleanly after reactive 8192 compaction" in done_evs[-1]["content"]


@pytest.mark.asyncio
async def test_long_horizon_over_12_steps_length_continue_and_65k_ctx(tmp_path: Path):
    """Verify >12 tool steps, finish_reason='length' auto-continue, 65K ctx pickup, and >16K max_tokens."""
    app = _make_harness_app(tmp_path)
    token = "long-horizon-token"

    mock_bridge = FastAPI()
    call_count = 0
    seen_max_tokens: list[int] = []

    @mock_bridge.get("/api/gpu/status")
    async def gpu_status(authorization: str | None = Header(default=None)):
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        return {
            "ok": True,
            "gpu_name": "NVIDIA L4",
            "vram_used_mb": 16000,
            "vram_total_mb": 23034,
            "gpu_util": 35,
            "active_mode": "llm",
            "llm_model": "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf",
            "image_model": "Qwen-Image-2.1",
            "llm_ready": True,
            "image_ready": False,
            "llm_ctx_size": 65536,
        }

    @mock_bridge.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
        nonlocal call_count
        if authorization != f"Bearer {token}":
            raise HTTPException(status_code=401, detail="Unauthorized")
        body = await request.json()
        seen_max_tokens.append(int(body.get("max_tokens", 0)))
        call_count += 1
        # First 14 steps: issue list_dir tool calls (> old MAX_AGENT_STEPS=12)
        if call_count <= 14:
            return JSONResponse(
                {
                    "id": f"chatcmpl-step-{call_count}",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "qwen4-35b-a3b-uncensored",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": f"call_step_{call_count}",
                                        "type": "function",
                                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                }
            )
        # Step 15: truncated reply with finish_reason="length"
        if call_count == 15:
            return JSONResponse(
                {
                    "id": "chatcmpl-trunc",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "qwen4-35b-a3b-uncensored",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Part one of long answer "},
                            "finish_reason": "length",
                        }
                    ],
                }
            )
        # Step 16: seamless continuation finishes
        return JSONResponse(
            {
                "id": "chatcmpl-cont",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "qwen4-35b-a3b-uncensored",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "and part two completed seamlessly."},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    with _LiveHarnessServer(mock_bridge) as bridge_srv:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://harness.test", timeout=30.0) as client:
            # Verify max_tokens > 16K (e.g. 32768) and max_agent_steps accepted
            cfg_resp = await client.put(
                "/api/config",
                json={
                    "colab_base_url": bridge_srv.base_url,
                    "colab_api_key": token,
                    "max_tokens": 32768,
                    "max_agent_steps": 50,
                },
            )
            assert cfg_resp.status_code == 200
            assert cfg_resp.json()["max_tokens"] == 32768
            assert cfg_resp.json()["max_agent_steps"] == 50

            # Verify live 65536 ctx passes through /api/gpu/status
            gpu_resp = await client.get("/api/gpu/status")
            assert gpu_resp.status_code == 200
            assert gpu_resp.json()["llm_ctx_size"] == 65536

            sess = (await client.post("/api/sessions", json={"title": "Long Horizon"})).json()
            events = await _collect_sse_stream(
                client,
                f"/api/sessions/{sess['id']}/chat",
                {
                    "message": "Run a long multi-step workflow.",
                    "use_tools": True,
                    "use_memory": False,
                    "max_tokens": 32768,
                    "max_agent_steps": 50,
                },
            )

            assert call_count == 16, f"Expected 14 tool steps + 1 length + 1 continuation, got {call_count}"
            assert all(mt == 32768 for mt in seen_max_tokens), f"Unexpected max_tokens sent: {seen_max_tokens}"
            assert any(n == "status" and p.get("stage") == "continuing" for n, p in events)
            done_evs = [p for n, p in events if n == "done"]
            assert done_evs
            assert "Part one of long answer" in done_evs[-1]["content"]
            assert "and part two completed seamlessly." in done_evs[-1]["content"]
            assert done_evs[-1].get("reason") == "complete"



