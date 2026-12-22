"""Local mock Colab GPU Bridge implementing the exact Colab Bridge contract.

Supports:
- Bearer token auth via hmac.compare_digest (401/403 without valid token)
- GET /api/gpu/status
- POST /api/gpu/mode
- GET /v1/models
- POST /v1/chat/completions (OpenAI SSE streaming + tool calls + Qwen XML fallback)
- POST /v1/images/generations (valid Pillow-rendered PNG b64_json)
- POST /v1/images/edits (validates input image_b64 and returns edited PNG b64_json)

Usable both embedded in pytest (via MockColabServer context manager) and standalone:
    uv run python tests/mock_colab_bridge.py --port 18099 --token test-token
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import io
import json
import socket
import struct
import threading
import time
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image, ImageDraw


def _make_test_glb(seed: int = 1) -> bytes:
    """Create a tiny valid glTF 2.0 binary (.glb) containing a single triangle."""
    # 3 float32 positions (x, y, z) -> 36 bytes
    s = 0.5 + (int(seed) % 5) * 0.05
    pos = struct.pack(
        "<9f",
        -s, 0.0, 0.0,
        s, 0.0, 0.0,
        0.0, s * 1.4, 0.0,
    )
    bin_chunk = pos + (b"\x00" * ((4 - len(pos) % 4) % 4))
    gltf = {
        "asset": {"version": "2.0", "generator": "mock-trellis2"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0},
                        "mode": 4,
                    }
                ]
            }
        ],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": len(pos),
                "target": 34962,
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [-s, 0.0, 0.0],
                "max": [s, s * 1.4, 0.0],
            }
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - len(json_bytes) % 4) % 4
    json_chunk = json_bytes + (b" " * json_pad)

    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    c0 = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    c1 = struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
    return header + c0 + c1


def _render_test_png(width: int, height: int, seed: int, accent_shift: int = 0) -> bytes:
    """Create a crisp deterministic PNG image for T2I / I2I tests."""
    w = max(64, min(int(width or 512), 1024))
    h = max(64, min(int(height or 512), 1024))
    digest = hashlib.sha256(f"{seed}:{accent_shift}".encode()).digest()
    bg = (244 - (digest[0] % 18), 241 - (digest[1] % 16), 234 - (digest[2] % 16))
    ink = (26, 28, 30)
    accent = (
        180 + ((digest[3] + accent_shift) % 55),
        74 + (digest[4] % 45),
        42 + (digest[5] % 35),
    )

    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    margin = max(12, min(w, h) // 10)
    draw.rectangle([margin, margin, w - margin, h - margin], outline=ink, width=max(2, w // 128))
    cx, cy = w // 2, h // 2
    radius = min(w, h) // 4
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=accent, outline=ink, width=2)
    draw.line([margin, cy, w - margin, cy], fill=ink, width=2)
    draw.line([cx, margin, cx, h - margin], fill=ink, width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _edit_test_png(image_b64: str, width: int | None, height: int | None, seed: int) -> tuple[bytes, int, int]:
    """Decode an input image (raw b64 or data URL) and return a modified valid PNG."""
    raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 and image_b64.startswith("data:") else image_b64
    raw_bytes = base64.b64decode(raw_b64)
    src = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    target_w = max(64, min(int(width or src.width), 1024))
    target_h = max(64, min(int(height or src.height), 1024))
    if (src.width, src.height) != (target_w, target_h):
        src = src.resize((target_w, target_h))

    draw = ImageDraw.Draw(src)
    band = max(14, target_h // 10)
    draw.rectangle([0, 0, target_w, band], fill=(28, 78, 92))
    draw.rectangle([band // 2, target_h - band, target_w - band // 2, target_h - 4], fill=(198, 92, 48))

    buf = io.BytesIO()
    src.save(buf, format="PNG")
    return buf.getvalue(), target_w, target_h


class MockColabBridgeState:
    def __init__(self, token: str = "test-colab-secret", scenario: str = "ui_demo") -> None:
        self.token = token
        self.scenario = scenario
        self.active_mode = "llm"
        self.gpu_name = "NVIDIA L4"
        self.vram_total_mb = 23034
        self.vram_used_mb = 14820
        self.gpu_util = 22
        self.llm_model = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF (AD-IQ3_S)"
        self.image_model = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized (NF4-bnb + 4-step Turbo)"
        self.model_3d = "microsoft/TRELLIS.2-4B"
        self.trellis_installed = True
        self.jobs_3d: dict[str, dict[str, Any]] = {}
        self.requests_log: list[dict[str, Any]] = []


def _extract_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                return "\n".join(parts)
    return ""


def _count_tool_messages(messages: list[dict[str, Any]]) -> int:
    return sum(1 for m in messages if m.get("role") == "tool")


def _sse_chunk(delta: dict[str, Any], finish_reason: str | None = None, model: str = "qwen4-35b-a3b") -> str:
    payload = {
        "id": "chatcmpl-mock-001",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload)}\n\n"


def create_mock_colab_app(state: MockColabBridgeState) -> FastAPI:
    app = FastAPI(title="Mock Colab GPU Bridge")

    def _verify_auth(authorization: str | None) -> None:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        supplied = authorization.removeprefix("Bearer ").strip()
        if not hmac.compare_digest(supplied, state.token):
            raise HTTPException(status_code=403, detail="Invalid Bearer token")

    def _status_payload() -> dict[str, Any]:
        return {
            "ok": True,
            "gpu_name": state.gpu_name,
            "vram_used_mb": state.vram_used_mb,
            "vram_total_mb": state.vram_total_mb,
            "gpu_util": state.gpu_util,
            "active_mode": state.active_mode,
            "llm_model": state.llm_model,
            "image_model": state.image_model,
            "model_3d": state.model_3d,
            "llm_ready": state.active_mode in ("llm", "both"),
            "image_ready": state.active_mode in ("image", "both"),
            "trellis_ready": state.active_mode == "3d",
            "trellis_installed": state.trellis_installed,
        }

    @app.get("/api/gpu/status")
    async def gpu_status(authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        state.requests_log.append({"path": "/api/gpu/status", "method": "GET"})
        return _status_payload()

    @app.post("/api/gpu/mode")
    async def gpu_mode(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        mode = body.get("mode", "llm")
        if mode not in ("llm", "image", "3d", "both", "idle"):
            raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
        state.active_mode = mode
        state.vram_used_mb = {"llm": 14820, "image": 11400, "3d": 16200, "both": 20900, "idle": 420}[mode]
        state.requests_log.append({"path": "/api/gpu/mode", "method": "POST", "body": body})
        return _status_payload()

    @app.get("/v1/models")
    async def list_models(authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        state.requests_log.append({"path": "/v1/models", "method": "GET"})
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "object": "model", "created": now, "owned_by": "colab-bridge"},
                {"id": "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", "object": "model", "created": now, "owned_by": "colab-bridge"},
                {"id": "microsoft/TRELLIS.2-4B", "object": "model", "created": now, "owned_by": "colab-bridge"},
            ],
        }

    @app.post("/v1/images/generations")
    async def generate_image(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        state.requests_log.append({"path": "/v1/images/generations", "method": "POST", "body": body})
        state.active_mode = "image"
        state.vram_used_mb = 11400
        width = int(body.get("width") or 512)
        height = int(body.get("height") or 512)
        seed = int(body.get("seed")) if body.get("seed") is not None else 424242
        png_bytes = _render_test_png(width, height, seed)
        b64_json = base64.b64encode(png_bytes).decode("ascii")
        return {
            "created": int(time.time()),
            "data": [
                {
                    "b64_json": b64_json,
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "elapsed_s": 0.12,
                }
            ],
        }

    @app.post("/v1/images/edits")
    async def edit_image(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        state.requests_log.append({"path": "/v1/images/edits", "method": "POST", "body": {k: ("<b64>" if k == "image_b64" else v) for k, v in body.items()}})
        state.active_mode = "image"
        state.vram_used_mb = 11650
        image_b64 = body.get("image_b64")
        if not image_b64:
            raise HTTPException(status_code=400, detail="image_b64 is required")
        seed = int(body.get("seed")) if body.get("seed") is not None else 7777
        try:
            png_bytes, out_w, out_h = _edit_test_png(image_b64, body.get("width"), body.get("height"), seed)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}") from exc
        b64_json = base64.b64encode(png_bytes).decode("ascii")
        return {
            "created": int(time.time()),
            "data": [
                {
                    "b64_json": b64_json,
                    "seed": seed,
                    "width": out_w,
                    "height": out_h,
                    "elapsed_s": 0.15,
                }
            ],
        }

    def _build_3d_result(body: dict[str, Any]) -> dict[str, Any]:
        seed = int(body.get("seed")) if body.get("seed") is not None else 1234
        pipeline_type = str(body.get("pipeline_type") or "1024_cascade")
        if pipeline_type == "auto":
            pipeline_type = "1024_cascade"
        glb_bytes = _make_test_glb(seed)
        return {
            "created": int(time.time()),
            "model": state.model_3d,
            "data": [
                {
                    "glb_b64": base64.b64encode(glb_bytes).decode("ascii"),
                    "seed": seed,
                    "pipeline_type": pipeline_type,
                    "texture_size": int(body.get("texture_size") or 2048),
                    "decimation_target": int(body.get("decimation_target") or 300000),
                    "remesh": bool(body.get("remesh", True)),
                    "vertices": 3,
                    "faces": 1,
                    "size_bytes": len(glb_bytes),
                    "elapsed_s": 0.25,
                }
            ],
        }

    @app.post("/v1/3d/jobs", status_code=202)
    async def create_3d_job(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        if not body.get("image_b64"):
            raise HTTPException(status_code=400, detail="image_b64 is required")
        state.active_mode = "3d"
        state.vram_used_mb = 16200
        sanitized = {k: ("<b64>" if k == "image_b64" else v) for k, v in body.items()}
        state.requests_log.append({"path": "/v1/3d/jobs", "method": "POST", "body": sanitized})
        job_id = f"job3d-{len(state.jobs_3d) + 1}"
        state.jobs_3d[job_id] = {
            "job_id": job_id,
            "status": "done",
            "stage": "done",
            "result": _build_3d_result(body),
            "error": None,
        }
        return JSONResponse(status_code=202, content={"job_id": job_id, "status": "queued", "stage": "queued"})

    @app.get("/v1/3d/jobs/{job_id}")
    async def get_3d_job(job_id: str, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        rec = state.jobs_3d.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail="3D job not found")
        return rec

    @app.post("/v1/3d/generations")
    async def generate_3d_sync(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        if not body.get("image_b64"):
            raise HTTPException(status_code=400, detail="image_b64 is required")
        state.active_mode = "3d"
        state.vram_used_mb = 16200
        return _build_3d_result(body)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
        _verify_auth(authorization)
        body = await request.json()
        messages: list[dict[str, Any]] = body.get("messages", [])
        stream = bool(body.get("stream", True))
        tools = body.get("tools") or []
        state.active_mode = "llm"
        state.vram_used_mb = 14820
        state.requests_log.append(
            {
                "path": "/v1/chat/completions",
                "method": "POST",
                "message_count": len(messages),
                "tool_count": len(tools),
                "stream": stream,
            }
        )

        user_text = _extract_user_text(messages)
        tool_count = _count_tool_messages(messages)

        # Allow per-prompt scenario override via bracket tags in tests
        scenario = state.scenario
        if "[SCENARIO:MULTI_STEP]" in user_text:
            scenario = "multi_step_openai"
        elif "[SCENARIO:XML_FALLBACK]" in user_text:
            scenario = "xml_fallback"
        elif "[SCENARIO:SHELL_APPROVAL]" in user_text:
            scenario = "shell_approval"
        elif "[SCENARIO:PLAIN]" in user_text:
            scenario = "plain"

        chunks: list[str] = []
        non_stream_message: dict[str, Any] = {"role": "assistant", "content": "Done."}

        if scenario == "multi_step_openai":
            if tool_count == 0:
                chunks.append(_sse_chunk({"role": "assistant", "reasoning_content": "Step 1: write report and store key fact in memory."}))
                chunks.append(
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_write_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "notes/summary.md", "content": "# Harness Verification\n\nAll subsystems active.\n"}),
                                    },
                                },
                                {
                                    "index": 1,
                                    "id": "call_mem_2",
                                    "type": "function",
                                    "function": {
                                        "name": "memory_save",
                                        "arguments": json.dumps({"content": "Project uses local port 4173 for Qwen Harness.", "category": "architecture", "pinned": True}),
                                    },
                                },
                            ]
                        }
                    )
                )
                chunks.append(_sse_chunk({}, finish_reason="tool_calls"))
            elif tool_count == 2:
                chunks.append(_sse_chunk({"role": "assistant", "reasoning_content": "Step 2: generate an architectural studio render."}))
                chunks.append(
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_img_3",
                                    "type": "function",
                                    "function": {
                                        "name": "generate_image",
                                        "arguments": json.dumps(
                                            {
                                                "prompt": "Warm architectural brass compass on limestone drafting table",
                                                "width": 256,
                                                "height": 256,
                                                "steps": 4,
                                                "turbo": True,
                                                "seed": 1337,
                                            }
                                        ),
                                    },
                                }
                            ]
                        }
                    )
                )
                chunks.append(_sse_chunk({}, finish_reason="tool_calls"))
            else:
                final_text = "Completed multi-step workflow: wrote `notes/summary.md`, saved the pinned memory, and generated the image."
                chunks.append(_sse_chunk({"role": "assistant", "content": "Completed multi-step workflow: "}))
                chunks.append(_sse_chunk({"content": "wrote `notes/summary.md`, saved the pinned memory, and generated the image."}))
                chunks.append(_sse_chunk({}, finish_reason="stop"))
                non_stream_message = {"role": "assistant", "content": final_text}

        elif scenario == "xml_fallback":
            if tool_count == 0:
                xml_payload = '<think>Listing workspace directory via Qwen XML tool call.</think><tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'
                chunks.append(_sse_chunk({"role": "assistant", "content": xml_payload[:45]}))
                chunks.append(_sse_chunk({"content": xml_payload[45:]}))
                chunks.append(_sse_chunk({}, finish_reason="stop"))
                non_stream_message = {"role": "assistant", "content": xml_payload}
            else:
                final_text = "XML tool call succeeded and workspace files were listed cleanly."
                chunks.append(_sse_chunk({"role": "assistant", "content": final_text}))
                chunks.append(_sse_chunk({}, finish_reason="stop"))
                non_stream_message = {"role": "assistant", "content": final_text}

        elif scenario == "shell_approval":
            if tool_count == 0:
                chunks.append(
                    _sse_chunk(
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_shell_1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_command",
                                        "arguments": json.dumps({"command": "Write-Output 'HARNESS_SHELL_OK'"}),
                                    },
                                }
                            ],
                        }
                    )
                )
                chunks.append(_sse_chunk({}, finish_reason="tool_calls"))
            else:
                tool_output = str(messages[-1].get("content", ""))
                if "HARNESS_SHELL_OK" in tool_output:
                    final_text = "Shell command approved and ran: HARNESS_SHELL_OK."
                else:
                    final_text = f"Shell command did not run cleanly: {tool_output[:120]}"
                chunks.append(_sse_chunk({"role": "assistant", "content": final_text}))
                chunks.append(_sse_chunk({}, finish_reason="stop"))
                non_stream_message = {"role": "assistant", "content": final_text}

        elif scenario == "ui_demo":
            if tool_count == 0 and tools:
                demo_html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Atelier Index — Live Preview</title>
  <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #f6f4ef; color: #191918; padding: 32px; line-height: 1.5; }
    .card { max-width: 640px; border: 1px solid rgba(25,25,24,0.14); background: #fffdf9; border-radius: 8px; padding: 24px; }
    h1 { margin: 0 0 8px; font-size: 26px; letter-spacing: -0.02em; }
    p { margin: 0 0 16px; color: #4c4b47; }
    .tag { display: inline-block; padding: 4px 10px; border: 1px solid rgba(25,25,24,0.16); border-radius: 4px; font-size: 13px; }
  </style>
</head>
<body>
  <main class="card">
    <span class="tag">Preview Ready</span>
    <h1>Studio Specimen Page</h1>
    <p>Generated inside the local workspace and served live from <code>/preview/demo-site/index.html</code>.</p>
  </main>
</body>
</html>
"""
                chunks.append(_sse_chunk({"role": "assistant", "reasoning_content": "Creating a clean preview page in demo-site/index.html and storing a workspace note."}))
                chunks.append(
                    _sse_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_ui_write_1",
                                    "type": "function",
                                    "function": {
                                        "name": "write_file",
                                        "arguments": json.dumps({"path": "demo-site/index.html", "content": demo_html}),
                                    },
                                },
                                {
                                    "index": 1,
                                    "id": "call_ui_mem_2",
                                    "type": "function",
                                    "function": {
                                        "name": "memory_save",
                                        "arguments": json.dumps({"content": "Live preview microsite lives at demo-site/index.html.", "category": "workspace", "pinned": True}),
                                    },
                                },
                            ]
                        }
                    )
                )
                chunks.append(_sse_chunk({}, finish_reason="tool_calls"))
            else:
                final_text = (
                    "Created `demo-site/index.html` and pinned its location to Memory Vault.\n\n"
                    "| Artifact | Path |\n"
                    "| --- | --- |\n"
                    "| Preview HTML | `demo-site/index.html` |\n"
                    "| Preview URL | `/preview/demo-site/index.html` |\n\n"
                    "```html\n<main class=\"card\">Studio Specimen Page</main>\n```"
                )
                chunks.append(_sse_chunk({"role": "assistant", "content": final_text}))
                chunks.append(_sse_chunk({}, finish_reason="stop"))
                non_stream_message = {"role": "assistant", "content": final_text}

        else:
            final_text = f"Mock bridge reply to: {user_text[:80]}"
            chunks.append(_sse_chunk({"role": "assistant", "content": final_text}))
            chunks.append(_sse_chunk({}, finish_reason="stop"))
            non_stream_message = {"role": "assistant", "content": final_text}

        if not stream:
            return JSONResponse(
                {
                    "id": "chatcmpl-mock-001",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                    "choices": [{"index": 0, "message": non_stream_message, "finish_reason": "stop"}],
                }
            )

        async def _gen():
            for chunk in chunks:
                yield chunk
            yield "data: [DONE]\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    return app


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class MockColabServer:
    """Context manager running the mock Colab GPU Bridge on a real local TCP port."""

    def __init__(self, token: str = "test-colab-secret", scenario: str = "multi_step_openai", port: int | None = None) -> None:
        self.state = MockColabBridgeState(token=token, scenario=scenario)
        self.app = create_mock_colab_app(self.state)
        self.port = port or _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "MockColabServer":
        config = uvicorn.Config(self.app, host="127.0.0.1", port=self.port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.time() + 10.0
        while not self._server.started and time.time() < deadline:
            time.sleep(0.05)
        if not self._server.started:
            raise RuntimeError("MockColabServer failed to start within 10s")
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def __enter__(self) -> "MockColabServer":
        return self.start()

    def __exit__(self, *args: Any) -> None:
        self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone Mock Colab GPU Bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18099)
    parser.add_argument("--token", default="demo-colab-token")
    parser.add_argument("--scenario", default="ui_demo")
    args = parser.parse_args()
    state = MockColabBridgeState(token=args.token, scenario=args.scenario)
    app = create_mock_colab_app(state)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
