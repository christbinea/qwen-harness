"""FastAPI server for the Qwen Dual-Model Local Agent Harness."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import subprocess
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.agent import AgentOrchestrator
from backend.automations import AutomationScheduler
from backend.checkpoints import CheckpointManager
from backend.colab_client import ColabBridgeError, ColabClient
from backend.config import DATA_DIR, PERSONA_PRESETS, PROJECT_ROOT, ConfigManager
from backend.hooks import HookManager
from backend.memory import MemoryStore
from backend.skills import SkillManager
from backend.tools import BrowserManager, MCPManager, ToolRegistry, build_default_registry
from backend.tools.shell import _kill_process_tree, _run_subprocess_sync
from backend.workflows import WorkflowManager
from backend.workspace import PathTraversalError, WorkspaceManager

FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
DEFAULT_MCP_CONFIG_PATH = DATA_DIR / "mcp_servers.json"
DEFAULT_ANTIGRAVITY_MCP_PATH = Path(r"C:\Users\cbpas\.gemini\config\mcp_config.json")


# ----------------------------------------------------------------------
# Request Models
# ----------------------------------------------------------------------


class ConfigPatchRequest(BaseModel):
    colab_base_url: str | None = None
    colab_api_key: str | None = None
    active_workspace_path: str | None = None
    auto_approve_shell: bool | None = None
    auto_approve_browser: bool | None = None
    default_system_prompt: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=131072)
    max_agent_steps: int | None = Field(default=None, ge=1, le=500)
    enable_thinking: bool | None = None
    harness_mode: str | None = None
    active_persona: str | None = None


class GpuModeRequest(BaseModel):
    mode: str


class CreateSessionRequest(BaseModel):
    title: str = "New Session"


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    pinned: bool | None = None


class ChatAttachment(BaseModel):
    path: str
    name: str | None = None
    mime_type: str | None = None


class ChatRequest(BaseModel):
    message: str
    attachments: list[ChatAttachment] = Field(default_factory=list)
    enable_thinking: bool | None = None
    use_tools: bool = True
    use_memory: bool = True
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=64, le=131072)
    max_agent_steps: int | None = Field(default=None, ge=1, le=500)
    harness_mode: str | None = None
    active_skills: list[str] = Field(default_factory=list)


class ApprovalRequest(BaseModel):
    approval_id: str | None = None
    approved: bool
    approve_for_session: bool = False


class HooksUpdateRequest(BaseModel):
    hooks: list[dict[str, Any]] = Field(default_factory=list)


class WorkflowCreateRequest(BaseModel):
    name: str
    description: str = ""
    content: str
    mode: str = "agent"


class AutomationCreateRequest(BaseModel):
    name: str
    prompt: str
    interval_minutes: int = Field(default=60, ge=1, le=10080)
    harness_mode: str = "agent"
    enabled: bool = True


class AutomationPatchRequest(BaseModel):
    name: str | None = None
    prompt: str | None = None
    interval_minutes: int | None = Field(default=None, ge=1, le=10080)
    harness_mode: str | None = None
    enabled: bool | None = None


class ImageGenerateRequest(BaseModel):
    prompt: str
    negative_prompt: str = ""
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=4, ge=1, le=60)
    guidance_scale: float | None = None
    seed: int | None = None
    turbo: bool = True


class WorkspaceSelectRequest(BaseModel):
    path: str
    create_if_missing: bool = False


class FileContentWriteRequest(BaseModel):
    path: str
    content: str


class MemoryCreateRequest(BaseModel):
    content: str
    category: str = "general"
    tags: list[str] = Field(default_factory=list)
    pinned: bool = False
    source: str = "user"


class MemoryPatchRequest(BaseModel):
    content: str | None = None
    category: str | None = None
    tags: list[str] | None = None
    pinned: bool | None = None


class McpServerCreateRequest(BaseModel):
    name: str
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class McpServerUpdateRequest(BaseModel):
    command: str | None = None
    args: list[str] | None = None
    env: dict[str, str] | None = None
    url: str | None = None
    headers: dict[str, str] | None = None
    enabled: bool | None = None


class McpImportRequest(BaseModel):
    path: str | None = None


class ToolPolicyPatchRequest(BaseModel):
    enabled: bool | None = None
    require_approval: bool | None = None


class ForkSessionRequest(BaseModel):
    up_to_message_id: str | None = None
    title: str | None = None


class PlanUpdateRequest(BaseModel):
    goal: str = ""
    steps: list[dict[str, Any]] = Field(default_factory=list)


class MkdirRequest(BaseModel):
    path: str


class TerminalExecRequest(BaseModel):
    command: str
    cwd: str = "."
    timeout: int = Field(default=60, ge=1, le=300)


class SkillCreateRequest(BaseModel):
    name: str
    description: str = ""
    content: str


class SkillGitInstallRequest(BaseModel):
    url: str


class WorkspaceRulesUpdateRequest(BaseModel):
    content: str


class MemoryImportRequest(BaseModel):
    memories: list[dict[str, Any]] = Field(default_factory=list)


class EnhancePromptRequest(BaseModel):
    prompt: str
    mode: str = "generate"


class BrowserNavigateRequest(BaseModel):
    url: str


def _sse_format(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _sync_approval_policies(registry: ToolRegistry, auto_approve_shell: bool, auto_approve_browser: bool) -> None:
    if registry.get("run_command") is not None:
        registry.set_tool_policy("run_command", require_approval=not auto_approve_shell)
    for b_tool in (
        "browser_navigate",
        "browser_click",
        "browser_type",
        "browser_eval",
        "browser_scroll",
        "browser_back",
    ):
        if registry.get(b_tool) is not None:
            registry.set_tool_policy(b_tool, require_approval=not auto_approve_browser)


def create_app(
    *,
    config_path: Path | str | None = None,
    db_path: Path | str | None = None,
    mcp_config_path: Path | str | None = None,
    workspace_root: Path | str | None = None,
    frontend_dist_dir: Path | str | None = None,
    connect_mcp_on_startup: bool = True,
    enable_scheduler: bool = True,
    access_token: str | None = None,
) -> FastAPI:
    """Build and wire the FastAPI Agent Harness application."""

    config_manager = ConfigManager(config_path)
    cfg = config_manager.get()
    if workspace_root is not None:
        cfg = config_manager.update({"active_workspace_path": str(Path(workspace_root).resolve())})

    memory_store = MemoryStore(db_path)
    workspace_manager = WorkspaceManager(cfg.active_workspace_path)
    colab_client = ColabClient(config_manager)
    browser_manager = BrowserManager(workspace_manager.root)
    tool_registry = build_default_registry(
        auto_approve_shell=cfg.auto_approve_shell,
        auto_approve_browser=cfg.auto_approve_browser,
    )
    _sync_approval_policies(tool_registry, cfg.auto_approve_shell, cfg.auto_approve_browser)

    mcp_manager = MCPManager(
        registry=tool_registry,
        config_path=Path(mcp_config_path) if mcp_config_path else DEFAULT_MCP_CONFIG_PATH,
    )
    checkpoint_manager = CheckpointManager(workspace_manager, memory_store)
    skill_manager = SkillManager(PROJECT_ROOT / "skills", workspace_manager)
    workflow_manager = WorkflowManager(workspace_manager)
    data_dir_resolved = Path(db_path).parent if db_path else DATA_DIR
    hook_manager = HookManager(data_dir_resolved, workspace_manager)
    orchestrator = AgentOrchestrator(
        config_manager=config_manager,
        memory_store=memory_store,
        workspace_manager=workspace_manager,
        colab_client=colab_client,
        tool_registry=tool_registry,
        browser_manager=browser_manager,
        checkpoint_manager=checkpoint_manager,
        skill_manager=skill_manager,
        hook_manager=hook_manager,
    )
    automation_scheduler = AutomationScheduler(memory_store, orchestrator)
    dist_dir = Path(frontend_dist_dir) if frontend_dist_dir else FRONTEND_DIST_DIR

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if connect_mcp_on_startup:
            try:
                await asyncio.wait_for(mcp_manager.connect_all(), timeout=15.0)
            except Exception:
                pass
        if enable_scheduler:
            automation_scheduler.start()
        try:
            yield
        finally:
            await automation_scheduler.stop()
            try:
                await mcp_manager.close_all()
            except Exception:
                pass
            try:
                await browser_manager.close()
            except Exception:
                pass
            memory_store.close()

    app = FastAPI(
        title="Qwen Dual-Model Agent Harness",
        version="0.1.0",
        lifespan=lifespan,
    )

    effective_token = (
        access_token
        if access_token is not None
        else os.environ.get("QWEN_HARNESS_ACCESS_TOKEN", "")
    ).strip()

    if effective_token:

        @app.middleware("http")
        async def _access_token_middleware(request: Request, call_next: Any) -> Response:
            if request.method == "OPTIONS":
                return await call_next(request)
            path = request.url.path
            if path.startswith("/api/") or path == "/api" or path.startswith("/preview/"):
                provided = ""
                auth_header = request.headers.get("authorization") or ""
                if auth_header.lower().startswith("bearer "):
                    provided = auth_header[7:].strip()
                if not provided:
                    provided = (request.query_params.get("token") or "").strip()
                if not provided or not hmac.compare_digest(provided, effective_token):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Unauthorized: invalid or missing harness access token"},
                    )
            return await call_next(request)

    # Register CORSMiddleware LAST so Starlette runs it OUTERMOST (wraps 401/403/500 responses too).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose core services on app.state for tests & inspection.
    app.state.config_manager = config_manager
    app.state.memory_store = memory_store
    app.state.workspace_manager = workspace_manager
    app.state.colab_client = colab_client
    app.state.browser_manager = browser_manager
    app.state.tool_registry = tool_registry
    app.state.mcp_manager = mcp_manager
    app.state.checkpoint_manager = checkpoint_manager
    app.state.skill_manager = skill_manager
    app.state.workflow_manager = workflow_manager
    app.state.hook_manager = hook_manager
    app.state.orchestrator = orchestrator
    app.state.automation_scheduler = automation_scheduler
    models3d_jobs: dict[str, dict[str, Any]] = {}
    app.state.models3d_jobs = models3d_jobs

    # ------------------------------------------------------------------
    # Health & Config
    # ------------------------------------------------------------------

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "version": "0.1.0", "workspace": str(workspace_manager.root)}

    @app.get("/api/diagnostics")
    async def get_diagnostics() -> dict[str, Any]:
        db_file = Path(memory_store.db_path)
        db_size_bytes = db_file.stat().st_size if db_file.exists() else 0
        sessions_list = memory_store.list_sessions(limit=500)
        msg_count = sum(int(s.get("message_count", 0) or 0) for s in sessions_list)
        tools_list = tool_registry.list_specs()
        colab_latency_ms: int | None = None
        llm_ctx_size: int | None = None
        if colab_client.base_url:
            t0 = time.perf_counter()
            try:
                st = await colab_client.get_gpu_status()
                if isinstance(st, dict) and st.get("ok"):
                    colab_latency_ms = int((time.perf_counter() - t0) * 1000)
                    raw_ctx = st.get("llm_ctx_size")
                    if raw_ctx is not None:
                        llm_ctx_size = int(raw_ctx)
            except Exception:
                colab_latency_ms = None
        return {
            "version": "0.1.0",
            "workspace_root": str(workspace_manager.root),
            "db_size_bytes": db_size_bytes,
            "colab_latency_ms": colab_latency_ms,
            "llm_ctx_size": llm_ctx_size,
            "counts": {
                "sessions": len(sessions_list),
                "messages": msg_count,
                "memories": len(memory_store.list_memories(limit=5000)),
                "checkpoints": len(memory_store.list_checkpoints(limit=500)),
                "automations": len(memory_store.list_automations()),
                "tools": len(tools_list),
                "enabled_tools": sum(1 for t in tools_list if getattr(t, "enabled", True)),
                "skills": len(skill_manager.list_skills()),
                "workflows": len(workflow_manager.list_workflows()),
                "hooks": len(hook_manager.list_hooks()),
            },
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return config_manager.get().model_dump()

    @app.put("/api/config")
    async def update_config(body: ConfigPatchRequest) -> dict[str, Any]:
        patch = body.model_dump(exclude_none=True)
        if "active_workspace_path" in patch:
            try:
                info = workspace_manager.select_workspace(patch["active_workspace_path"], create_if_missing=False)
                patch["active_workspace_path"] = info["path"]
                browser_manager.set_workspace_root(workspace_manager.root)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except (NotADirectoryError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        updated = config_manager.update(patch)
        if "auto_approve_shell" in patch:
            tool_registry.set_category_approval("shell", not updated.auto_approve_shell)
        if "auto_approve_browser" in patch:
            tool_registry.set_category_approval("browser", not updated.auto_approve_browser)
        return updated.model_dump()

    # ------------------------------------------------------------------
    # Colab GPU Bridge & Models
    # ------------------------------------------------------------------

    @app.get("/api/gpu/status")
    async def get_gpu_status() -> dict[str, Any]:
        return await colab_client.get_gpu_status()

    @app.post("/api/gpu/mode")
    async def set_gpu_mode(body: GpuModeRequest) -> dict[str, Any]:
        try:
            return await colab_client.set_gpu_mode(body.mode)
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code or 503, detail=str(exc)) from exc

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        return await colab_client.list_models()

    # ------------------------------------------------------------------
    # Sessions & Agent Chat (SSE)
    # ------------------------------------------------------------------

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": memory_store.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(body: CreateSessionRequest | None = None) -> dict[str, Any]:
        title = body.title if body else "New Session"
        return memory_store.create_session(title=title, workspace_path=str(workspace_manager.root))

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict[str, Any]:
        session = memory_store.get_session(session_id, include_messages=True)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return session

    @app.patch("/api/sessions/{session_id}")
    async def patch_session(session_id: str, body: UpdateSessionRequest) -> dict[str, Any]:
        updated = memory_store.update_session(session_id, title=body.title, pinned=body.pinned)
        if updated is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return updated

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, Any]:
        orchestrator.stop_session(session_id)
        deleted = memory_store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"ok": True, "id": session_id}

    @app.post("/api/sessions/{session_id}/chat")
    async def chat_session(session_id: str, body: ChatRequest) -> StreamingResponse:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")

        async def event_stream() -> AsyncIterator[str]:
            async for event_type, payload in orchestrator.stream_turn(
                session_id,
                body.message,
                attachments=[att.model_dump() for att in body.attachments],
                enable_thinking=body.enable_thinking,
                use_tools=body.use_tools,
                use_memory=body.use_memory,
                temperature=body.temperature,
                max_tokens=body.max_tokens,
                max_agent_steps=body.max_agent_steps,
                harness_mode=body.harness_mode,
                active_skills=body.active_skills,
            ):
                yield _sse_format(event_type, payload)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/sessions/{session_id}/approve")
    async def approve_tool_call(session_id: str, body: ApprovalRequest) -> dict[str, Any]:
        resolved = orchestrator.resolve_approval(
            session_id,
            approved=body.approved,
            approval_id=body.approval_id,
            approve_for_session=body.approve_for_session,
        )
        if not resolved:
            raise HTTPException(status_code=404, detail="No matching pending approval for this session")
        return {
            "ok": True,
            "approved": body.approved,
            "approval_id": body.approval_id,
            "approve_for_session": body.approve_for_session,
        }

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_session_run(session_id: str) -> dict[str, Any]:
        stopped = orchestrator.stop_session(session_id)
        return {"ok": True, "stopped": stopped}

    # ------------------------------------------------------------------
    # Image Studio (Qwen-Image-2.1 Generate + Edit + Workspace Gallery)
    # ------------------------------------------------------------------

    @app.get("/api/images")
    async def list_images() -> dict[str, Any]:
        return {"images": workspace_manager.list_images()}

    @app.post("/api/images/generate")
    async def generate_image_endpoint(body: ImageGenerateRequest) -> dict[str, Any]:
        try:
            res = await colab_client.generate_image(
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                width=body.width,
                height=body.height,
                steps=body.steps,
                guidance_scale=body.guidance_scale,
                seed=body.seed,
                turbo=body.turbo,
            )
            img_bytes = base64.b64decode(res["b64_json"])
            return workspace_manager.save_generated_image(
                img_bytes,
                prompt=body.prompt,
                negative_prompt=body.negative_prompt,
                mode="generate",
                width=res.get("width", body.width),
                height=res.get("height", body.height),
                steps=body.steps,
                guidance_scale=body.guidance_scale,
                turbo=body.turbo,
                seed=res.get("seed", body.seed),
                elapsed_s=res.get("elapsed_s"),
            )
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code or 503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Image generation failed: {exc}") from exc

    @app.post("/api/images/edit")
    async def edit_image_endpoint(request: Request) -> dict[str, Any]:
        content_type = request.headers.get("content-type", "").lower()
        prompt = ""
        negative_prompt = ""
        image_b64 = ""
        source_path: str | None = None
        width: int | None = None
        height: int | None = None
        steps = 4
        guidance_scale: float | None = None
        seed: int | None = None
        turbo = True

        if "multipart/form-data" in content_type:
            form = await request.form()
            prompt = str(form.get("prompt") or "").strip()
            negative_prompt = str(form.get("negative_prompt") or "")
            source_path_val = form.get("image_path")
            if source_path_val:
                source_path = str(source_path_val).strip()
            if form.get("width"):
                width = int(str(form.get("width")))
            if form.get("height"):
                height = int(str(form.get("height")))
            if form.get("steps"):
                steps = int(str(form.get("steps")))
            if form.get("guidance_scale"):
                guidance_scale = float(str(form.get("guidance_scale")))
            if form.get("seed") not in (None, ""):
                seed = int(str(form.get("seed")))
            if form.get("turbo") is not None:
                turbo = str(form.get("turbo")).lower() in ("1", "true", "yes", "on")

            upload = form.get("file") or form.get("image")
            if upload is not None and hasattr(upload, "read"):
                raw_bytes = await upload.read()
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            elif form.get("image_b64"):
                image_b64 = str(form.get("image_b64"))
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
            prompt = str(body.get("prompt") or "").strip()
            negative_prompt = str(body.get("negative_prompt") or "")
            source_path = str(body.get("image_path")).strip() if body.get("image_path") else None
            image_b64 = str(body.get("image_b64") or "")
            width = int(body["width"]) if body.get("width") is not None else None
            height = int(body["height"]) if body.get("height") is not None else None
            steps = int(body.get("steps", 4))
            guidance_scale = float(body["guidance_scale"]) if body.get("guidance_scale") is not None else None
            seed = int(body["seed"]) if body.get("seed") is not None else None
            turbo = bool(body.get("turbo", True))

        if not prompt:
            raise HTTPException(status_code=400, detail="Prompt is required for image editing")

        if not image_b64 and source_path:
            try:
                raw_bytes, _, _ = workspace_manager.read_bytes(source_path)
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            except PathTraversalError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not image_b64:
            raise HTTPException(status_code=400, detail="Provide image_path, image_b64, or a multipart file")

        try:
            res = await colab_client.edit_image(
                prompt=prompt,
                image_b64=image_b64,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                turbo=turbo,
            )
            img_bytes = base64.b64decode(res["b64_json"])
            return workspace_manager.save_generated_image(
                img_bytes,
                prompt=prompt,
                negative_prompt=negative_prompt,
                mode="edit",
                source_path=source_path,
                width=res.get("width", width),
                height=res.get("height", height),
                steps=steps,
                guidance_scale=guidance_scale,
                turbo=turbo,
                seed=res.get("seed", seed),
                elapsed_s=res.get("elapsed_s"),
            )
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code or 503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Image edit failed: {exc}") from exc

    # ------------------------------------------------------------------
    # 3D Studio (microsoft/TRELLIS.2-4B Image-to-3D)
    # ------------------------------------------------------------------

    async def _parse_3d_request(request: Request) -> tuple[dict[str, Any], bytes | None]:
        content_type = request.headers.get("content-type", "").lower()
        image_b64 = ""
        source_bytes: bytes | None = None
        source_path: str | None = None
        pipeline_type = "auto"
        texture_size = 2048
        decimation_target = 300000
        remesh = True
        preprocess_image = True
        seed: int | None = None
        ss_guidance_strength = 7.5
        ss_sampling_steps = 12
        slat_guidance_strength = 7.5
        slat_sampling_steps = 12

        if "multipart/form-data" in content_type:
            form = await request.form()
            if form.get("image_path"):
                source_path = str(form.get("image_path")).strip()
            if form.get("pipeline_type"):
                pipeline_type = str(form.get("pipeline_type")).strip()
            if form.get("texture_size"):
                texture_size = int(str(form.get("texture_size")))
            if form.get("decimation_target"):
                decimation_target = int(str(form.get("decimation_target")))
            if form.get("remesh") is not None:
                remesh = str(form.get("remesh")).lower() in ("1", "true", "yes", "on")
            if form.get("preprocess_image") is not None:
                preprocess_image = str(form.get("preprocess_image")).lower() in ("1", "true", "yes", "on")
            if form.get("seed") not in (None, ""):
                seed = int(str(form.get("seed")))
            if form.get("ss_guidance_strength"):
                ss_guidance_strength = float(str(form.get("ss_guidance_strength")))
            if form.get("ss_sampling_steps"):
                ss_sampling_steps = int(str(form.get("ss_sampling_steps")))
            if form.get("slat_guidance_strength"):
                slat_guidance_strength = float(str(form.get("slat_guidance_strength")))
            if form.get("slat_sampling_steps"):
                slat_sampling_steps = int(str(form.get("slat_sampling_steps")))

            upload = form.get("file") or form.get("image")
            if upload is not None and hasattr(upload, "read"):
                raw_bytes = await upload.read()
                source_bytes = raw_bytes
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            elif form.get("image_b64"):
                image_b64 = str(form.get("image_b64"))
        else:
            try:
                body = await request.json()
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON request body") from exc
            source_path = str(body.get("image_path")).strip() if body.get("image_path") else None
            image_b64 = str(body.get("image_b64") or "")
            pipeline_type = str(body.get("pipeline_type") or "auto").strip()
            texture_size = int(body.get("texture_size", 2048))
            decimation_target = int(body.get("decimation_target", 300000))
            remesh = bool(body.get("remesh", True))
            preprocess_image = bool(body.get("preprocess_image", True))
            if body.get("seed") not in (None, ""):
                seed = int(body["seed"])
            ss_guidance_strength = float(body.get("ss_guidance_strength", 7.5))
            ss_sampling_steps = int(body.get("ss_sampling_steps", 12))
            slat_guidance_strength = float(body.get("slat_guidance_strength", 7.5))
            slat_sampling_steps = int(body.get("slat_sampling_steps", 12))

        if not image_b64 and source_path:
            try:
                raw_bytes, _, _ = workspace_manager.read_bytes(source_path)
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
            except PathTraversalError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

        if not image_b64:
            raise HTTPException(status_code=400, detail="Provide image_path, image_b64, or a multipart image file")

        return (
            {
                "image_b64": image_b64,
                "source_path": source_path,
                "pipeline_type": pipeline_type,
                "texture_size": texture_size,
                "decimation_target": decimation_target,
                "remesh": remesh,
                "preprocess_image": preprocess_image,
                "seed": seed,
                "ss_guidance_strength": ss_guidance_strength,
                "ss_sampling_steps": ss_sampling_steps,
                "slat_guidance_strength": slat_guidance_strength,
                "slat_sampling_steps": slat_sampling_steps,
            },
            source_bytes,
        )

    @app.get("/api/3d/models")
    async def list_3d_models_endpoint() -> dict[str, Any]:
        return {"models": workspace_manager.list_3d_models()}

    @app.get("/api/3d/jobs")
    async def list_3d_jobs_endpoint() -> dict[str, Any]:
        ordered = sorted(
            models3d_jobs.values(),
            key=lambda r: (
                0 if r.get("status") in ("queued", "running") else 1,
                -float(r.get("created_at") or 0.0),
            ),
        )
        jobs_out: list[dict[str, Any]] = []
        for rec in ordered[:20]:
            elapsed = rec["elapsed_s"]
            if rec["status"] in ("queued", "running"):
                elapsed = round(time.monotonic() - rec["created_at"], 1)
            jobs_out.append(
                {
                    "job_id": rec["job_id"],
                    "status": rec["status"],
                    "stage": rec["stage"],
                    "elapsed_s": elapsed,
                    "source_url": rec.get("source_url"),
                    "model": rec["model"],
                    "error": rec["error"],
                }
            )
        return {"jobs": jobs_out}

    @app.post("/api/3d/jobs", status_code=202)
    async def submit_3d_job_endpoint(request: Request) -> JSONResponse:
        params, source_bytes = await _parse_3d_request(request)
        job_id = uuid.uuid4().hex[:16]
        t_start = time.monotonic()

        pending_path: Path | None = None
        source_url: str | None = None
        if params.get("source_path"):
            source_url = f"/api/files/raw?path={params['source_path']}"
        elif source_bytes:
            try:
                pending_dir = workspace_manager.root / ".harness" / "models3d"
                pending_dir.mkdir(parents=True, exist_ok=True)
                pending_path = pending_dir / f"_pending_{job_id}.png"
                pending_path.write_bytes(source_bytes)
                rel_pending = f".harness/models3d/_pending_{job_id}.png"
                source_url = f"/api/files/raw?path={rel_pending}"
            except Exception:
                pending_path = None

        rec: dict[str, Any] = {
            "job_id": job_id,
            "status": "queued",
            "stage": "queued",
            "elapsed_s": 0.0,
            "source_url": source_url,
            "model": None,
            "error": None,
            "created_at": t_start,
        }
        models3d_jobs[job_id] = rec

        async def _run() -> None:
            rec["status"] = "running"
            rec["stage"] = "submitting_to_colab"
            try:
                def _on_stage(stage: str) -> None:
                    rec["stage"] = stage
                    rec["elapsed_s"] = round(time.monotonic() - t_start, 1)

                res = await colab_client.generate_3d_from_image(
                    params["image_b64"],
                    pipeline_type=params["pipeline_type"],
                    seed=params["seed"],
                    texture_size=params["texture_size"],
                    decimation_target=params["decimation_target"],
                    remesh=params["remesh"],
                    preprocess_image=params["preprocess_image"],
                    ss_guidance_strength=params["ss_guidance_strength"],
                    ss_sampling_steps=params["ss_sampling_steps"],
                    slat_guidance_strength=params["slat_guidance_strength"],
                    slat_sampling_steps=params["slat_sampling_steps"],
                    on_stage=_on_stage,
                )
                glb_bytes = base64.b64decode(res["glb_b64"])
                saved = workspace_manager.save_generated_3d_model(
                    glb_bytes,
                    source_path=params["source_path"],
                    source_image_bytes=source_bytes,
                    pipeline_type=res.get("pipeline_type", params["pipeline_type"]),
                    texture_size=res.get("texture_size", params["texture_size"]),
                    decimation_target=res.get("decimation_target", params["decimation_target"]),
                    remesh=res.get("remesh", params["remesh"]),
                    seed=res.get("seed", params["seed"]),
                    vertices=res.get("vertices", 0),
                    faces=res.get("faces", 0),
                    elapsed_s=res.get("elapsed_s", round(time.monotonic() - t_start, 2)),
                    model=res.get("model", "microsoft/TRELLIS.2-4B"),
                    note=res.get("note"),
                )
                rec["status"] = "done"
                rec["stage"] = "done"
                rec["model"] = saved
                if saved.get("source_url"):
                    rec["source_url"] = saved["source_url"]
                rec["elapsed_s"] = round(time.monotonic() - t_start, 1)
            except Exception as exc:
                rec["status"] = "error"
                rec["stage"] = "error"
                rec["error"] = str(exc)
                rec["elapsed_s"] = round(time.monotonic() - t_start, 1)
            finally:
                if pending_path is not None:
                    try:
                        pending_path.unlink(missing_ok=True)
                    except Exception:
                        pass

        asyncio.create_task(_run())
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": rec["status"],
                "stage": rec["stage"],
                "source_url": source_url,
            },
        )

    @app.get("/api/3d/jobs/{job_id}")
    async def get_3d_job_endpoint(job_id: str) -> dict[str, Any]:
        rec = models3d_jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"3D job not found: {job_id}")
        elapsed = rec["elapsed_s"]
        if rec["status"] in ("queued", "running"):
            elapsed = round(time.monotonic() - rec["created_at"], 1)
        return {
            "job_id": rec["job_id"],
            "status": rec["status"],
            "stage": rec["stage"],
            "elapsed_s": elapsed,
            "source_url": rec.get("source_url"),
            "model": rec["model"],
            "error": rec["error"],
        }

    @app.post("/api/3d/generate")
    async def generate_3d_sync_endpoint(request: Request) -> dict[str, Any]:
        params, source_bytes = await _parse_3d_request(request)
        try:
            res = await colab_client.generate_3d_from_image(
                params["image_b64"],
                pipeline_type=params["pipeline_type"],
                seed=params["seed"],
                texture_size=params["texture_size"],
                decimation_target=params["decimation_target"],
                remesh=params["remesh"],
                preprocess_image=params["preprocess_image"],
                ss_guidance_strength=params["ss_guidance_strength"],
                ss_sampling_steps=params["ss_sampling_steps"],
                slat_guidance_strength=params["slat_guidance_strength"],
                slat_sampling_steps=params["slat_sampling_steps"],
            )
            glb_bytes = base64.b64decode(res["glb_b64"])
            return workspace_manager.save_generated_3d_model(
                glb_bytes,
                source_path=params["source_path"],
                source_image_bytes=source_bytes,
                pipeline_type=res.get("pipeline_type", params["pipeline_type"]),
                texture_size=res.get("texture_size", params["texture_size"]),
                decimation_target=res.get("decimation_target", params["decimation_target"]),
                remesh=res.get("remesh", params["remesh"]),
                seed=res.get("seed", params["seed"]),
                vertices=res.get("vertices", 0),
                faces=res.get("faces", 0),
                elapsed_s=res.get("elapsed_s"),
                model=res.get("model", "microsoft/TRELLIS.2-4B"),
                note=res.get("note"),
            )
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code or 503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"3D generation failed: {exc}") from exc

    @app.delete("/api/3d/models/{model_id}")
    async def delete_3d_model_endpoint(model_id: str) -> dict[str, Any]:
        deleted = workspace_manager.delete_3d_model(model_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="3D model not found")
        return {"ok": True, "id": model_id}

    # ------------------------------------------------------------------
    # Workspace, Files, Uploads, & Live Preview
    # ------------------------------------------------------------------

    @app.get("/api/workspace")
    async def get_workspace() -> dict[str, Any]:
        return workspace_manager.get_info()

    @app.post("/api/workspace/select")
    async def select_workspace(body: WorkspaceSelectRequest) -> dict[str, Any]:
        try:
            info = workspace_manager.select_workspace(body.path, create_if_missing=body.create_if_missing)
            config_manager.update({"active_workspace_path": info["path"]})
            browser_manager.set_workspace_root(workspace_manager.root)
            return info
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (NotADirectoryError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/files/tree")
    async def get_files_tree(
        path: str = Query(default=""),
        include_hidden: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            return workspace_manager.get_tree(path, include_hidden=include_hidden)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotADirectoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/files/content")
    async def get_file_content(path: str = Query(...)) -> dict[str, Any]:
        try:
            return workspace_manager.read_text(path)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except IsADirectoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/files/raw")
    async def get_file_raw(path: str = Query(...)) -> Response:
        try:
            data, mime, resolved = workspace_manager.read_bytes(path)
            return Response(
                content=data,
                media_type=mime,
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "Content-Disposition": f'inline; filename="{resolved.name}"',
                },
            )
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except IsADirectoryError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/files/content")
    async def put_file_content(body: FileContentWriteRequest) -> dict[str, Any]:
        try:
            return workspace_manager.write_text(body.path, body.content)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/files/upload")
    async def upload_files(request: Request) -> dict[str, Any]:
        form = await request.form()
        target_dir = str(form.get("target_dir") or "").strip()

        # Parse optional relative_paths (supports either repeated fields or a single JSON array string).
        raw_rel_entries = form.getlist("relative_paths")
        relative_paths: list[str] = []
        if len(raw_rel_entries) == 1 and isinstance(raw_rel_entries[0], str) and raw_rel_entries[0].strip().startswith("["):
            try:
                parsed = json.loads(raw_rel_entries[0])
                if isinstance(parsed, list):
                    relative_paths = [str(p) for p in parsed]
            except json.JSONDecodeError:
                relative_paths = [str(raw_rel_entries[0])]
        else:
            relative_paths = [str(p) for p in raw_rel_entries]

        uploads = form.getlist("files")
        if not uploads:
            single = form.get("file")
            if single is not None:
                uploads = [single]
        if not uploads:
            raise HTTPException(status_code=400, detail="No files provided in multipart upload")

        saved: list[dict[str, Any]] = []
        for idx, item in enumerate(uploads):
            if not hasattr(item, "read"):
                continue
            filename = getattr(item, "filename", None) or f"upload_{idx}"
            rel = relative_paths[idx] if idx < len(relative_paths) and relative_paths[idx].strip() else None
            content = await item.read()
            try:
                record = workspace_manager.save_upload(
                    filename,
                    content,
                    relative_path=rel,
                    target_dir=target_dir,
                )
                saved.append(record)
            except PathTraversalError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"ok": True, "uploaded": saved, "count": len(saved)}

    @app.delete("/api/files")
    async def delete_file_endpoint(path: str = Query(...)) -> dict[str, Any]:
        try:
            return workspace_manager.delete_path(path)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/preview")
    @app.get("/preview/{rel_path:path}")
    async def preview_workspace_file(rel_path: str = "") -> Response:
        try:
            target = workspace_manager.resolve_path(rel_path, allow_root=True)
            if target.is_dir():
                idx_file = target / "index.html"
                if idx_file.exists() and idx_file.is_file():
                    target = idx_file
                else:
                    raise HTTPException(status_code=404, detail=f"No index.html in directory '{rel_path or '/'}'")
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Preview file not found: {rel_path}")
            rel_posix = workspace_manager.to_rel_posix(target)
            data, mime, _ = workspace_manager.read_bytes(rel_posix)
            return Response(
                content=data,
                media_type=mime,
                headers={
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "Pragma": "no-cache",
                    "Expires": "0",
                },
            )
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Long-Term Memory Vault
    # ------------------------------------------------------------------

    @app.get("/api/memory")
    async def list_or_search_memory(
        q: str = Query(default=""),
        category: str | None = Query(default=None),
        pinned_only: bool = Query(default=False),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if q.strip():
            items = memory_store.search_memory(q, category=category, limit=limit)
            if pinned_only:
                items = [m for m in items if m.get("pinned")]
        else:
            items = memory_store.list_memories(category=category, pinned_only=pinned_only, limit=limit)
        return {"memories": items}

    @app.post("/api/memory")
    async def create_memory(body: MemoryCreateRequest) -> dict[str, Any]:
        try:
            return memory_store.add_memory(
                content=body.content,
                category=body.category,
                tags=body.tags,
                pinned=body.pinned,
                source=body.source,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/memory/{memory_id}")
    async def patch_memory(memory_id: str, body: MemoryPatchRequest) -> dict[str, Any]:
        updated = memory_store.update_memory(
            memory_id,
            content=body.content,
            category=body.category,
            tags=body.tags,
            pinned=body.pinned,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Memory not found")
        return updated

    @app.delete("/api/memory/{memory_id}")
    async def delete_memory(memory_id: str) -> dict[str, Any]:
        deleted = memory_store.delete_memory(memory_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"ok": True, "id": memory_id}

    # ------------------------------------------------------------------
    # MCP Servers, Tools, & Browser State
    # ------------------------------------------------------------------

    @app.get("/api/mcp/servers")
    async def list_mcp_servers() -> dict[str, Any]:
        return {"servers": mcp_manager.list_servers()}

    @app.post("/api/mcp/servers")
    async def create_mcp_server(body: McpServerCreateRequest) -> dict[str, Any]:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Server name cannot be empty")
        server_cfg: dict[str, Any] = {"enabled": body.enabled}
        if body.url:
            server_cfg["url"] = body.url.strip()
            if body.headers:
                server_cfg["headers"] = body.headers
        elif body.command:
            server_cfg["command"] = body.command.strip()
            server_cfg["args"] = body.args
            if body.env:
                server_cfg["env"] = body.env
        else:
            raise HTTPException(status_code=400, detail="Provide either 'command' (stdio) or 'url' (HTTP)")
        try:
            return await mcp_manager.upsert_server(name, server_cfg)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/mcp/servers/{name}")
    async def update_mcp_server(name: str, body: McpServerUpdateRequest) -> dict[str, Any]:
        existing = next((s for s in mcp_manager.list_servers() if s.get("name") == name), None)
        merged: dict[str, Any] = {}
        if existing:
            src_cfg = existing.get("config") if isinstance(existing.get("config"), dict) else existing
            for k in ("command", "args", "env", "url", "headers", "enabled"):
                if src_cfg.get(k) is not None:
                    merged[k] = src_cfg[k]
        patch = body.model_dump(exclude_none=True)
        merged.update(patch)
        if not merged.get("command") and not merged.get("url"):
            raise HTTPException(status_code=400, detail="Server config requires 'command' or 'url'")
        try:
            return await mcp_manager.upsert_server(name, merged)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/mcp/servers/{name}")
    async def delete_mcp_server(name: str) -> dict[str, Any]:
        deleted = await mcp_manager.delete_server(name)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found")
        return {"ok": True, "name": name}

    @app.post("/api/mcp/servers/{name}/reconnect")
    async def reconnect_mcp_server(name: str) -> dict[str, Any]:
        try:
            return await mcp_manager.reconnect_server(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"MCP server '{name}' not found") from exc

    @app.post("/api/mcp/import-antigravity")
    async def import_antigravity_mcp(body: McpImportRequest | None = None) -> dict[str, Any]:
        path = Path(body.path) if (body and body.path) else DEFAULT_ANTIGRAVITY_MCP_PATH
        result = await mcp_manager.import_from_antigravity(path=path)
        result["servers"] = mcp_manager.list_servers()
        return result

    @app.get("/api/tools")
    async def list_tools() -> dict[str, Any]:
        return {"tools": tool_registry.list_tools()}

    @app.patch("/api/tools/{name}")
    async def patch_tool_policy(name: str, body: ToolPolicyPatchRequest) -> dict[str, Any]:
        try:
            return tool_registry.set_tool_policy(
                name,
                enabled=body.enabled,
                require_approval=body.require_approval,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Tool '{name}' not found") from exc

    @app.get("/api/browser/state")
    async def get_browser_state() -> dict[str, Any]:
        return browser_manager.get_state()

    @app.post("/api/browser/navigate")
    async def navigate_browser_direct(body: BrowserNavigateRequest) -> dict[str, Any]:
        url = body.url.strip()
        if not url:
            raise HTTPException(status_code=400, detail="URL is required")
        return await browser_manager.navigate(url, workspace_root=workspace_manager.root)

    # ------------------------------------------------------------------
    # Personas, Session Fork/Export/Plan, Checkpoints, Skills, Terminal
    # ------------------------------------------------------------------

    @app.get("/api/personas")
    async def list_personas() -> dict[str, Any]:
        return {"personas": PERSONA_PRESETS}

    @app.post("/api/sessions/{session_id}/fork")
    async def fork_session_endpoint(
        session_id: str, body: ForkSessionRequest | None = None
    ) -> dict[str, Any]:
        forked = memory_store.fork_session(
            session_id,
            up_to_message_id=body.up_to_message_id if body else None,
            new_title=body.title if body else None,
        )
        if forked is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return forked

    @app.delete("/api/sessions/{session_id}/messages/{message_id}")
    async def truncate_session_messages(
        session_id: str,
        message_id: str,
        inclusive: bool = Query(default=True),
    ) -> dict[str, Any]:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        removed = memory_store.truncate_messages_from(
            session_id, message_id, inclusive=inclusive
        )
        return {"ok": True, "removed": removed}

    @app.post("/api/sessions/{session_id}/compact")
    async def compact_session_endpoint(session_id: str) -> dict[str, Any]:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return orchestrator.compact_session_now(session_id)

    @app.post("/api/sessions/{session_id}/extract-memories")
    async def extract_session_memories(session_id: str) -> dict[str, Any]:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        try:
            return await orchestrator.extract_memories_from_session(session_id)
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/export")
    async def export_session_markdown(session_id: str) -> Response:
        sess = memory_store.get_session(session_id, include_messages=True)
        if sess is None:
            raise HTTPException(status_code=404, detail="Session not found")
        lines = [f"# {sess['title']}", ""]
        for m in sess.get("messages", []):
            role = "You" if m["role"] == "user" else "Qwen4-35B-A3B"
            lines.append(f"## {role}")
            if m.get("thinking"):
                lines.append(f"<details><summary>Reasoning</summary>\n\n{m['thinking']}\n\n</details>\n")
            if m.get("content"):
                lines.append(m["content"])
            for tc in m.get("tool_calls", []):
                lines.append(f"- Tool `{tc.get('name')}` ({'ok' if tc.get('ok', True) else 'error'})")
            lines.append("")
        md = "\n".join(lines)
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}.md"'},
        )

    @app.get("/api/sessions/{session_id}/plan")
    async def get_session_plan(session_id: str) -> dict[str, Any]:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return memory_store.get_plan(session_id)

    @app.put("/api/sessions/{session_id}/plan")
    async def update_session_plan(session_id: str, body: PlanUpdateRequest) -> dict[str, Any]:
        if memory_store.get_session(session_id, include_messages=False) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return memory_store.set_plan(session_id, body.steps, goal=body.goal)

    @app.get("/api/checkpoints")
    async def list_checkpoints_endpoint(
        session_id: str | None = Query(default=None),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        return {"checkpoints": memory_store.list_checkpoints(session_id=session_id, limit=limit)}

    @app.post("/api/checkpoints/{checkpoint_id}/restore")
    async def restore_checkpoint_endpoint(checkpoint_id: str) -> dict[str, Any]:
        try:
            return checkpoint_manager.restore_checkpoint(checkpoint_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/api/changes")
    async def get_changes_endpoint(session_id: str | None = Query(default=None)) -> dict[str, Any]:
        return checkpoint_manager.get_changes_overview(session_id=session_id)

    @app.get("/api/workspace/git")
    async def get_workspace_git() -> dict[str, Any]:
        return workspace_manager.get_git_summary()

    @app.get("/api/workspace/rules")
    async def get_workspace_rules() -> dict[str, Any]:
        return skill_manager.get_primary_rules_file()

    @app.put("/api/workspace/rules")
    async def put_workspace_rules(body: WorkspaceRulesUpdateRequest) -> dict[str, Any]:
        return skill_manager.save_primary_rules_file(body.content)

    @app.post("/api/files/mkdir")
    async def create_workspace_folder(body: MkdirRequest) -> dict[str, Any]:
        try:
            return workspace_manager.create_folder(body.path)
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/files/search")
    async def search_workspace_files(
        q: str = Query(default=""),
        limit: int = Query(default=60, ge=1, le=200),
    ) -> dict[str, Any]:
        return {"matches": workspace_manager.search_text(q, limit=limit)}

    @app.get("/api/skills")
    async def list_skills_endpoint() -> dict[str, Any]:
        return {"skills": skill_manager.list_skills()}

    @app.post("/api/skills")
    async def create_skill_endpoint(body: SkillCreateRequest) -> dict[str, Any]:
        try:
            return skill_manager.create_skill(body.name, body.description, body.content)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/skills/install-git")
    async def install_skill_git(body: SkillGitInstallRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(skill_manager.install_from_git, body.url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.delete("/api/skills/{name}")
    async def delete_skill_endpoint(name: str) -> dict[str, Any]:
        deleted = skill_manager.delete_skill(name)
        if not deleted:
            raise HTTPException(status_code=404, detail="Skill not found or not editable")
        return {"ok": True, "name": name}

    active_terminal_procs: dict[str, subprocess.Popen[bytes]] = {}

    @app.get("/api/hooks")
    async def list_hooks_endpoint() -> dict[str, Any]:
        return {"hooks": hook_manager.list_hooks()}

    @app.get("/api/hooks/templates")
    async def list_hook_templates_endpoint() -> dict[str, Any]:
        return {"templates": hook_manager.get_templates()}

    @app.put("/api/hooks")
    async def save_hooks_endpoint(body: HooksUpdateRequest) -> dict[str, Any]:
        try:
            saved = hook_manager.save_hooks(body.hooks)
            return {"ok": True, "hooks": saved}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/workflows")
    async def list_workflows_endpoint() -> dict[str, Any]:
        return {"workflows": workflow_manager.list_workflows()}

    @app.post("/api/workflows")
    async def create_workflow_endpoint(body: WorkflowCreateRequest) -> dict[str, Any]:
        try:
            return workflow_manager.create_workflow(body.name, body.description, body.content, body.mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/workflows/{name}")
    async def delete_workflow_endpoint(name: str) -> dict[str, Any]:
        deleted = workflow_manager.delete_workflow(name)
        if not deleted:
            raise HTTPException(status_code=404, detail="Workflow not found or not editable")
        return {"ok": True, "name": name}

    @app.get("/api/automations")
    async def list_automations_endpoint() -> dict[str, Any]:
        return {"automations": memory_store.list_automations()}

    @app.post("/api/automations")
    async def create_automation_endpoint(body: AutomationCreateRequest) -> dict[str, Any]:
        return memory_store.create_automation(
            name=body.name,
            prompt=body.prompt,
            interval_minutes=body.interval_minutes,
            harness_mode=body.harness_mode,
            enabled=body.enabled,
        )

    @app.patch("/api/automations/{automation_id}")
    async def patch_automation_endpoint(automation_id: str, body: AutomationPatchRequest) -> dict[str, Any]:
        updated = memory_store.update_automation(
            automation_id,
            **body.model_dump(exclude_none=True),
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Automation not found")
        return updated

    @app.delete("/api/automations/{automation_id}")
    async def delete_automation_endpoint(automation_id: str) -> dict[str, Any]:
        deleted = memory_store.delete_automation(automation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Automation not found")
        return {"ok": True, "id": automation_id}

    @app.post("/api/automations/{automation_id}/run")
    async def run_automation_now_endpoint(automation_id: str) -> dict[str, Any]:
        try:
            return await automation_scheduler.run_automation_now(automation_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/automations/{automation_id}/runs")
    async def list_automation_runs_endpoint(automation_id: str) -> dict[str, Any]:
        return {"runs": memory_store.list_automation_runs(automation_id)}

    @app.post("/api/terminal/exec")
    async def exec_workspace_terminal(body: TerminalExecRequest) -> dict[str, Any]:
        cmd = body.command.strip()
        if not cmd:
            raise HTTPException(status_code=400, detail="Command cannot be empty")
        cwd_arg = (body.cwd or ".").strip()
        try:
            cwd_target = (
                workspace_manager.root
                if cwd_arg in ("", ".")
                else workspace_manager.resolve_path(cwd_arg)
            )
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not cwd_target.exists() or not cwd_target.is_dir():
            raise HTTPException(status_code=400, detail="Working directory does not exist")
        result = await asyncio.to_thread(_run_subprocess_sync, cmd, str(cwd_target), body.timeout)
        result["cwd"] = workspace_manager.to_rel_posix(cwd_target)
        return result

    @app.post("/api/terminal/stream")
    async def stream_workspace_terminal(body: TerminalExecRequest, request: Request) -> StreamingResponse:
        cmd = body.command.strip()
        if not cmd:
            raise HTTPException(status_code=400, detail="Command cannot be empty")
        cwd_arg = (body.cwd or ".").strip()
        try:
            cwd_target = (
                workspace_manager.root
                if cwd_arg in ("", ".")
                else workspace_manager.resolve_path(cwd_arg)
            )
        except PathTraversalError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not cwd_target.exists() or not cwd_target.is_dir():
            raise HTTPException(status_code=400, detail="Working directory does not exist")

        run_id = uuid.uuid4().hex[:10]
        rel_cwd = workspace_manager.to_rel_posix(cwd_target)

        async def _sse_terminal() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

            def _emit_sync(ev: str, data: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(q.put_nowait, (ev, data))

            def _worker() -> None:
                t0 = time.perf_counter()
                killed = False
                if sys.platform == "win32":
                    argv = [
                        "powershell.exe",
                        "-NoProfile",
                        "-NonInteractive",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-Command",
                        cmd,
                    ]
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                else:
                    argv = ["/bin/sh", "-c", cmd]
                    creationflags = 0

                proc = subprocess.Popen(
                    argv,
                    cwd=str(cwd_target),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
                active_terminal_procs[run_id] = proc
                _emit_sync("start", {"run_id": run_id, "cwd": rel_cwd})

                import threading as _threading

                def _pump(stream: Any, ev_name: str) -> None:
                    if stream is None:
                        return
                    try:
                        while True:
                            chunk = stream.readline()
                            if not chunk:
                                break
                            _emit_sync(ev_name, {"chunk": chunk.decode("utf-8", errors="replace")})
                    except Exception:
                        pass

                t_out = _threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True)
                t_err = _threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True)
                t_out.start()
                t_err.start()
                try:
                    proc.wait(timeout=body.timeout)
                except subprocess.TimeoutExpired:
                    killed = True
                    _kill_process_tree(proc)
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        pass
                finally:
                    t_out.join(timeout=1.5)
                    t_err.join(timeout=1.5)
                    active_terminal_procs.pop(run_id, None)

                exit_code = -1 if killed else int(proc.returncode or 0)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                _emit_sync(
                    "done",
                    {
                        "run_id": run_id,
                        "ok": (not killed) and (exit_code == 0),
                        "exit_code": exit_code,
                        "elapsed_ms": elapsed_ms,
                        "killed": killed,
                    },
                )
                loop.call_soon_threadsafe(q.put_nowait, None)

            worker_fut = asyncio.to_thread(_worker)
            worker_task = asyncio.create_task(worker_fut)
            try:
                while True:
                    if await request.is_disconnected():
                        proc = active_terminal_procs.get(run_id)
                        if proc is not None:
                            _kill_process_tree(proc)
                        break
                    item = await q.get()
                    if item is None:
                        break
                    ev, data = item
                    yield f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            finally:
                try:
                    await worker_task
                except Exception:
                    pass

        return StreamingResponse(
            _sse_terminal(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/terminal/kill/{run_id}")
    async def kill_workspace_terminal(run_id: str) -> dict[str, Any]:
        proc = active_terminal_procs.get(run_id)
        if proc is None:
            return {"ok": False, "killed": False}
        await asyncio.to_thread(_kill_process_tree, proc)
        return {"ok": True, "killed": True, "run_id": run_id}

    @app.get("/api/memory/export")
    async def export_memories_endpoint() -> dict[str, Any]:
        return {"memories": memory_store.export_memories()}

    @app.post("/api/memory/import")
    async def import_memories_endpoint(body: MemoryImportRequest) -> dict[str, Any]:
        added = memory_store.import_memories(body.memories)
        return {"ok": True, "added": added}

    @app.post("/api/images/enhance-prompt")
    async def enhance_image_prompt(body: EnhancePromptRequest) -> dict[str, Any]:
        raw_prompt = body.prompt.strip()
        if not raw_prompt:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty")
        sys_msg = (
            "Rewrite the user's image prompt into a vivid, concrete, photographic/artistic prompt for Qwen-Image-2.1 "
            "(subject, lighting, lens/framing, materials, mood). Keep it under 90 words. Return ONLY the enhanced prompt."
        )
        try:
            parts: list[str] = []
            async for chunk in colab_client.stream_chat_completions(
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": raw_prompt}],
                tools=None,
                temperature=0.7,
                max_tokens=240,
                enable_thinking=False,
            ):
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        parts.append(delta["content"])
            enhanced = "".join(parts).strip()
            return {"ok": True, "prompt": enhanced or raw_prompt}
        except ColabBridgeError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Frontend Static Assets & SPA Fallback
    # ------------------------------------------------------------------

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path == "api" or full_path.startswith("preview/"):
            raise HTTPException(status_code=404, detail="Endpoint not found")

        index_file = dist_dir / "index.html"
        if not dist_dir.exists() or not index_file.exists():
            return JSONResponse(
                {
                    "ok": True,
                    "name": "Qwen Dual-Model Agent Harness",
                    "message": "Backend API is running. Build frontend/dist (`npm run build`) to serve the browser UI.",
                    "api_docs": "/docs",
                }
            )

        if full_path:
            candidate = (dist_dir / full_path).resolve()
            try:
                candidate.relative_to(dist_dir.resolve())
                if candidate.is_file():
                    return FileResponse(candidate)
            except ValueError:
                pass

        return FileResponse(index_file)

    return app


app = create_app(
    config_path=os.environ.get("QWEN_HARNESS_CONFIG_PATH") or None,
    db_path=os.environ.get("QWEN_HARNESS_DB_PATH") or None,
    mcp_config_path=os.environ.get("QWEN_HARNESS_MCP_CONFIG_PATH") or None,
    workspace_root=os.environ.get("QWEN_HARNESS_WORKSPACE") or None,
    connect_mcp_on_startup=os.environ.get("QWEN_HARNESS_CONNECT_MCP", "1").strip() not in ("0", "false", "no"),
    enable_scheduler=os.environ.get("QWEN_HARNESS_ENABLE_SCHEDULER", "1").strip() not in ("0", "false", "no"),
)
