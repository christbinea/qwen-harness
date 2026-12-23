"""Tests for TRELLIS.2-4B 3D Studio (VRAM policy, isolated worker, API & agent tool)."""

from __future__ import annotations

import base64
import importlib.util
import io
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from backend.colab_client import ColabBridgeError, ColabClient
from backend.server import create_app
from backend.tools.image_tools import register_image_tools
from backend.tools.registry import ToolContext, ToolRegistry
from tests.mock_colab_bridge import MockColabBridgeState, MockColabServer, _make_test_glb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GPU_BRIDGE_PATH = PROJECT_ROOT / "colab" / "gpu_bridge.py"


def _load_gpu_bridge():
    mod_name = "colab_gpu_bridge_3d_mod"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, GPU_BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 120, 80)).save(buf, format="PNG")
    return buf.getvalue()


def test_trellis_vram_policy_and_resolution_clamping() -> None:
    mod = _load_gpu_bridge()

    assert mod.should_enable_trellis_low_vram(15360) is True  # T4
    assert mod.should_enable_trellis_low_vram(23034) is True  # L4
    assert mod.should_enable_trellis_low_vram(37999) is True
    assert mod.should_enable_trellis_low_vram(40960) is False  # A100 40GB
    assert mod.should_enable_trellis_low_vram(81920) is False  # A100 80GB

    assert mod.select_trellis_pipeline_type("auto", 23034) == ("1024_cascade", None)
    assert mod.select_trellis_pipeline_type("auto", 15360)[0] == "512"

    clamped, note = mod.select_trellis_pipeline_type("1536_cascade", 15360)
    assert clamped == "512"
    assert note is not None and "clamped" in note.lower()

    l4_ultra, l4_note = mod.select_trellis_pipeline_type("1536", 23034)
    assert l4_ultra == "1536_cascade"
    assert l4_note is not None and "low_vram" in l4_note.lower()

    a100_ultra, a100_note = mod.select_trellis_pipeline_type("1536_cascade", 81920)
    assert a100_ultra == "1536_cascade"
    assert a100_note is None


async def test_isolated_trellis_worker_swap_and_crash_resilience(tmp_path: Path) -> None:
    mod = _load_gpu_bridge()

    glb_b64 = base64.b64encode(_make_test_glb(3)).decode("ascii")
    fake_worker = tmp_path / "fake_trellis_worker.py"
    fake_worker.write_text(
        f'''
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
SECRET = os.environ.get("TRELLIS_WORKER_SECRET", "")
GLB_B64 = {glb_b64!r}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.headers.get("X-Worker-Secret") != SECRET:
            return self._send(403, {{"error": "forbidden"}})
        if self.path == "/health":
            return self._send(200, {{"ready": True, "loading": False, "stage": "ready", "error": None}})
        self._send(404, {{"error": "not found"}})
    def do_POST(self):
        if self.headers.get("X-Worker-Secret") != SECRET:
            return self._send(403, {{"error": "forbidden"}})
        if self.path == "/shutdown":
            self._send(200, {{"ok": True}})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != "/generate":
            return self._send(404, {{"error": "not found"}})
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if req.get("seed") == 999999:
            os._exit(137)
        self._send(200, {{
            "created": 1700000001,
            "model": "microsoft/TRELLIS.2-4B",
            "data": [{{
                "glb_b64": GLB_B64,
                "seed": int(req.get("seed") or 7),
                "pipeline_type": req.get("pipeline_type") or "1024_cascade",
                "texture_size": int(req.get("texture_size") or 2048),
                "decimation_target": int(req.get("decimation_target") or 300000),
                "remesh": bool(req.get("remesh", True)),
                "vertices": 3,
                "faces": 1,
                "size_bytes": 400,
                "elapsed_s": 0.1,
            }}],
        }})

ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
''',
        encoding="utf-8",
    )

    events: list[str] = []

    class _DummyLlama:
        base_url = "http://127.0.0.1:18080"

        def is_process_alive(self) -> bool:
            return False

        def is_healthy_sync(self, timeout: float = 2.0) -> bool:
            return False

        async def is_healthy_async(self, timeout: float = 2.0) -> bool:
            return False

        def stop(self) -> None:
            events.append("llama_stop")

        def start(self) -> str:
            events.append("llama_start")
            return "ok"

    token = "trellis-bridge-secret"
    cfg = mod.BridgeConfig(
        api_key=token,
        vram_total_mb_hint=23034,
        trellis_worker_log_path=str(tmp_path / "trellis.log"),
        trellis_worker_load_timeout_s=15.0,
        trellis_worker_infer_timeout_s=15.0,
    )
    trellis_worker = mod.IsolatedTrellisWorker(
        cfg,
        worker_cmd_factory=lambda port, _sec: [sys.executable, str(fake_worker), str(port)],
    )
    coord = mod.GPUCoordinator(cfg, llama=_DummyLlama(), trellis_engine=trellis_worker)
    app = mod.create_app(cfg, coordinator=coord)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    uvi = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=uvi.run, daemon=True)
    th.start()
    deadline = time.time() + 10.0
    while not uvi.started and time.time() < deadline:
        time.sleep(0.05)
    assert uvi.started

    try:
        base_url = f"http://127.0.0.1:{port}"
        client = ColabClient(base_url=base_url, api_key=token, job_poll_interval=0.05, job_timeout_s=15.0)
        img_b64 = base64.b64encode(_tiny_png_bytes()).decode("ascii")

        # Auth check
        async with httpx.AsyncClient(timeout=5.0) as hc:
            assert (await hc.post(f"{base_url}/v1/3d/jobs", json={"image_b64": img_b64})).status_code == 401

        # End-to-end async 3D generation
        res = await client.generate_3d_from_image(img_b64, seed=42, pipeline_type="1024_cascade")
        raw_glb = base64.b64decode(res["glb_b64"])
        assert raw_glb[:4] == b"glTF"
        assert res["seed"] == 42

        # Status reports active_mode=3d
        st = await client.get_gpu_status()
        assert st["active_mode"] == "3d"
        assert st["trellis_ready"] is True

        # Simulated crash MUST NOT kill bridge
        with pytest.raises(ColabBridgeError):
            await client.generate_3d_from_image(img_b64, seed=999999)

        st2 = await client.get_gpu_status()
        assert st2["ok"] is True
        assert st2["trellis_ready"] is False
    finally:
        trellis_worker.unload()
        uvi.should_exit = True
        th.join(timeout=5.0)


def test_harness_3d_api_endpoints_and_persistence(tmp_path: Path) -> None:
    with MockColabServer(token="mock-3d-token") as srv:
        ws_dir = tmp_path / "ws"
        ws_dir.mkdir()
        app = create_app(
            config_path=tmp_path / "config.json",
            db_path=tmp_path / "harness.db",
            mcp_config_path=tmp_path / "mcp.json",
            workspace_root=ws_dir,
            connect_mcp_on_startup=False,
            enable_scheduler=False,
        )
        with TestClient(app) as client:
            client.put(
                "/api/config",
                json={"colab_base_url": srv.base_url, "colab_api_key": "mock-3d-token"},
            )

            # Submit multipart upload job
            png_bytes = _tiny_png_bytes()
            r_sub = client.post(
                "/api/3d/jobs",
                files={"file": ("input.png", png_bytes, "image/png")},
                data={"pipeline_type": "512", "texture_size": "1024", "seed": "77"},
            )
            assert r_sub.status_code == 202
            job_id = r_sub.json()["job_id"]
            assert r_sub.json().get("source_url")

            # Verify GET /api/3d/jobs lists the job with source_url
            r_jobs = client.get("/api/3d/jobs")
            assert r_jobs.status_code == 200
            jobs_list = r_jobs.json()["jobs"]
            assert any(j["job_id"] == job_id and j.get("source_url") for j in jobs_list)

            # Poll until done
            job_data = {}
            deadline = time.time() + 10.0
            while time.time() < deadline:
                r_poll = client.get(f"/api/3d/jobs/{job_id}")
                assert r_poll.status_code == 200
                job_data = r_poll.json()
                if job_data["status"] == "done":
                    break
                time.sleep(0.05)

            assert job_data["status"] == "done"
            model = job_data["model"]
            assert model["pipeline_type"] == "512"
            assert model["texture_size"] == 1024
            assert model["seed"] == 77
            assert model["source_url"]

            # Verify list endpoint & GLB MIME serving
            r_list = client.get("/api/3d/models")
            assert r_list.status_code == 200
            assert len(r_list.json()["models"]) == 1

            r_raw = client.get(model["url"])
            assert r_raw.status_code == 200
            assert "model/gltf-binary" in r_raw.headers["content-type"]
            assert r_raw.content[:4] == b"glTF"

            # Verify delete endpoint
            r_del = client.delete(f"/api/3d/models/{model['id']}")
            assert r_del.status_code == 200
            assert client.get("/api/3d/models").json()["models"] == []


async def test_image_to_3d_agent_tool(tmp_path: Path) -> None:
    with MockColabServer(token="tool-3d-token") as srv:
        ws_dir = tmp_path / "ws"
        ws_dir.mkdir()
        (ws_dir / "chair.png").write_bytes(_tiny_png_bytes())

        registry = ToolRegistry()
        register_image_tools(registry)
        col_client = ColabClient(base_url=srv.base_url, api_key="tool-3d-token", job_poll_interval=0.05)
        ctx = ToolContext(
            workspace_root=ws_dir,
            colab_client=col_client,
        )
        res = await registry.execute("image_to_3d", {"image_path": "chair.png", "pipeline_type": "512"}, ctx)
        assert res["ok"] is True
        assert res["path"].endswith(".glb")
        assert (ws_dir / res["path"]).read_bytes()[:4] == b"glTF"


def test_trellis_attn_backend_and_import_error_diagnostics(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod = _load_gpu_bridge()

    # Explicit preference wins
    monkeypatch.setenv("ATTN_BACKEND", "xformers")
    assert mod.select_trellis_attn_backend() == "xformers"
    assert mod.select_trellis_attn_backend("flash_attn") == "flash_attn"
    monkeypatch.delenv("ATTN_BACKEND", raising=False)

    # Trellis2Engine.load() surfaces exact missing module name in RuntimeError
    cfg = mod.BridgeConfig(api_key="diag-key", trellis_code_dir=str(tmp_path / "missing_repo"))
    engine = mod.Trellis2Engine(cfg)
    with pytest.raises(RuntimeError) as exc_info:
        engine.load(vram_total_mb=23034)
    msg = str(exc_info.value)
    assert "failed to import" in msg.lower()
    assert "trellis2" in msg.lower()

    # IsolatedTrellisWorker.is_installed() respects explicit installed=False in trellis_info.json
    repo_dir = tmp_path / "TRELLIS.2"
    repo_dir.mkdir()
    monkeypatch.setattr(mod, "_read_json_file", lambda _p: {"installed": False, "repo_dir": str(repo_dir)})
    worker = mod.IsolatedTrellisWorker(mod.BridgeConfig(api_key="diag-key", trellis_code_dir=str(repo_dir)))
    assert worker.is_installed() is False


def test_isolated_trellis_worker_uses_python_bin_from_trellis_info(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mod = _load_gpu_bridge()
    repo_dir = tmp_path / "TRELLIS.2"
    repo_dir.mkdir()
    fake_py = tmp_path / "trellis2_venv" / "bin" / "python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")

    # When python_bin exists, worker resolves to it and reports installed=True
    info_ok = {"installed": True, "repo_dir": str(repo_dir), "python_bin": str(fake_py)}
    monkeypatch.setattr(mod, "_read_json_file", lambda _p: info_ok)
    worker = mod.IsolatedTrellisWorker(mod.BridgeConfig(api_key="venv-key", trellis_code_dir=str(repo_dir)))
    assert worker.is_installed() is True
    assert worker._resolve_worker_python() == str(fake_py)
    assert worker._default_worker_cmd(19999, "sec", info=info_ok)[0] == str(fake_py)

    # When python_bin is missing on disk, falls back to sys.executable and reports is_installed=False
    missing_py = tmp_path / "missing_venv" / "bin" / "python"
    info_missing = {"installed": True, "repo_dir": str(repo_dir), "python_bin": str(missing_py)}
    monkeypatch.setattr(mod, "_read_json_file", lambda _p: info_missing)
    assert worker.is_installed() is False
    assert worker._resolve_worker_python() == sys.executable


def test_trellis_dinov3_fast_fail_and_birefnet_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    import types

    mod = _load_gpu_bridge()
    cfg = mod.BridgeConfig(api_key="hf-test-key", trellis_code_dir=str(tmp_path))
    engine = mod.Trellis2Engine(cfg)

    # 1. BiRefNet override rewrites ckpts/... and replaces gated RMBG-2.0 with ZhengPeng7/BiRefNet
    fake_pipeline_json = tmp_path / "upstream_pipeline.json"
    fake_pipeline_json.write_text(
        json.dumps(
            {
                "name": "Trellis2ImageTo3DPipeline",
                "args": {
                    "models": {
                        "sparse_structure_decoder": "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16",
                        "sparse_structure_flow_model": "ckpts/ss_flow_img_dit_1_3B_64_bf16",
                    },
                    "rembg_model": {"name": "BiRefNet", "args": {"model_name": "briaai/RMBG-2.0"}},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        mod,
        "_check_hf_file_access",
        lambda repo, _fn, _tok="": 403 if repo in ("briaai/RMBG-2.0", "facebook/dinov3-vitl16-pretrain-lvd1689m") else 200,
    )
    fake_hf_hub = types.ModuleType("huggingface_hub")
    fake_hf_hub.hf_hub_download = lambda _repo, _fn, token=None: str(fake_pipeline_json)
    fake_hf_hub.try_to_load_from_cache = lambda _repo, _fn: None
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)

    override_dir = tmp_path / "trellis2_pipeline_override"
    orig_path_cls = mod.Path

    def _patched_path(p):
        if str(p) == "/content/trellis2_pipeline_override":
            return override_dir
        return orig_path_cls(p)

    monkeypatch.setattr(mod, "Path", _patched_path)
    out_dir = engine._prepare_pipeline_source("dummy")
    assert out_dir == str(override_dir)
    saved = json.loads((override_dir / "pipeline.json").read_text(encoding="utf-8"))
    assert saved["args"]["rembg_model"]["args"]["model_name"] == "ZhengPeng7/BiRefNet"
    assert saved["args"]["models"]["sparse_structure_flow_model"] == "microsoft/TRELLIS.2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16"
    assert saved["args"]["models"]["sparse_structure_decoder"] == "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"

    # 2. load() fast-fails immediately with actionable dinov3 URL when HTTP 403
    fake_trellis2 = types.ModuleType("trellis2")
    fake_trellis2_pipelines = types.ModuleType("trellis2.pipelines")
    fake_trellis2_pipelines.Trellis2ImageTo3DPipeline = type("P", (), {"from_pretrained": staticmethod(lambda _s: None)})
    fake_ovoxel = types.ModuleType("o_voxel")
    fake_ovoxel_pp = types.ModuleType("o_voxel.postprocess")
    monkeypatch.setitem(sys.modules, "trellis2", fake_trellis2)
    monkeypatch.setitem(sys.modules, "trellis2.pipelines", fake_trellis2_pipelines)
    monkeypatch.setitem(sys.modules, "o_voxel", fake_ovoxel)
    monkeypatch.setitem(sys.modules, "o_voxel.postprocess", fake_ovoxel_pp)
    monkeypatch.setattr(mod, "_read_json_file", lambda _p: {"attn_backend": "xformers"})

    stages: list[str] = []
    with pytest.raises(RuntimeError) as exc_info:
        engine.load(vram_total_mb=23034, stage_cb=stages.append)
    assert "dinov3-vitl16-pretrain-lvd1689m" in str(exc_info.value)
    assert "Agree and access repository" in str(exc_info.value)
    assert "checking_hf_access" in stages


def test_trellis_generate_handles_numpy_like_glb_arrays_and_scene(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    mod = _load_gpu_bridge()

    class _StrictArray:
        def __init__(self, n: int) -> None:
            self._n = n

        def __len__(self) -> int:
            return self._n

        def __bool__(self) -> bool:
            raise ValueError(
                "The truth value of an array with more than one element is ambiguous. "
                "Use a.any() or a.all()"
            )

    class _FakeTrimesh:
        def __init__(self, v: int, f: int) -> None:
            self.vertices = _StrictArray(v)
            self.faces = _StrictArray(f)

        def export(self, path: str, extension_webp: bool = False) -> None:
            Path(path).write_bytes(_make_test_glb(3))

    # 1. Helper handles Trimesh-like ndarrays and Scene-like geometry dicts without bool()
    assert mod._count_mesh_vertices_faces(_FakeTrimesh(12, 20)) == (12, 20)
    scene_like = types.SimpleNamespace(
        geometry={"a": _FakeTrimesh(5, 4), "b": _FakeTrimesh(7, 16)}
    )
    assert mod._count_mesh_vertices_faces(scene_like) == (12, 20)
    assert mod._count_mesh_vertices_faces(object()) == (0, 0)

    # Optionally check real numpy arrays if numpy is available in the test environment
    try:
        import numpy as np  # type: ignore

        np_mesh = types.SimpleNamespace(
            vertices=np.zeros((12, 3), dtype=np.float32),
            faces=np.zeros((20, 3), dtype=np.int32),
        )
        assert mod._count_mesh_vertices_faces(np_mesh) == (12, 20)
    except ImportError:
        pass

    # 2. Full Trellis2Engine.generate() succeeds with strict ndarray vertices/faces & layout
    fake_mesh = types.SimpleNamespace(
        vertices=_StrictArray(12),
        faces=_StrictArray(20),
        attrs=None,
        coords=None,
        layout={"base_color": slice(0, 3)},
        voxel_size=0.01,
    )
    fake_ovoxel = types.ModuleType("o_voxel")
    fake_ovoxel.postprocess = types.SimpleNamespace(
        to_glb=lambda **_kw: _FakeTrimesh(12, 20)
    )
    monkeypatch.setitem(sys.modules, "o_voxel", fake_ovoxel)
    monkeypatch.setattr(mod, "_release_cuda_memory", lambda: None)

    cfg = mod.BridgeConfig(api_key="glb-array-test", vram_total_mb_hint=23034)
    engine = mod.Trellis2Engine(cfg)
    engine._pipe = types.SimpleNamespace(run=lambda **_kw: [fake_mesh], pbr_attr_layout=None)

    img_b64 = base64.b64encode(_tiny_png_bytes()).decode("ascii")
    res = engine.generate(image_b64=img_b64, seed=123, pipeline_type="1024_cascade")
    item = res["data"][0]
    assert item["vertices"] == 12
    assert item["faces"] == 20
    assert base64.b64decode(item["glb_b64"])[:4] == b"glTF"



