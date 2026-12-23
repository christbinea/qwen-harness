"""Verification suite for colab/Qwen_Harness_Colab_GPU.ipynb and colab/gpu_bridge.py."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = PROJECT_ROOT / "colab"
NOTEBOOK_PATH = COLAB_DIR / "Qwen_Harness_Colab_GPU.ipynb"
GPU_BRIDGE_PATH = COLAB_DIR / "gpu_bridge.py"
BUILD_SCRIPT_PATH = COLAB_DIR / "build_colab_notebook.py"


def _clean_cell_source_for_ast(source: str) -> str:
    """Replace Jupyter cell/line magics (%, !) with safe pass/comments before ast.parse."""
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass  # magic: {stripped}")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _load_notebook() -> dict:
    assert NOTEBOOK_PATH.exists(), f"Missing notebook: {NOTEBOOK_PATH}"
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _all_code_text(nb: dict) -> str:
    parts: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            src = cell.get("source", "")
            parts.append("".join(src) if isinstance(src, list) else str(src))
    return "\n\n".join(parts)


def test_colab_files_exist() -> None:
    assert NOTEBOOK_PATH.is_file(), "Qwen_Harness_Colab_GPU.ipynb is missing"
    assert GPU_BRIDGE_PATH.is_file(), "colab/gpu_bridge.py is missing"
    assert BUILD_SCRIPT_PATH.is_file(), "colab/build_colab_notebook.py is missing"


def test_notebook_valid_nbformat4_and_l4_metadata() -> None:
    nb = _load_notebook()
    assert nb.get("nbformat") == 4, f"Expected nbformat 4, got {nb.get('nbformat')}"
    assert isinstance(nb.get("nbformat_minor"), int) and nb["nbformat_minor"] >= 0
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 3

    metadata = nb.get("metadata", {})
    colab_meta = metadata.get("colab", {})
    assert metadata.get("accelerator") == "GPU" or colab_meta.get("gpuType") == "L4"
    assert colab_meta.get("gpuType") == "L4", f"Expected metadata.colab.gpuType == 'L4', got {colab_meta}"


def test_every_code_cell_and_python_file_parses_cleanly() -> None:
    nb = _load_notebook()
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert code_cells, "Notebook has no code cells"

    for idx, cell in enumerate(code_cells):
        raw = cell.get("source", "")
        src = "".join(raw) if isinstance(raw, list) else str(raw)
        cleaned = _clean_cell_source_for_ast(src)
        try:
            ast.parse(cleaned, filename=f"cell_{idx}")
        except SyntaxError as exc:
            pytest.fail(f"Notebook code cell #{idx} failed ast.parse: {exc}")

    for py_path in (GPU_BRIDGE_PATH, BUILD_SCRIPT_PATH):
        source = py_path.read_text(encoding="utf-8")
        try:
            ast.parse(source, filename=str(py_path))
        except SyntaxError as exc:
            pytest.fail(f"{py_path.name} failed ast.parse: {exc}")


def test_no_port_8080_binding() -> None:
    nb = _load_notebook()
    sources = {
        "notebook": _all_code_text(nb),
        "gpu_bridge.py": GPU_BRIDGE_PATH.read_text(encoding="utf-8"),
    }
    bind_patterns = [
        re.compile(r"--port\s+8080\b"),
        re.compile(r"\bport\s*=\s*8080\b"),
        re.compile(r":8080\b"),
        re.compile(r"['\"]8080['\"]"),
    ]
    for label, text in sources.items():
        for lineno, line in enumerate(text.splitlines(), start=1):
            code_part = line.split("#", 1)[0]
            for pat in bind_patterns:
                assert not pat.search(code_part), (
                    f"{label}:{lineno} binds/references forbidden Colab port 8080: {line.strip()}"
                )


def test_bearer_token_auth_enforced() -> None:
    bridge_text = GPU_BRIDGE_PATH.read_text(encoding="utf-8")
    nb_text = _all_code_text(_load_notebook())
    combined = bridge_text + "\n" + nb_text

    assert "hmac.compare_digest" in bridge_text, "gpu_bridge.py must verify Bearer tokens with hmac.compare_digest"
    assert "Authorization" in bridge_text or "authorization" in bridge_text.lower()
    assert "Bearer" in bridge_text
    assert ("401" in bridge_text) or ("403" in bridge_text)
    assert "cloudflared" in combined.lower(), "Notebook/bridge must set up cloudflared quick tunnel"


def test_both_models_and_all_bridge_endpoints_present() -> None:
    bridge_text = GPU_BRIDGE_PATH.read_text(encoding="utf-8")
    nb_text = _all_code_text(_load_notebook())
    combined = bridge_text + "\n" + nb_text

    # LLM: Qwen4-35B-A3B via llama.cpp b13005 on 18080
    assert "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF" in combined
    assert "b13005" in combined
    assert "18080" in combined
    assert "per_layer_token_embd" in combined

    # Image Gen & Edit: Qwen-Image-2.1-Uncensored-Omni-Quantized
    assert "Qwen-Image-2.1-Uncensored-Omni-Quantized" in combined
    assert "Qwen/Qwen-Image-2.1" in combined or "Qwen-Image-2.1" in combined

    # All required GPU Bridge API endpoints
    required_endpoints = [
        "/api/gpu/status",
        "/api/gpu/mode",
        "/v1/models",
        "/v1/chat/completions",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/images/jobs",
    ]
    for endpoint in required_endpoints:
        assert endpoint in bridge_text, f"Missing required endpoint {endpoint} in colab/gpu_bridge.py"
        assert endpoint in nb_text or "gpu_bridge.py" in nb_text, (
            f"Notebook must embed or write gpu_bridge.py exposing {endpoint}"
        )


def test_vram_management_and_connection_output() -> None:
    bridge_text = GPU_BRIDGE_PATH.read_text(encoding="utf-8")
    nb_text = _all_code_text(_load_notebook())
    combined = bridge_text + "\n" + nb_text

    assert "18000" in combined, "GPU Bridge must listen on port 18000"
    assert "empty_cache" in combined or "gc.collect" in combined, "VRAM cleanup expected when switching models"
    # Final cell prints connection URL + Bearer token
    nb = _load_notebook()
    last_code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    assert last_code_cells
    tail_text = "\n".join(last_code_cells[-2:])
    assert "trycloudflare.com" in tail_text or "tunnel" in tail_text.lower()
    assert "token" in tail_text.lower() or "bearer" in tail_text.lower()


def test_gpu_bridge_runtime_bearer_auth_and_status_contract() -> None:
    """Import colab.gpu_bridge directly and verify 401/403 auth enforcement and status schema."""
    import importlib.util
    from fastapi.testclient import TestClient

    spec = importlib.util.spec_from_file_location("colab_gpu_bridge_mod", GPU_BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules["colab_gpu_bridge_mod"] = mod
    spec.loader.exec_module(mod)

    cfg = mod.BridgeConfig(api_key="unit-test-bearer-secret", vram_total_mb_hint=24576)
    app = mod.create_app(cfg)
    client = TestClient(app)

    # No auth header -> 401
    r_no_auth = client.get("/api/gpu/status")
    assert r_no_auth.status_code == 401

    # Wrong token -> 403
    r_bad_auth = client.get("/api/gpu/status", headers={"Authorization": "Bearer wrong-key"})
    assert r_bad_auth.status_code == 403

    # Valid token -> 200 with exact contract keys
    r_ok = client.get("/api/gpu/status", headers={"Authorization": "Bearer unit-test-bearer-secret"})
    assert r_ok.status_code == 200
    data = r_ok.json()
    for field in (
        "ok",
        "gpu_name",
        "vram_used_mb",
        "vram_total_mb",
        "gpu_util",
        "active_mode",
        "llm_model",
        "image_model",
        "llm_ready",
        "image_ready",
    ):
        assert field in data, f"Missing field {field} in /api/gpu/status"
    assert data["ok"] is True

    r_models = client.get("/v1/models", headers={"Authorization": "Bearer unit-test-bearer-secret"})
    assert r_models.status_code == 200
    model_ids = [m["id"] for m in r_models.json()["data"]]
    assert any("qwen4" in mid.lower() for mid in model_ids)
    assert any("qwen-image" in mid.lower() for mid in model_ids)

    # Async /v1/images/jobs also enforces Bearer auth
    assert client.post("/v1/images/jobs", json={"kind": "generate", "prompt": "test"}).status_code == 401
    assert client.get("/v1/images/jobs/doesnotexist").status_code == 401
    assert (
        client.get(
            "/v1/images/jobs/doesnotexist",
            headers={"Authorization": "Bearer unit-test-bearer-secret"},
        ).status_code
        == 404
    )


def _load_gpu_bridge_module():
    import importlib.util
    import sys

    mod_name = "colab_gpu_bridge_mod"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, GPU_BRIDGE_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_l4_vram_uses_4bit_nf4_text_encoder_without_cpu_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify <38000 MiB (L4 24GB & T4 15GB) quantizes Qwen3VL text_encoder to 4-bit NF4
    and NEVER calls enable_model_cpu_offload() or .to('cuda') on 4-bit bnb modules.
    """
    import types

    mod = _load_gpu_bridge_module()

    # Threshold checks
    assert mod.should_quantize_text_encoder(23034) is True  # L4 24GB
    assert mod.should_quantize_text_encoder(15360) is True  # T4 15GB
    assert mod.should_quantize_text_encoder(37999) is True
    assert mod.should_quantize_text_encoder(38000) is False  # A100 40GB+
    assert mod.should_quantize_text_encoder(81920) is False  # A100 80GB

    recorded: dict[str, object] = {
        "bnb_cfg": None,
        "te_kwargs": None,
        "tx_kwargs": None,
        "cpu_offload_called": False,
        "pipe_to_called": False,
        "tx_to_called": False,
        "te_to_called": False,
        "vae_to_calls": [],
        "lora_to_calls": [],
    }

    class _FakeModule:
        def __init__(self, name: str, quantized: bool = False) -> None:
            self.name = name
            self.is_loaded_in_4bit = quantized

        def to(self, *args, **kwargs):
            if self.name == "transformer":
                recorded["tx_to_called"] = True
            elif self.name == "text_encoder":
                recorded["te_to_called"] = True
            elif self.name == "vae":
                recorded["vae_to_calls"].append((args, kwargs))
            elif "lora_" in self.name:
                recorded["lora_to_calls"].append((args, kwargs))
            return self

        def named_modules(self):
            if self.name == "transformer":
                return [("attn.lora_A", _FakeModule("attn.lora_A", quantized=False))]
            return []

    class _FakeScheduler:
        config = {"shift_terminal": 0.02}

        @classmethod
        def from_config(cls, cfg, **overrides):
            inst = cls()
            inst.config = {**cfg, **overrides}
            return inst

    class _FakePipe:
        def __init__(self, transformer, text_encoder) -> None:
            self.transformer = transformer
            self.text_encoder = text_encoder
            self.vae = _FakeModule("vae", quantized=False)
            self.scheduler = _FakeScheduler()

        def load_lora_weights(self, *args, **kwargs) -> None:
            pass

        def enable_model_cpu_offload(self, *args, **kwargs) -> None:
            recorded["cpu_offload_called"] = True
            raise AssertionError("enable_model_cpu_offload must NEVER be called on 4-bit bnb modules!")

        def to(self, *args, **kwargs):
            recorded["pipe_to_called"] = True
            raise AssertionError("pipe.to('cuda') must NEVER be called on 4-bit bnb modules!")

    class _FakeTransformerCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            recorded["tx_kwargs"] = dict(kwargs)
            return _FakeModule("transformer", quantized=True)

    class _FakeTextEncoderCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            recorded["te_kwargs"] = dict(kwargs)
            return _FakeModule("text_encoder", quantized=True)

    class _FakePipeCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return _FakePipe(kwargs["transformer"], kwargs.get("text_encoder"))

    class _FakeBnbConfig:
        def __init__(self, **kwargs) -> None:
            recorded["bnb_cfg"] = dict(kwargs)

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        is_bf16_supported=lambda: True,
        empty_cache=lambda: None,
        synchronize=lambda: None,
    )
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.FlowMatchEulerDiscreteScheduler = _FakeScheduler
    fake_diffusers.QwenImage21Pipeline = _FakePipeCls
    fake_diffusers.QwenImage21Transformer2DModel = _FakeTransformerCls

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.BitsAndBytesConfig = _FakeBnbConfig
    fake_transformers.Qwen3VLForConditionalGeneration = _FakeTextEncoderCls

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = mod.BridgeConfig(
        api_key="l4-test-key",
        image_transformer_subfolder=mod.IMAGE_SUBFOLDER_NF4,
        vram_total_mb_hint=23034,
    )
    engine = mod.QwenImageEngine(cfg)
    engine.load(vram_total_mb=23034)

    assert recorded["bnb_cfg"] is not None
    assert recorded["bnb_cfg"]["load_in_4bit"] is True
    assert recorded["bnb_cfg"]["bnb_4bit_quant_type"] == "nf4"
    assert recorded["te_kwargs"]["device_map"] == {"": 0}
    assert recorded["tx_kwargs"]["device_map"] == {"": 0}
    assert recorded["cpu_offload_called"] is False
    assert recorded["pipe_to_called"] is False
    assert recorded["tx_to_called"] is False
    assert recorded["te_to_called"] is False
    assert len(recorded["vae_to_calls"]) == 1
    assert len(recorded["lora_to_calls"]) == 1


async def test_isolated_worker_crash_resilience_and_colab_client_async_jobs(tmp_path: Path) -> None:
    """Spawn a real child subprocess image worker via IsolatedImageWorker and verify:
    1. Bridge async /v1/images/jobs integrates end-to-end with backend.colab_client.ColabClient
       for both generate_image and edit_image.
    2. When the child worker hard-crashes (exit 137 / simulated OOM kill), gpu_bridge.py stays
       100% online, reports image_ready=False, returns a clean error JSON, and auto-recovers
       with a fresh worker on the next request.
    """
    import base64
    import io
    import socket
    import sys
    import threading
    import time

    import httpx
    import uvicorn
    from PIL import Image

    from backend.colab_client import ColabBridgeError, ColabClient

    mod = _load_gpu_bridge_module()

    # Tiny standalone child worker matching gpu_bridge.py --image-worker protocol
    fake_worker_script = tmp_path / "fake_image_worker.py"
    fake_worker_script.write_text(
        '''
import base64, io, json, os, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image

PORT = int(sys.argv[1])
SECRET = os.environ.get("IMAGE_WORKER_SECRET", "")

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
            return self._send(403, {"error": "forbidden"})
        if self.path == "/health":
            return self._send(200, {"ready": True, "loading": False, "stage": "ready", "error": None})
        self._send(404, {"error": "not found"})
    def do_POST(self):
        if self.headers.get("X-Worker-Secret") != SECRET:
            return self._send(403, {"error": "forbidden"})
        if self.path == "/shutdown":
            self._send(200, {"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path != "/generate":
            return self._send(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        if "SIMULATE_OOM_KILL" in str(req.get("prompt", "")):
            os._exit(137)
        w = int(req.get("width") or 128)
        h = int(req.get("height") or 128)
        seed = int(req.get("seed") or 55)
        color = (40, 110, 95) if req.get("images_b64") else (190, 90, 50)
        img = Image.new("RGB", (w, h), color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        self._send(200, {
            "created": 1700000001,
            "data": [{"b64_json": b64, "seed": seed, "width": w, "height": h, "elapsed_s": 0.05}],
        })

srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
srv.serve_forever()
''',
        encoding="utf-8",
    )

    class _DummyLlama:
        def __init__(self) -> None:
            self.base_url = "http://127.0.0.1:18080"

        def is_process_alive(self) -> bool:
            return False

        def is_healthy_sync(self, timeout: float = 2.0) -> bool:
            return False

        async def is_healthy_async(self, timeout: float = 2.0) -> bool:
            return False

        def stop(self) -> None:
            pass

        def start(self) -> str:
            return "dummy"

    token = "real-bridge-async-secret"
    cfg = mod.BridgeConfig(
        api_key=token,
        vram_total_mb_hint=23034,
        image_worker_log_path=str(tmp_path / "worker.log"),
        image_worker_load_timeout_s=15.0,
        image_worker_infer_timeout_s=15.0,
    )
    worker = mod.IsolatedImageWorker(
        cfg,
        worker_cmd_factory=lambda port, _secret: [sys.executable, str(fake_worker_script), str(port)],
    )
    coord = mod.GPUCoordinator(cfg, llama=_DummyLlama(), image_engine=worker)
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

        # 1. Real ColabClient -> real gpu_bridge.py POST /v1/images/jobs -> poll -> done (generate)
        gen = await client.generate_image(prompt="Limestone studio", width=128, height=128, seed=701)
        assert gen["seed"] == 701
        with Image.open(io.BytesIO(base64.b64decode(gen["b64_json"]))) as im:
            assert im.format == "PNG"
            assert im.size == (128, 128)

        # 2. Edit via real async /v1/images/jobs
        edited = await client.edit_image(prompt="Dusk tint", image_b64=gen["b64_json"], width=128, height=128, seed=702)
        assert edited["seed"] == 702
        assert edited["b64_json"] != gen["b64_json"]

        # 3. Simulated child worker OOM crash (exit 137) MUST NOT kill bridge!
        with pytest.raises(ColabBridgeError) as exc_info:
            await client.generate_image(prompt="SIMULATE_OOM_KILL crash now", width=128, height=128)
        assert "137" in str(exc_info.value) or "crashed" in str(exc_info.value).lower()

        # Bridge is STILL 100% online and cleanly reports image_ready=False
        async with httpx.AsyncClient(timeout=5.0) as hc:
            st = await hc.get(f"{base_url}/api/gpu/status", headers={"Authorization": f"Bearer {token}"})
        assert st.status_code == 200
        assert st.json()["ok"] is True
        assert st.json()["image_ready"] is False

        # 4. Next request automatically spawns a fresh worker and succeeds cleanly
        recovered = await client.generate_image(prompt="Fresh recovery render", width=128, height=128, seed=703)
        assert recovered["seed"] == 703
    finally:
        worker.unload()
        uvi.should_exit = True
        th.join(timeout=5.0)


def test_notebook_cell4_supervisor_and_cell5_autostart() -> None:
    """Verify Cell 4 deploys an auto-restart bridge_supervisor.py loop and Cell 5 verifies
    and auto-starts the local GPU Bridge before launching cloudflared.
    """
    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    assert len(code_cells) >= 5, f"Expected at least 5 code cells, got {len(code_cells)}"

    cell4_trellis = code_cells[3]
    cell5_bridge = code_cells[4]
    cell6_harness = code_cells[5]

    # Cell 5 (GPU Bridge): supervisor script written, launched, and contains restart loop
    assert "bridge_supervisor.py" in cell5_bridge
    assert "SUPERVISOR_SRC" in cell5_bridge
    assert "while not _stopping" in cell5_bridge
    assert "gpu_bridge.py" in cell5_bridge

    # Extract SUPERVISOR_SRC string literal from Cell 5 AST and verify it parses cleanly too
    tree = ast.parse(_clean_cell_source_for_ast(cell5_bridge))
    sup_src = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "SUPERVISOR_SRC" and isinstance(node.value, ast.Constant):
                    sup_src = str(node.value.value)
    assert sup_src is not None, "Could not extract SUPERVISOR_SRC constant from Cell 5"
    ast.parse(sup_src, filename="bridge_supervisor.py")

    # Cell 4 (TRELLIS.2) must run before Cell 5 (GPU Bridge) for 1-click Run All
    assert "microsoft/TRELLIS.2-4B" in cell4_trellis

    # Cell 6 (Full Harness): checks /api/gpu/status before launching tunnel and auto-starts bridge/supervisor if down
    assert "/api/gpu/status" in cell6_harness
    assert "_check_local_bridge" in cell6_harness
    assert "bridge_supervisor.py" in cell6_harness
    assert "harness_tunnel_runner.py" in cell6_harness
    assert cell6_harness.index("_check_local_bridge") < cell6_harness.index("harness_tunnel_runner.py"), (
        "Cell 6 must verify/auto-start local GPU bridge before starting public tunnel"
    )


def test_long_context_ladder_kv_quant_and_status_ctx_size() -> None:
    """Verify -np 1, -ctk q4_0 -ctv q4_0, VRAM-tiered long context ladder, and llm_ctx_size."""
    from fastapi.testclient import TestClient

    mod = _load_gpu_bridge_module()

    # 1. VRAM-tiered context ladder
    assert mod.select_llm_ctx_ladder(40960) == [131072, 65536, 32768]
    assert mod.select_llm_ctx_ladder(23034) == [65536, 32768, 16384]
    assert mod.select_llm_ctx_ladder(15360) == [32768, 16384, 8192]

    # 2. LlamaServerManager launch profiles use -np 1, -fa on, -ctk q4_0, -ctv q4_0
    cfg_l4 = mod.BridgeConfig(
        api_key="ctx-test-key",
        vram_total_mb_hint=23034,
        llama_ctx_size=65536,
        llama_bin="/content/llama-server",
        llama_model_path="/content/model.gguf",
    )
    mgr = mod.LlamaServerManager(cfg_l4)
    profiles = mgr._build_launch_profiles()
    assert len(profiles) >= 3
    first_cmd = profiles[0][2]
    assert "-np" in first_cmd and first_cmd[first_cmd.index("-np") + 1] == "1"
    assert "-fa" in first_cmd and first_cmd[first_cmd.index("-fa") + 1] == "on"
    assert "-ctk" in first_cmd and first_cmd[first_cmd.index("-ctk") + 1] == "q4_0"
    assert "-ctv" in first_cmd and first_cmd[first_cmd.index("-ctv") + 1] == "q4_0"
    ctx_values = [int(cmd[cmd.index("-c") + 1]) for _, _ctx, cmd in profiles if "-c" in cmd]
    assert 65536 in ctx_values and 32768 in ctx_values and 16384 in ctx_values

    # 3. GET /api/gpu/status exposes llm_ctx_size
    app = mod.create_app(cfg_l4)
    client = TestClient(app)
    resp = client.get("/api/gpu/status", headers={"Authorization": "Bearer ctx-test-key"})
    assert resp.status_code == 200
    status_data = resp.json()
    assert isinstance(status_data.get("llm_ctx_size"), int)
    assert status_data["llm_ctx_size"] == 65536

    # 4. Notebook Cell 3 includes -np 1, q4_0 KV cache, tiered ctx ladder, and server_info ctx_size
    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    cell3 = code_cells[2]
    for marker in ("-np", "q4_0", "131072", "65536", "32768", "ctx_size"):
        assert marker in cell3, f"Cell 3 missing expected long-context marker: {marker}"


def test_t4_low_vram_te_offload_vae_slicing_clamp_and_oom_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify T4 (< 18000 MiB) path frees/offloads text_encoder before denoising,
    enables VAE slicing (not tiling), clamps resolution, retries once at 0.75x on OOM,
    and returns a clean T4 error message if retry also OOMs.
    """
    import types
    from contextlib import nullcontext
    from PIL import Image

    mod = _load_gpu_bridge_module()

    # Resolution clamp helper checks
    dw, dh, dnote = mod.clamp_resolution_for_vram(None, None, 15360)
    assert (dw, dh) == (768, 768)
    assert dnote is not None and "768x768" in dnote

    cw, ch, cnote = mod.clamp_resolution_for_vram(1344, 1344, 15360)
    assert cw is not None and ch is not None and cw * ch <= 1024 * 1024
    assert cnote is not None and "clamped" in cnote.lower()

    class _FakeCudaOOM(RuntimeError):
        pass

    state = {
        "vae_slicing": False,
        "vae_tiling": False,
        "attn_slicing": False,
        "empty_cache_calls": 0,
        "encode_prompt_calls": 0,
        "te_present_during_denoise": [],
        "pipe_call_sizes": [],
        "oom_remaining": 0,
    }

    class _FakeVae:
        def to(self, *a, **kw):
            return self

        def enable_slicing(self) -> None:
            state["vae_slicing"] = True

        def enable_tiling(self) -> None:
            state["vae_tiling"] = True
            raise AssertionError("VAE tiling must NOT be enabled (causes streaks)!")

    class _FakeModule:
        def __init__(self, quantized: bool = True) -> None:
            self.is_loaded_in_4bit = quantized

        def to(self, *a, **kw):
            return self

        def named_modules(self):
            return []

    class _FakeScheduler:
        config = {"shift_terminal": 0.02}

        @classmethod
        def from_config(cls, cfg, **overrides):
            inst = cls()
            inst.config = {**cfg, **overrides}
            return inst

    class _FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device

        def manual_seed(self, seed: int):
            self.seed = seed
            return self

    class _FakePipe:
        def __init__(self, transformer, text_encoder) -> None:
            self.transformer = transformer
            self.text_encoder = text_encoder
            self.vae = _FakeVae()
            self.scheduler = _FakeScheduler()

        def load_lora_weights(self, *a, **kw) -> None:
            pass

        def enable_attention_slicing(self, *a, **kw) -> None:
            state["attn_slicing"] = True

        def encode_prompt(self, prompt: str, device: str = "cuda"):
            state["encode_prompt_calls"] += 1
            assert self.text_encoder is not None, "text_encoder must be loaded during encode_prompt"
            return ("fake_prompt_embeds", "fake_mask")

        def __call__(self, **kwargs):
            state["te_present_during_denoise"].append(self.text_encoder is not None)
            w = int(kwargs.get("width") or 768)
            h = int(kwargs.get("height") or 768)
            state["pipe_call_sizes"].append((w, h))
            if state["oom_remaining"] > 0:
                state["oom_remaining"] -= 1
                raise _FakeCudaOOM("CUDA out of memory. Tried to allocate 2.01 GiB.")
            return types.SimpleNamespace(images=[Image.new("RGB", (w, h), (120, 140, 130))])

    class _FakeTransformerCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return _FakeModule(quantized=True)

    class _FakeTextEncoderCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return _FakeModule(quantized=True)

    class _FakePipeCls:
        @classmethod
        def from_pretrained(cls, repo, **kwargs):
            return _FakePipe(kwargs["transformer"], kwargs.get("text_encoder"))

    class _FakeBnbConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    def _empty_cache() -> None:
        state["empty_cache_calls"] += 1

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.float16 = "fp16"
    fake_torch.Generator = _FakeGenerator
    fake_torch.inference_mode = lambda: nullcontext()
    fake_torch.cuda = types.SimpleNamespace(
        OutOfMemoryError=_FakeCudaOOM,
        is_available=lambda: True,
        is_bf16_supported=lambda: False,
        empty_cache=_empty_cache,
        synchronize=lambda: None,
    )
    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.FlowMatchEulerDiscreteScheduler = _FakeScheduler
    fake_diffusers.QwenImage21Pipeline = _FakePipeCls
    fake_diffusers.QwenImage21Transformer2DModel = _FakeTransformerCls

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.BitsAndBytesConfig = _FakeBnbConfig
    fake_transformers.Qwen3VLForConditionalGeneration = _FakeTextEncoderCls

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    cfg = mod.BridgeConfig(
        api_key="t4-test-key",
        image_transformer_subfolder=mod.IMAGE_SUBFOLDER_NF4,
        vram_total_mb_hint=15360,
    )
    engine = mod.QwenImageEngine(cfg)
    engine.load(vram_total_mb=15360)

    assert state["vae_slicing"] is True
    assert state["vae_tiling"] is False
    assert state["attn_slicing"] is True

    # 1. Normal T4 generation: TE released before denoising + clamped resolution
    res1 = engine.generate(prompt="T4 courtyard", width=1344, height=1344, seed=11)
    assert state["encode_prompt_calls"] == 1
    assert state["te_present_during_denoise"][-1] is False, "text_encoder must be freed BEFORE denoising on T4"
    assert state["empty_cache_calls"] >= 1
    assert res1["data"][0]["width"] * res1["data"][0]["height"] <= 1024 * 1024
    assert "note" in res1 and "clamped" in res1["note"].lower()

    # 2. Single OOM -> clears cache + retries once at 0.75x resolution and succeeds
    state["pipe_call_sizes"].clear()
    state["oom_remaining"] = 1
    res2 = engine.generate(prompt="T4 OOM recover", width=1024, height=1024, seed=12)
    assert len(state["pipe_call_sizes"]) == 2
    assert state["pipe_call_sizes"][0] == (1024, 1024)
    assert state["pipe_call_sizes"][1] == (768, 768)
    assert "0.75" in res2.get("note", "") or "768x768" in res2.get("note", "")

    # 3. Double OOM (retry also OOMs) -> raises clean T4 error message (no raw traceback)
    state["pipe_call_sizes"].clear()
    state["oom_remaining"] = 2
    with pytest.raises(RuntimeError) as exc_info:
        engine.generate(prompt="T4 persistent OOM", width=1024, height=1024, seed=13)
    assert str(exc_info.value) == mod.T4_OOM_CLEAN_MESSAGE
    assert len(state["pipe_call_sizes"]) == 2


def test_cell2_supports_split_gguf_shards() -> None:
    """Verify Cell 2 resolves split GGUF shards (-00001-of-00002.gguf) and writes model_files."""
    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    assert len(code_cells) >= 2
    cell2 = code_cells[1]
    ast.parse(_clean_cell_source_for_ast(cell2), filename="cell_2_download")

    for marker in (
        "resolve_gguf_shards",
        "list_repo_files",
        "-00001-of-00002.gguf",
        "-00002-of-00002.gguf",
        "hf_hub_download",
        '"model_files"',
        '"model_path"',
    ):
        assert marker in cell2, f"Cell 2 missing split-GGUF marker: {marker}"


def test_cell7_installs_trellis2_and_bridge_exposes_3d_endpoints() -> None:
    """Verify Cell 4 (index 3) installs & pre-caches microsoft/TRELLIS.2-4B and gpu_bridge exposes /v1/3d/jobs."""
    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    assert len(code_cells) == 6, f"Expected exactly 6 code cells, got {len(code_cells)}"
    cell4_trellis = code_cells[3]
    ast.parse(_clean_cell_source_for_ast(cell4_trellis), filename="cell_4_trellis")

    for marker in (
        "microsoft/TRELLIS.2-4B",
        "TRELLIS.2.git",
        "o_voxel",
        "HF_TOKEN",
        "trellis_info.json",
        "libeigen3-dev",
        "utils3d",
        "CuMesh",
        "FlexGEMM",
        "nvdiffrast",
        "ALL_TRELLIS2_IMPORTS_OK",
        "attn_backend",
        "pozzettiandrea.github.io/cuda-wheels",
        "cumesh-latest",
        "flex_gemm-latest",
        "o_voxel-latest",
        "flash_attn-latest",
        "autotune_cache.json",
        '"-v"',
        "MAX_JOBS",
        "trellis2_venv",
        "python_bin",
        "transformers==4.57.3",
        "PRECACHE_TRELLIS2_WEIGHTS = True",
        "ZhengPeng7/BiRefNet",
        "dinov3-vitl16-pretrain-lvd1689m",
    ):
        assert marker in cell4_trellis, f"Cell 4 (TRELLIS.2) missing expected marker: {marker}"

    bridge_text = GPU_BRIDGE_PATH.read_text(encoding="utf-8")
    for marker in (
        "IsolatedTrellisWorker",
        "Trellis2Engine",
        "/v1/3d/jobs",
        "/v1/3d/generations",
        "--trellis-worker",
        "microsoft/TRELLIS.2-4B",
        "_resolve_worker_python",
    ):
        assert marker in bridge_text, f"gpu_bridge.py missing 3D marker: {marker}"


def test_cell7_wheel_matcher_respects_torch_boundary() -> None:
    """Verify Cell 7's _pick_matching_wheel_urls handles %2B, boundaries, and CUDA major fallback."""
    import re as _re
    import urllib.parse as _urlparse

    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    cell4_src = code_cells[3]
    tree = ast.parse(_clean_cell_source_for_ast(cell4_src), filename="cell_4_trellis")
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_pick_matching_wheel_urls"
    )
    fn_src = ast.get_source_segment(cell4_src, fn_node)
    assert fn_src is not None
    ns: dict[str, object] = {"re": _re, "urllib": type("_U", (), {"parse": _urlparse})()}
    exec(fn_src, ns)  # noqa: S102
    pick = ns["_pick_matching_wheel_urls"]

    base = "https://github.com/PozzettiAndrea/cuda-wheels/releases/download/o_voxel-latest/"
    urls = [
        base + "o_voxel-0.0.1%2Bcu126torch2.10-cp312-cp312-manylinux_2_34_x86_64.manylinux_2_35_x86_64.whl",
        base + "o_voxel-0.0.1%2Bcu126torch2.1-cp312-cp312-manylinux_2_35_x86_64.whl",
        base + "o_voxel-0.0.1%2Bcu124torch2.10-cp312-cp312-manylinux_2_35_x86_64.whl",
        base + "o_voxel-0.0.1%2Bcu128torch2.10-cp312-cp312-manylinux_2_35_x86_64.whl",
        base + "o_voxel-0.0.1%2Bcu130torch2.10-cp312-cp312-manylinux_2_35_x86_64.whl",
        base + "o_voxel-0.0.1%2Bcu126torch2.10-cp312-cp312-win_amd64.whl",
        base + "o_voxel-0.0.1%2Bcu126torch2.10-cp311-cp311-manylinux_2_35_x86_64.whl",
    ]

    # Exact torch2.1 must NOT match torch2.10
    matched_21 = pick(urls, "cp312", "cu126", "2.1")
    assert matched_21 == [urls[1]]

    # Exact cu126torch2.10 ranked first; cu124 (<=126) before cu128 (>126); cu130/win/cp311 excluded
    matched_210 = pick(urls, "cp312", "cu126", "2.10")
    assert matched_210 == [urls[0], urls[2], urls[3]]
    assert urls[4] not in matched_210
    assert urls[5] not in matched_210
    assert urls[6] not in matched_210


def test_harness_cors_wraps_auth_errors_and_cell6_hardened(tmp_path: Path) -> None:
    """Ensure CORSMiddleware is outermost (covers 401/OPTIONS/200) and Cell 6 verifies live CORS."""
    from fastapi.testclient import TestClient
    from backend.server import create_app

    app = create_app(
        config_path=tmp_path / "config.json",
        db_path=tmp_path / "harness.db",
        mcp_config_path=tmp_path / "mcp.json",
        workspace_root=tmp_path / "ws",
        connect_mcp_on_startup=False,
        enable_scheduler=False,
        access_token="cors-test-secret",
    )
    origin = "https://christbinea.github.io"
    with TestClient(app) as client:
        r_opt = client.options(
            "/api/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        assert r_opt.status_code == 200
        assert r_opt.headers.get("access-control-allow-origin") == "*"

        r_401 = client.get("/api/health", headers={"Origin": origin})
        assert r_401.status_code == 401
        assert r_401.headers.get("access-control-allow-origin") == "*"

        r_200 = client.get(
            "/api/health",
            headers={"Origin": origin, "Authorization": "Bearer cors-test-secret"},
        )
        assert r_200.status_code == 200
        assert r_200.headers.get("access-control-allow-origin") == "*"

    nb = _load_notebook()
    code_cells = [
        "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    ]
    assert len(code_cells) == 6
    cell6 = code_cells[5]
    ast.parse(_clean_cell_source_for_ast(cell6), filename="cell_6_harness")
    for marker in (
        'TUNNEL_PROVIDER = "gradio"',
        "frpc_linux_amd64",
        "api.gradio.app/v2/tunnel-request",
        "gradio\\.live",
        "pinggy\\.net",
        "nokey@localhost.run",
        "allowpreflight=True",
        "cloudflared-linux-amd64",
        "pyngrok",
        "harness_tunnel_runner.py",
        "--protocol",
        "http2",
        "access-control-allow-origin",
        "beautifulsoup4",
        "qrcode",
        "_check_local_bridge",
    ):
        assert marker in cell6, f"Cell 6 missing reliability marker: {marker}"





