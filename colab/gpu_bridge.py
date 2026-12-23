"""Unified FastAPI GPU Bridge for Qwen Harness on Google Colab.

Hosts both uncensored models behind a single Bearer-authenticated HTTP service
bound strictly to 127.0.0.1:18000 (fronted by a cloudflared quick tunnel):

1. LLM: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF via private llama-server
   (ggml-org/llama.cpp b13005 CUDA 12.8 on 127.0.0.1:18080).
2. Image Gen & Editing: chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized
   (quantized transformer + 4-step Turbo LoRA on top of Qwen/Qwen-Image-2.1
   text encoder, processor, and VAE via Diffusers QwenImage21Pipeline),
   isolated inside a dedicated child worker subprocess so:
   - Unloading/switching to LLM kills the worker and lets the OS reclaim 100%
     of GPU VRAM immediately.
   - Any PyTorch/CUDA OOM or worker crash NEVER crashes gpu_bridge.py (zero
     Cloudflare 502 disconnects); the bridge stays online and returns a clean
     error response.

Smart VRAM management:
- On GPUs with < 38 GB VRAM (Colab L4 24 GB & T4 15 GB), quantizes the
  Qwen3VLForConditionalGeneration text encoder to 4-bit NF4 (BitsAndBytesConfig)
  alongside the NF4-bnb transformer (~10 GB total resident VRAM), placing all
  components directly on CUDA without calling enable_model_cpu_offload() on
  4-bit bitsandbytes modules.
- On GPUs with < 48 GB VRAM (L4 24 GB, A100 40 GB, T4 15 GB), automatically
  stops llama-server + frees CUDA memory before spawning the image worker, and
  kills the image worker before restarting llama-server.
- On GPUs with >= 48 GB VRAM (A100 80 GB, H100 80 GB), supports keeping both
  models resident simultaneously ("both" mode).

Cloudflare-timeout-proof async jobs:
- POST /v1/images/jobs -> 202 {"job_id", "status": "queued", "stage": "queued"}
- GET  /v1/images/jobs/{job_id} -> {"job_id", "status", "stage", "result", "error"}
- Synchronous POST /v1/images/generations and POST /v1/images/edits remain
  supported for direct callers and backwards compatibility.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import hmac
import io
import json
import logging
import math
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Literal

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

logger = logging.getLogger("qwen_gpu_bridge")
logging.basicConfig(
    level=os.environ.get("BRIDGE_LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Constants & Defaults
# ---------------------------------------------------------------------------

DEFAULT_BRIDGE_HOST = "127.0.0.1"
DEFAULT_BRIDGE_PORT = 18000
DEFAULT_LLAMA_PORT = 18080
DEFAULT_BOTH_MODE_MIN_VRAM_MB = 48000
LOW_VRAM_QUANTIZE_TE_THRESHOLD_MB = 38000
T4_LOW_VRAM_THRESHOLD_MB = 18000
T4_DEFAULT_RESOLUTION = 768
T4_MAX_PIXELS = 1024 * 1024
T4_OOM_CLEAN_MESSAGE = (
    "GPU out of memory on T4 — try a smaller frame size or switch the Colab runtime to L4"
)

LLM_ALIAS = "qwen4-35b-a3b-uncensored"
IMAGE_MODEL_ID = "qwen-image-2.1-uncensored-omni"
IMAGE_BASE_REPO = "Qwen/Qwen-Image-2.1"
IMAGE_QUANT_REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
IMAGE_TURBO_LORA = "chatrlabs-omni-turbo-4step-fp32.safetensors"
IMAGE_SUBFOLDER_FP8 = "qwen-image-2.1-step90000-FP8-torchao"
IMAGE_SUBFOLDER_NF4 = "qwen-image-2.1-step90000-NF4-bnb"
IMAGE_SUBFOLDER_BF16 = "qwen-image-2.1-step90000-BF16"

TRELLIS_MODEL_ID = "trellis2-4b"
TRELLIS_REPO_ID = "microsoft/TRELLIS.2-4B"
TRELLIS_LOCAL_REPO_DIR = "/content/TRELLIS.2"
TRELLIS_T4_OOM_CLEAN_MESSAGE = (
    "GPU out of memory on T4 — try 512^3 resolution or switch the Colab runtime to L4 (24 GB) / A100"
)


def _read_json_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", p, exc)
    return {}


def select_llm_quant(vram_total_mb: int) -> str:
    """Auto-select Qwen4-35B-A3B GGUF quantization for the detected GPU VRAM."""
    if vram_total_mb >= 38000:
        return "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
    if vram_total_mb >= 21000:
        return "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"
    return "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"


def select_llm_ctx_ladder(vram_total_mb: int) -> list[int]:
    """Return progressive context-window ladder for the detected GPU VRAM."""
    if vram_total_mb >= 38000:
        return [131072, 65536, 32768]
    if vram_total_mb >= 21000:
        return [65536, 32768, 16384]
    return [32768, 16384, 8192]


def is_t4_low_vram(vram_total_mb: int) -> bool:
    """Return True for <= 16 GB class GPUs (e.g. Colab T4 14.56 GiB)."""
    return 0 < vram_total_mb < T4_LOW_VRAM_THRESHOLD_MB


def clamp_resolution_for_vram(
    width: int | None,
    height: int | None,
    vram_total_mb: int,
    *,
    is_edit: bool = False,
) -> tuple[int | None, int | None, str | None]:
    """Clamp / default output resolution on T4 (< 18 GB VRAM) to <= 1024x1024 total pixels."""
    if not is_t4_low_vram(vram_total_mb):
        if is_edit:
            return width, height, None
        return int(width or 1024), int(height or 1024), None

    if width is None and height is None:
        note = f"T4 low-VRAM mode: defaulted resolution to {T4_DEFAULT_RESOLUTION}x{T4_DEFAULT_RESOLUTION}."
        if is_edit:
            return None, None, note
        return T4_DEFAULT_RESOLUTION, T4_DEFAULT_RESOLUTION, note

    w = int(width or height or T4_DEFAULT_RESOLUTION)
    h = int(height or width or T4_DEFAULT_RESOLUTION)
    if w * h <= T4_MAX_PIXELS:
        return w, h, None

    scale = math.sqrt(T4_MAX_PIXELS / float(w * h))
    clamped_w = max(256, (int(w * scale) // 16) * 16)
    clamped_h = max(256, (int(h * scale) // 16) * 16)
    note = (
        f"T4 low-VRAM mode: clamped resolution from {w}x{h} to {clamped_w}x{clamped_h} "
        "(<= 1024x1024 pixels)."
    )
    return clamped_w, clamped_h, note


def select_image_subfolder(vram_total_mb: int, variant: str = "auto") -> str:
    """Auto-select Qwen-Image-2.1 Diffusers quantized transformer subfolder."""
    v = (variant or "auto").strip().lower()
    if v in ("nf4", "nf4-bnb", IMAGE_SUBFOLDER_NF4.lower()):
        return IMAGE_SUBFOLDER_NF4
    if v in ("fp8", "fp8-torchao", IMAGE_SUBFOLDER_FP8.lower()):
        return IMAGE_SUBFOLDER_FP8
    if v in ("bf16", IMAGE_SUBFOLDER_BF16.lower()):
        return IMAGE_SUBFOLDER_BF16
    # Auto: FP8-torchao (best Diffusers fidelity, ~7.1 GB) on >=38GB (A100/H100),
    # NF4-bnb (~3.7 GB, within ~1 pt of BF16) on L4 (24 GB) and T4 (15 GB).
    if vram_total_mb >= 38000:
        return IMAGE_SUBFOLDER_FP8
    return IMAGE_SUBFOLDER_NF4


def should_quantize_text_encoder(vram_total_mb: int) -> bool:
    """Quantize Qwen3-VL-8B text encoder to 4-bit NF4 on all GPUs < 38 GB (L4 & T4)."""
    return vram_total_mb <= 0 or vram_total_mb < LOW_VRAM_QUANTIZE_TE_THRESHOLD_MB


def should_enable_trellis_low_vram(vram_total_mb: int) -> bool:
    """Enable TRELLIS.2 low_vram CPU offloading on GPUs < 38 GB (L4 24 GB & T4 15 GB)."""
    return vram_total_mb <= 0 or vram_total_mb < LOW_VRAM_QUANTIZE_TE_THRESHOLD_MB


def select_trellis_attn_backend(preferred: str | None = None) -> str:
    """Pick 'flash_attn' or 'xformers' for TRELLIS.2 without failing on missing flash_attn."""
    import importlib.util

    valid = {"flash_attn", "xformers", "flash_attn_3"}
    explicit = (preferred or os.environ.get("ATTN_BACKEND") or "").strip().lower()
    if explicit in valid:
        return explicit
    if importlib.util.find_spec("flash_attn") is not None:
        return "flash_attn"
    if importlib.util.find_spec("xformers") is not None:
        return "xformers"
    return "flash_attn"


def select_trellis_pipeline_type(
    requested: str | None,
    vram_total_mb: int,
) -> tuple[str, str | None]:
    """Resolve and VRAM-clamp TRELLIS.2 pipeline_type ('512' | '1024_cascade' | '1536_cascade')."""
    raw = (requested or "auto").strip().lower()
    mapping = {
        "auto": "auto",
        "512": "512",
        "1024": "1024_cascade",
        "1024_cascade": "1024_cascade",
        "1536": "1536_cascade",
        "1536_cascade": "1536_cascade",
    }
    target = mapping.get(raw, "auto")

    if target == "auto":
        if vram_total_mb <= 0 or vram_total_mb >= 21000:
            return "1024_cascade", None
        return "512", "T4 low-VRAM mode: defaulted TRELLIS.2 resolution to 512."

    if is_t4_low_vram(vram_total_mb) and target != "512":
        return (
            "512",
            f"T4 low-VRAM mode: clamped TRELLIS.2 resolution from {target} to 512 to avoid CUDA OOM.",
        )

    if 18000 <= vram_total_mb < LOW_VRAM_QUANTIZE_TE_THRESHOLD_MB and target == "1536_cascade":
        return (
            "1536_cascade",
            "L4 24 GB VRAM: running 1536_cascade with low_vram offloading enabled.",
        )

    return target, None


def _is_bnb_quantized(module: Any) -> bool:
    """Return True if a PyTorch/Diffusers/Transformers module is bitsandbytes quantized."""
    if module is None:
        return False
    if getattr(module, "is_loaded_in_4bit", False) or getattr(
        module, "is_loaded_in_8bit", False
    ):
        return True
    if getattr(module, "is_quantized", False):
        qmethod = str(getattr(module, "quantization_method", "")).lower()
        if not qmethod or "bnb" in qmethod or "bitsandbytes" in qmethod:
            return True
    qcfg = getattr(getattr(module, "config", None), "quantization_config", None)
    if isinstance(qcfg, dict):
        if str(qcfg.get("quant_method", "")).lower() == "bitsandbytes":
            return True
        if qcfg.get("load_in_4bit") or qcfg.get("load_in_8bit"):
            return True
    elif qcfg is not None and "bitsandbytes" in type(qcfg).__name__.lower():
        return True
    return False


def query_gpu_stats() -> dict[str, Any]:
    """Query GPU telemetry via nvidia-smi. Degrades cleanly when no GPU exists."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                return {
                    "gpu_name": parts[0],
                    "vram_used_mb": int(float(parts[1])),
                    "vram_total_mb": int(float(parts[2])),
                    "gpu_util": int(float(parts[3])),
                }
    except Exception:
        pass
    return {
        "gpu_name": "Unavailable",
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "gpu_util": 0,
    }


def _release_cuda_memory() -> None:
    """Force Python GC and PyTorch CUDA allocator cleanup."""
    gc.collect()
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def pick_free_port(preferred: int = 0) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if preferred > 0:
            try:
                s.bind(("127.0.0.1", preferred))
                return preferred
            except OSError:
                pass
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _kill_process_tree(proc: subprocess.Popen[Any] | None, wait_s: float = 5.0) -> None:
    """Terminate a child process (and its process group on POSIX) cleanly."""
    if proc is None:
        return
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=wait_s)
    except Exception:
        try:
            if os.name != "nt":
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class BridgeConfig:
    api_key: str
    bridge_host: str = DEFAULT_BRIDGE_HOST
    bridge_port: int = DEFAULT_BRIDGE_PORT
    llama_port: int = DEFAULT_LLAMA_PORT
    llama_bin: str = ""
    llama_ld_library_path: str = ""
    llama_model_path: str = ""
    llama_model_name: str = ""
    llama_alias: str = LLM_ALIAS
    llama_preferred_profile: str = "ple_cpu_c65536"
    llama_ctx_size: int = 32768
    llama_log_path: str = ""
    image_base_repo: str = IMAGE_BASE_REPO
    image_quant_repo: str = IMAGE_QUANT_REPO
    image_transformer_subfolder: str = IMAGE_SUBFOLDER_NF4
    image_turbo_lora: str = IMAGE_TURBO_LORA
    image_worker_log_path: str = ""
    image_worker_load_timeout_s: float = 420.0
    image_worker_infer_timeout_s: float = 600.0
    trellis_repo_id: str = TRELLIS_REPO_ID
    trellis_code_dir: str = TRELLIS_LOCAL_REPO_DIR
    trellis_worker_log_path: str = ""
    trellis_worker_load_timeout_s: float = 900.0
    trellis_worker_infer_timeout_s: float = 900.0
    both_mode_min_vram_mb: int = DEFAULT_BOTH_MODE_MIN_VRAM_MB
    vram_total_mb_hint: int = 0

    @classmethod
    def from_environment(cls, state_dir: str | Path = "/content") -> "BridgeConfig":
        root = Path(state_dir)
        llama_env = _read_json_file(root / "llama_env.json")
        model_info = _read_json_file(root / "model_info.json")
        server_info = _read_json_file(root / "server_info.json")
        image_info = _read_json_file(root / "image_info.json")
        trellis_info = _read_json_file(root / "trellis_info.json")
        auth_info = _read_json_file(root / "bridge_auth.json")

        gpu = query_gpu_stats()
        vram_hint = (
            gpu["vram_total_mb"]
            or int(model_info.get("vram_total_mb") or 0)
            or int(image_info.get("vram_total_mb") or 0)
        )

        api_key = os.environ.get("BRIDGE_API_KEY") or auth_info.get("api_key") or ""
        if not api_key:
            api_key = secrets.token_urlsafe(32)
            if root.exists():
                try:
                    (root / "bridge_auth.json").write_text(
                        json.dumps({"api_key": api_key}, indent=2),
                        encoding="utf-8",
                    )
                except Exception:
                    pass

        variant = os.environ.get("QWEN_IMAGE_VARIANT") or image_info.get("variant") or "auto"
        subfolder = (
            os.environ.get("IMAGE_TRANSFORMER_SUBFOLDER")
            or image_info.get("transformer_subfolder")
            or select_image_subfolder(vram_hint, variant)
        )

        default_llama_log = (
            str(root / "llama-server.log")
            if root.exists()
            else str(Path(tempfile.gettempdir()) / "llama-server.log")
        )
        default_img_log = (
            str(root / "image_worker.log")
            if root.exists()
            else str(Path(tempfile.gettempdir()) / "image_worker.log")
        )
        default_trellis_log = (
            str(root / "trellis_worker.log")
            if root.exists()
            else str(Path(tempfile.gettempdir()) / "trellis_worker.log")
        )

        model_name = (
            os.environ.get("LLAMA_MODEL_NAME")
            or model_info.get("model_file")
            or select_llm_quant(vram_hint)
        )
        default_ctx = select_llm_ctx_ladder(vram_hint)[0]
        ctx_size = int(
            os.environ.get("LLAMA_CTX_SIZE")
            or server_info.get("ctx_size")
            or default_ctx
        )

        return cls(
            api_key=api_key,
            bridge_host=os.environ.get("BRIDGE_HOST", DEFAULT_BRIDGE_HOST),
            bridge_port=int(os.environ.get("BRIDGE_PORT", str(DEFAULT_BRIDGE_PORT))),
            llama_port=int(
                os.environ.get("LLAMA_PORT")
                or server_info.get("llama_port")
                or DEFAULT_LLAMA_PORT
            ),
            llama_bin=os.environ.get("LLAMA_BIN") or llama_env.get("server_bin", ""),
            llama_ld_library_path=os.environ.get("LLAMA_LD_LIBRARY_PATH")
            or llama_env.get("ld_library_path", ""),
            llama_model_path=os.environ.get("LLAMA_MODEL_PATH")
            or model_info.get("model_path", ""),
            llama_model_name=model_name,
            llama_alias=os.environ.get("LLAMA_ALIAS", LLM_ALIAS),
            llama_preferred_profile=server_info.get("profile", f"ple_cpu_c{ctx_size}"),
            llama_ctx_size=ctx_size,
            llama_log_path=os.environ.get("LLAMA_LOG_PATH", default_llama_log),
            image_base_repo=os.environ.get("IMAGE_BASE_REPO", IMAGE_BASE_REPO),
            image_quant_repo=os.environ.get("IMAGE_QUANT_REPO", IMAGE_QUANT_REPO),
            image_transformer_subfolder=subfolder,
            image_turbo_lora=os.environ.get("IMAGE_TURBO_LORA", IMAGE_TURBO_LORA),
            image_worker_log_path=os.environ.get("IMAGE_WORKER_LOG_PATH", default_img_log),
            trellis_repo_id=os.environ.get("TRELLIS_REPO_ID")
            or trellis_info.get("model_id")
            or TRELLIS_REPO_ID,
            trellis_code_dir=os.environ.get("TRELLIS_CODE_DIR")
            or trellis_info.get("repo_dir")
            or TRELLIS_LOCAL_REPO_DIR,
            trellis_worker_log_path=os.environ.get("TRELLIS_WORKER_LOG_PATH", default_trellis_log),
            both_mode_min_vram_mb=int(
                os.environ.get("BOTH_MODE_MIN_VRAM_MB", str(DEFAULT_BOTH_MODE_MIN_VRAM_MB))
            ),
            vram_total_mb_hint=vram_hint,
        )


# ---------------------------------------------------------------------------
# LLM Process Manager (private llama-server on 127.0.0.1:18080)
# ---------------------------------------------------------------------------


class LlamaServerManager:
    """Lifecycle manager for private llama-server hosting Qwen4-35B-A3B."""

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[Any] | None = None
        self._active_profile: str = config.llama_preferred_profile
        self._active_ctx_size: int = int(config.llama_ctx_size or 32768)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.llama_port}"

    def is_process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def is_healthy_sync(self, timeout: float = 2.0) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/health", timeout=timeout)
            return r.status_code == 200
        except Exception:
            return False

    async def is_healthy_async(self, timeout: float = 2.0) -> bool:
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                r = await client.get(f"{self.base_url}/health")
                return r.status_code == 200
        except Exception:
            return False

    def get_ctx_size_sync(self, timeout: float = 1.5) -> int:
        """Read live n_ctx from llama-server /props when healthy, else configured ctx_size."""
        try:
            r = httpx.get(f"{self.base_url}/props", timeout=timeout)
            if r.status_code == 200:
                props = r.json()
                n_ctx = (
                    props.get("default_generation_settings", {}).get("n_ctx")
                    or props.get("n_ctx")
                )
                if isinstance(n_ctx, int) and n_ctx > 0:
                    self._active_ctx_size = n_ctx
                    return n_ctx
        except Exception:
            pass
        return self._active_ctx_size

    def _build_launch_profiles(self, vram_total_mb: int | None = None) -> list[tuple[str, int, list[str]]]:
        vram = (
            vram_total_mb
            if vram_total_mb is not None
            else (query_gpu_stats().get("vram_total_mb") or self.config.vram_total_mb_hint)
        )
        ctx_ladder = select_llm_ctx_ladder(int(vram or 0))
        base = [
            self.config.llama_bin,
            "-m",
            self.config.llama_model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.config.llama_port),
            "-np",
            "1",
            "--load-mode",
            "mmap",
            "--lazy-mode",
            "on",
            "-fa",
            "on",
            "-ctk",
            "q4_0",
            "-ctv",
            "q4_0",
            "--jinja",
            "--no-warmup",
            "--alias",
            self.config.llama_alias,
        ]
        profiles: list[tuple[str, int, list[str]]] = []
        for ctx in ctx_ladder:
            profiles.append(
                (
                    f"ple_cpu_c{ctx}",
                    ctx,
                    base
                    + [
                        "-ngl",
                        "99",
                        "-ot",
                        r"per_layer_token_embd\.weight=CPU",
                        "-c",
                        str(ctx),
                    ],
                )
            )
        profiles.append(
            (f"fallback_fit_c{ctx_ladder[1]}", ctx_ladder[1], base + ["-ngl", "99", "--fit", "on", "-c", str(ctx_ladder[1])])
        )
        profiles.append(
            (f"fallback_fit_c{ctx_ladder[-1]}", ctx_ladder[-1], base + ["-ngl", "99", "--fit", "on", "-c", str(ctx_ladder[-1])])
        )
        profiles.append(("fallback_ngl32_c8192", 8192, base + ["-ngl", "32", "-c", "8192"]))
        profiles.sort(key=lambda item: 0 if item[0] == self._active_profile else 1)
        return profiles

    def stop(self) -> None:
        """Stop llama-server cleanly and wait until GPU VRAM is released."""
        logger.info("Stopping llama-server on port %d...", self.config.llama_port)
        _kill_process_tree(self._proc, wait_s=8.0)
        self._proc = None

        if os.name != "nt":
            subprocess.run(
                ["pkill", "-TERM", "-f", "llama-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            deadline = time.time() + 10.0
            while time.time() < deadline:
                if not self.is_healthy_sync(timeout=1.0):
                    break
                time.sleep(0.5)
            if self.is_healthy_sync(timeout=1.0):
                subprocess.run(
                    ["pkill", "-KILL", "-f", "llama-server"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                time.sleep(1.0)

        time.sleep(1.0)
        _release_cuda_memory()
        logger.info("llama-server stopped.")

    def _tail_log(self, lines: int = 30) -> str:
        log_path = Path(self.config.llama_log_path)
        if not log_path.exists():
            return ""
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def start(self, timeout_s: float = 300.0) -> str:
        """Launch llama-server and wait until /health returns 200."""
        if self.is_healthy_sync(timeout=2.0):
            return self._active_profile

        if not self.config.llama_bin or not Path(self.config.llama_bin).exists():
            raise RuntimeError(
                f"llama-server binary not found: {self.config.llama_bin!r}. "
                "Run Setup Cell 1 first."
            )
        if not self.config.llama_model_path or not Path(self.config.llama_model_path).exists():
            raise RuntimeError(
                f"GGUF model not found: {self.config.llama_model_path!r}. "
                "Run Download Cell 2 first."
            )

        env = os.environ.copy()
        if self.config.llama_ld_library_path:
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = (
                f"{self.config.llama_ld_library_path}:{existing}"
                if existing
                else self.config.llama_ld_library_path
            )

        log_path = Path(self.config.llama_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        for profile_name, ctx_size, cmd in self._build_launch_profiles():
            self.stop()
            logger.info("Launching llama-server [%s, ctx=%d]: %s", profile_name, ctx_size, " ".join(cmd))
            log_fh = open(log_path, "w", encoding="utf-8")
            t0 = time.time()
            try:
                popen_kwargs: dict[str, Any] = {
                    "stdout": log_fh,
                    "stderr": subprocess.STDOUT,
                    "env": env,
                }
                if os.name != "nt":
                    popen_kwargs["start_new_session"] = True
                proc = subprocess.Popen(cmd, **popen_kwargs)
                self._proc = proc
            finally:
                log_fh.close()

            deadline = t0 + timeout_s
            while time.time() < deadline:
                if proc.poll() is not None:
                    logger.warning(
                        "llama-server [%s] exited early (rc=%s):\n%s",
                        profile_name,
                        proc.returncode,
                        self._tail_log(25),
                    )
                    break
                if self.is_healthy_sync(timeout=2.0):
                    self._active_profile = profile_name
                    self._active_ctx_size = ctx_size
                    elapsed = round(time.time() - t0, 2)
                    logger.info(
                        "llama-server healthy in %.2fs (profile=%s, ctx=%d)",
                        elapsed,
                        profile_name,
                        ctx_size,
                    )
                    return profile_name
                time.sleep(1.0)

        raise RuntimeError(
            "llama-server failed to become healthy across all launch profiles. "
            f"Tail of {self.config.llama_log_path}:\n{self._tail_log(30)}"
        )


# ---------------------------------------------------------------------------
# Image Generation & Editing Engine (Runs Inside Isolated Child Worker)
# ---------------------------------------------------------------------------


def _decode_b64_image(image_b64: str) -> Any:
    """Decode base64 image (raw or data URL) into an RGBA PIL Image."""
    from PIL import Image  # type: ignore

    raw_b64 = image_b64.strip()
    if "," in raw_b64 and raw_b64.lower().startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        data = base64.b64decode(raw_b64, validate=False)
        img = Image.open(io.BytesIO(data))
        return img.convert("RGBA")
    except Exception as exc:
        raise ValueError(f"Invalid base64 image input: {exc}") from exc


class QwenImageEngine:
    """Diffusers loader and inference runner for Qwen-Image-2.1-Uncensored-Omni-Quantized.

    Memory & placement rules:
    - For ALL GPUs with < 38,000 MiB VRAM (Colab L4 24 GB & T4 15 GB):
      1. Loads NF4-bnb transformer (~3.7 GB) on CUDA via device_map={"": 0}.
      2. Quantizes Qwen3VLForConditionalGeneration text_encoder to 4-bit NF4
         (BitsAndBytesConfig, ~5.2 GB) on CUDA via device_map={"": 0}.
      3. Places AutoencoderKLQwenImage21 VAE (~0.7 GB) on CUDA via vae.to("cuda").
      4. Total resident VRAM is ~10 GB, fitting natively on CUDA on L4 & T4 with
         generous headroom — NEVER calls enable_model_cpu_offload() on 4-bit
         bitsandbytes modules!
    - For GPUs with >= 38,000 MiB VRAM (A100 40 GB / 80 GB, H100):
      Loads FP8-torchao (~7.1 GB) + BF16 text_encoder (~16 GB) + VAE (~1 GB)
      directly on CUDA (~24 GB total).
    - Loads 4-step Turbo LoRA (chatrlabs-omni-turbo-4step-fp32.safetensors) as
      an unmerged adapter with FlowMatchEulerDiscreteScheduler(shift_terminal=None)
      for turbo=True, or disabled with base scheduler + true_cfg_scale=5.0 +
      negative_prompt=" " for turbo=False.
    - Keeps VAE tiling OFF (tiled decoding adds visible vertical color streaks).
    """

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self._pipe: Any = None
        self._base_scheduler: Any = None
        self._turbo_scheduler: Any = None
        self._turbo_loaded: bool = False
        self._loaded_subfolder: str = config.image_transformer_subfolder
        self._vram_total_mb: int = int(config.vram_total_mb_hint or 0)
        self._dtype: Any = None
        self._cuda_ok: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def model_label(self) -> str:
        return f"{self.config.image_quant_repo} ({self._loaded_subfolder})"

    def _load_text_encoder_4bit(self) -> Any:
        from transformers import (  # type: ignore
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )

        te_qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=self._dtype,
        )
        te_kwargs: dict[str, Any] = {
            "subfolder": "text_encoder",
            "quantization_config": te_qcfg,
            "torch_dtype": self._dtype,
        }
        if self._cuda_ok:
            te_kwargs["device_map"] = {"": 0}
        return Qwen3VLForConditionalGeneration.from_pretrained(
            self.config.image_base_repo,
            **te_kwargs,
        )

    def _release_text_encoder(self) -> None:
        """Free the 4-bit text encoder from GPU VRAM before denoising (T4 < 18 GB path)."""
        if self._pipe is None:
            return
        te = getattr(self._pipe, "text_encoder", None)
        if te is not None:
            logger.info("Releasing text_encoder from GPU VRAM before transformer denoising...")
            try:
                setattr(self._pipe, "text_encoder", None)
            except Exception:
                pass
            del te
        _release_cuda_memory()

    def load(
        self,
        vram_total_mb: int = 0,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        if self._pipe is not None:
            return

        def _stage(name: str) -> None:
            if stage_cb is not None:
                try:
                    stage_cb(name)
                except Exception:
                    pass

        import torch  # type: ignore
        from diffusers import (  # type: ignore
            FlowMatchEulerDiscreteScheduler,
            QwenImage21Pipeline,
            QwenImage21Transformer2DModel,
        )

        t0 = time.time()
        subfolder = self.config.image_transformer_subfolder
        cuda_ok = torch.cuda.is_available()
        use_bf16 = cuda_ok and torch.cuda.is_bf16_supported()
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        self._vram_total_mb = int(vram_total_mb or self.config.vram_total_mb_hint or 0)
        self._dtype = dtype
        self._cuda_ok = cuda_ok
        t4_mode = is_t4_low_vram(self._vram_total_mb)
        transformer_is_bnb = "bnb" in subfolder.lower() or "nf4" in subfolder.lower()

        _stage("loading_transformer")
        logger.info(
            "Loading Qwen-Image-2.1 quantized transformer: %s/%s (dtype=%s, vram=%d MiB, t4_mode=%s)",
            self.config.image_quant_repo,
            subfolder,
            dtype,
            self._vram_total_mb,
            t4_mode,
        )

        tx_kwargs: dict[str, Any] = {
            "subfolder": subfolder,
            "torch_dtype": dtype,
        }
        if cuda_ok and transformer_is_bnb:
            tx_kwargs["device_map"] = {"": 0}
        try:
            transformer = QwenImage21Transformer2DModel.from_pretrained(
                self.config.image_quant_repo,
                **tx_kwargs,
            )
        except (TypeError, ValueError):
            tx_kwargs.pop("device_map", None)
            transformer = QwenImage21Transformer2DModel.from_pretrained(
                self.config.image_quant_repo,
                **tx_kwargs,
            )

        # Quantize Qwen3-VL-8B text_encoder to 4-bit NF4 for ALL GPUs < 38 GB (L4 24 GB & T4 15 GB).
        extra_pipe_kwargs: dict[str, Any] = {}
        quantized_te = False
        if should_quantize_text_encoder(self._vram_total_mb):
            _stage("loading_text_encoder_4bit")
            logger.info(
                "GPU VRAM %d MiB (< %d MiB): loading 4-bit NF4 Qwen3VLForConditionalGeneration text encoder...",
                self._vram_total_mb,
                LOW_VRAM_QUANTIZE_TE_THRESHOLD_MB,
            )
            extra_pipe_kwargs["text_encoder"] = self._load_text_encoder_4bit()
            quantized_te = True

        _stage("loading_pipeline")
        pipe = QwenImage21Pipeline.from_pretrained(
            self.config.image_base_repo,
            transformer=transformer,
            torch_dtype=dtype,
            **extra_pipe_kwargs,
        )

        # Save BOTH schedulers: base (shift_terminal=0.02) and turbo (shift_terminal=None).
        self._base_scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config
        )
        self._turbo_scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            pipe.scheduler.config,
            shift_terminal=None,
        )

        # Load 4-step Turbo LoRA as an unmerged adapter so requests can toggle turbo=True/False.
        _stage("loading_turbo_lora")
        self._turbo_loaded = False
        try:
            pipe.load_lora_weights(
                self.config.image_quant_repo,
                weight_name=self.config.image_turbo_lora,
                adapter_name="turbo",
            )
            self._turbo_loaded = True
            logger.info("Loaded 4-step Turbo LoRA: %s", self.config.image_turbo_lora)
        except Exception as exc:
            logger.warning("Could not load 4-step Turbo LoRA (%s); non-turbo mode only.", exc)

        # NOTE: Keep VAE tiling OFF — tiled decoding adds visible vertical color streaks
        # on Qwen-Image-2.1 (per chatrlabs README).
        # On T4 (< 18 GB VRAM), enable VAE slicing (safe, no streaks) + attention slicing.
        if t4_mode:
            vae = getattr(pipe, "vae", None)
            if vae is not None and hasattr(vae, "enable_slicing"):
                try:
                    vae.enable_slicing()
                    logger.info("T4 low-VRAM mode: enabled VAE slicing (tiling remains OFF).")
                except Exception as exc:
                    logger.warning("Could not enable VAE slicing: %s", exc)
            if hasattr(pipe, "enable_attention_slicing"):
                try:
                    pipe.enable_attention_slicing("max")
                    logger.info("T4 low-VRAM mode: enabled attention slicing.")
                except TypeError:
                    try:
                        pipe.enable_attention_slicing()
                    except Exception:
                        pass
                except Exception:
                    pass

        _stage("placing_on_cuda")
        if cuda_ok:
            has_bnb = (
                quantized_te
                or transformer_is_bnb
                or _is_bnb_quantized(getattr(pipe, "transformer", None))
                or _is_bnb_quantized(getattr(pipe, "text_encoder", None))
            )
            if has_bnb:
                # 4-bit bnb modules already live on CUDA via device_map={"": 0}.
                # NEVER call pipe.enable_model_cpu_offload() or pipe.to("cuda") on 4-bit bnb modules!
                for comp_name in ("vae", "text_encoder", "transformer"):
                    comp = getattr(pipe, comp_name, None)
                    if comp is not None and not _is_bnb_quantized(comp):
                        comp.to("cuda")
                tx = getattr(pipe, "transformer", None)
                if tx is not None and hasattr(tx, "named_modules"):
                    for mod_name, mod in tx.named_modules():
                        if "lora_" in mod_name and not _is_bnb_quantized(mod):
                            try:
                                mod.to(device="cuda", dtype=dtype)
                            except Exception:
                                pass
            else:
                try:
                    pipe.to("cuda")
                except Exception:
                    for comp_name in ("vae", "text_encoder", "transformer"):
                        comp = getattr(pipe, comp_name, None)
                        if comp is not None:
                            try:
                                comp.to("cuda")
                            except Exception:
                                pass

        # On T4 (< 18 GB), hook prepare_latents so image-edit runs also release the 4-bit
        # text_encoder immediately after encode_prompt and BEFORE transformer denoising.
        if t4_mode and hasattr(pipe, "prepare_latents"):
            orig_prepare_latents = pipe.prepare_latents

            def _wrapped_prepare_latents(*args: Any, **kwargs: Any) -> Any:
                self._release_text_encoder()
                return orig_prepare_latents(*args, **kwargs)

            pipe.prepare_latents = _wrapped_prepare_latents

        self._pipe = pipe
        self._loaded_subfolder = subfolder
        _stage("ready")
        logger.info("Qwen-Image-2.1 pipeline ready in %.2fs", time.time() - t0)

    def unload(self) -> None:
        if self._pipe is None:
            return
        logger.info("Unloading Qwen-Image-2.1 pipeline to reclaim GPU VRAM...")
        try:
            if hasattr(self._pipe, "remove_all_hooks"):
                self._pipe.remove_all_hooks()
        except Exception:
            pass
        self._pipe = None
        self._base_scheduler = None
        self._turbo_scheduler = None
        self._turbo_loaded = False
        _release_cuda_memory()
        logger.info("Qwen-Image-2.1 pipeline unloaded.")

    def generate(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        turbo: bool = True,
        images_b64: list[str] | None = None,
    ) -> dict[str, Any]:
        if self._pipe is None:
            raise RuntimeError("Qwen-Image-2.1 pipeline is not loaded.")

        import torch  # type: ignore

        pipe = self._pipe
        t4_mode = is_t4_low_vram(self._vram_total_mb)
        actual_seed = (
            int(seed) if (seed is not None and int(seed) >= 0) else secrets.randbelow(2**31 - 1)
        )
        use_turbo = bool(turbo and self._turbo_loaded)
        notes: list[str] = []

        if use_turbo:
            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["turbo"], adapter_weights=[1.0])
            pipe.scheduler = self._turbo_scheduler
            eff_steps = int(steps) if steps is not None else 4
            eff_cfg = float(guidance_scale) if guidance_scale is not None else 1.0
            eff_neg = (
                (negative_prompt if (negative_prompt and negative_prompt.strip()) else " ")
                if eff_cfg > 1.0
                else None
            )
        else:
            if self._turbo_loaded and hasattr(pipe, "disable_lora"):
                pipe.disable_lora()
            pipe.scheduler = self._base_scheduler
            eff_steps = int(steps) if steps is not None else 35
            eff_cfg = float(guidance_scale) if guidance_scale is not None else 5.0
            # An omitted or empty negative prompt disables true CFG even when true_cfg_scale > 1.
            eff_neg = (
                (negative_prompt if (negative_prompt and negative_prompt.strip()) else " ")
                if eff_cfg > 1.0
                else None
            )

        eff_w, eff_h, clamp_note = clamp_resolution_for_vram(
            width, height, self._vram_total_mb, is_edit=bool(images_b64)
        )
        if clamp_note:
            notes.append(clamp_note)

        gen_device = "cuda" if torch.cuda.is_available() else "cpu"

        def _make_generator() -> Any:
            return torch.Generator(device=gen_device).manual_seed(actual_seed)

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "num_inference_steps": max(1, eff_steps),
            "true_cfg_scale": eff_cfg,
            "use_kv_cache": True,
            "generator": _make_generator(),
        }
        if eff_neg is not None:
            call_kwargs["negative_prompt"] = eff_neg

        if images_b64:
            ref_images = [_decode_b64_image(b64) for b64 in images_b64]
            call_kwargs["image"] = ref_images
            if eff_w:
                call_kwargs["width"] = int(eff_w)
            if eff_h:
                call_kwargs["height"] = int(eff_h)
            default_res = T4_DEFAULT_RESOLUTION if t4_mode else 1024
            out_res = max(int(eff_w or default_res), int(eff_h or default_res))
            call_kwargs["output_resolution"] = max(512, min(out_res, 1024 if t4_mode else 2048))
        else:
            default_dim = T4_DEFAULT_RESOLUTION if t4_mode else 1024
            call_kwargs["width"] = int(eff_w or default_dim)
            call_kwargs["height"] = int(eff_h or default_dim)

        # On T4 (< 18 GB), ensure text_encoder is loaded for prompt encoding, then release
        # the 4-bit text_encoder + empty_cache() BEFORE transformer denoising so TE + transformer
        # + VAE + activations never sit on the 14.56 GiB GPU simultaneously.
        if t4_mode:
            if getattr(pipe, "text_encoder", None) is None:
                pipe.text_encoder = self._load_text_encoder_4bit()
            if not images_b64 and hasattr(pipe, "encode_prompt"):
                with torch.inference_mode():
                    enc_pos = pipe.encode_prompt(prompt=prompt, device=gen_device)
                    prompt_embeds, prompt_embeds_mask = enc_pos[0], enc_pos[1]
                    call_kwargs.pop("prompt", None)
                    call_kwargs["prompt_embeds"] = prompt_embeds
                    if prompt_embeds_mask is not None:
                        call_kwargs["prompt_embeds_mask"] = prompt_embeds_mask
                    if eff_neg is not None and eff_cfg > 1.0:
                        enc_neg = pipe.encode_prompt(prompt=eff_neg, device=gen_device)
                        call_kwargs.pop("negative_prompt", None)
                        call_kwargs["negative_prompt_embeds"] = enc_neg[0]
                        if enc_neg[1] is not None:
                            call_kwargs["negative_prompt_embeds_mask"] = enc_neg[1]
                self._release_text_encoder()

        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)

        def _is_oom(exc: BaseException) -> bool:
            if oom_cls is not None and isinstance(exc, oom_cls):
                return True
            return "out of memory" in str(exc).lower()

        t0 = time.time()
        try:
            with torch.inference_mode():
                result = pipe(**call_kwargs)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            logger.warning("CUDA OOM during generation (%s); clearing cache and retrying at 0.75x resolution.", exc)
            _release_cuda_memory()
            cur_w = int(call_kwargs.get("width") or (T4_DEFAULT_RESOLUTION if t4_mode else 1024))
            cur_h = int(call_kwargs.get("height") or (T4_DEFAULT_RESOLUTION if t4_mode else 1024))
            retry_w = max(256, (int(cur_w * 0.75) // 16) * 16)
            retry_h = max(256, (int(cur_h * 0.75) // 16) * 16)
            call_kwargs["width"] = retry_w
            call_kwargs["height"] = retry_h
            call_kwargs["generator"] = _make_generator()
            if images_b64:
                call_kwargs["output_resolution"] = max(256, max(retry_w, retry_h))
                # Re-ensure text_encoder is available for image-edit retry if it was released.
                if t4_mode and getattr(pipe, "text_encoder", None) is None:
                    pipe.text_encoder = self._load_text_encoder_4bit()
            try:
                with torch.inference_mode():
                    result = pipe(**call_kwargs)
                notes.append(f"Recovered from CUDA OOM by retrying at {retry_w}x{retry_h}.")
            except Exception as retry_exc:
                _release_cuda_memory()
                if _is_oom(retry_exc):
                    raise RuntimeError(T4_OOM_CLEAN_MESSAGE) from None
                raise
        finally:
            if t4_mode:
                self._release_text_encoder()

        out_img = result.images[0]
        elapsed_s = round(time.time() - t0, 2)

        buf = io.BytesIO()
        out_img.save(buf, format="PNG")
        b64_png = base64.b64encode(buf.getvalue()).decode("ascii")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        payload: dict[str, Any] = {
            "created": int(time.time()),
            "data": [
                {
                    "b64_json": b64_png,
                    "seed": actual_seed,
                    "width": int(out_img.width),
                    "height": int(out_img.height),
                    "elapsed_s": elapsed_s,
                }
            ],
        }
        if notes:
            payload["note"] = " ".join(notes)
        return payload


# ---------------------------------------------------------------------------
# Subprocess-Isolated Image Worker Client (Parent Side)
# ---------------------------------------------------------------------------


class IsolatedImageWorker:
    """Runs QwenImageEngine inside a dedicated child Python subprocess.

    Benefits:
    - Any CUDA OOM, native crash, or SIGKILL inside PyTorch/Diffusers only kills
      the child worker; the FastAPI GPU Bridge stays 100% online (no Cloudflare 502)
      and surfaces a clean diagnostic error JSON.
    - Calling unload() terminates the child worker process so the OS kernel
      immediately reclaims 100% of GPU VRAM before llama-server restarts.
    """

    def __init__(
        self,
        config: BridgeConfig,
        worker_cmd_factory: Callable[[int, str], list[str]] | None = None,
    ) -> None:
        self.config = config
        self._worker_cmd_factory = worker_cmd_factory
        self._proc: subprocess.Popen[Any] | None = None
        self._port: int | None = None
        self._secret: str = ""
        self._ready: bool = False
        self._last_stage: str = "idle"

    @property
    def is_loaded(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            self._ready = False
            return False
        return self._ready

    def is_process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def model_label(self) -> str:
        return f"{self.config.image_quant_repo} ({self.config.image_transformer_subfolder})"

    def _tail_log(self, lines: int = 30) -> str:
        log_path = Path(self.config.image_worker_log_path)
        if not log_path.exists():
            return ""
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def _default_worker_cmd(self, port: int, _secret: str) -> list[str]:
        return [
            sys.executable,
            str(Path(__file__).resolve()),
            "--image-worker",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    def load(
        self,
        vram_total_mb: int = 0,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        if self.is_loaded:
            return

        # Clean up any stale/dead worker before spawning a fresh one.
        self.unload()

        port = pick_free_port(0)
        worker_secret = secrets.token_urlsafe(24)
        cmd = (
            self._worker_cmd_factory(port, worker_secret)
            if self._worker_cmd_factory is not None
            else self._default_worker_cmd(port, worker_secret)
        )

        env = os.environ.copy()
        env["IMAGE_WORKER_SECRET"] = worker_secret
        env["IMAGE_BASE_REPO"] = self.config.image_base_repo
        env["IMAGE_QUANT_REPO"] = self.config.image_quant_repo
        env["IMAGE_TRANSFORMER_SUBFOLDER"] = self.config.image_transformer_subfolder
        env["IMAGE_TURBO_LORA"] = self.config.image_turbo_lora
        env["IMAGE_VRAM_TOTAL_MB"] = str(int(vram_total_mb))
        env["BOTH_MODE_MIN_VRAM_MB"] = str(int(self.config.both_mode_min_vram_mb))
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        log_path = Path(self.config.image_worker_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")
        try:
            popen_kwargs: dict[str, Any] = {
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
                "env": env,
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            logger.info("Spawning isolated image worker on 127.0.0.1:%d...", port)
            proc = subprocess.Popen(cmd, **popen_kwargs)
        finally:
            log_fh.close()

        self._proc = proc
        self._port = port
        self._secret = worker_secret
        self._ready = False
        self._last_stage = "starting_worker"
        if stage_cb:
            stage_cb("loading_image_model")

        deadline = time.time() + self.config.image_worker_load_timeout_s
        headers = {"X-Worker-Secret": worker_secret}

        while time.time() < deadline:
            rc = proc.poll()
            if rc is not None:
                tail = self._tail_log(25)
                self.unload()
                hint = " (likely CUDA/RAM OOM kill)" if rc in (-9, 137) else ""
                raise RuntimeError(
                    f"Isolated image worker crashed during startup with exit code {rc}{hint}. "
                    f"Log tail:\n{tail}"
                )
            try:
                resp = httpx.get(
                    f"http://127.0.0.1:{port}/health",
                    headers=headers,
                    timeout=3.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    stage = str(data.get("stage") or "loading_image_model")
                    self._last_stage = stage
                    if stage_cb:
                        stage_cb(stage)
                    if data.get("ready"):
                        self._ready = True
                        logger.info("Isolated image worker ready on 127.0.0.1:%d", port)
                        return
                    if data.get("error"):
                        err_msg = str(data["error"])
                        self.unload()
                        raise RuntimeError(f"Image model load failed: {err_msg}")
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(0.5)

        tail = self._tail_log(25)
        self.unload()
        raise RuntimeError(
            f"Timed out waiting for isolated image worker to become ready after "
            f"{self.config.image_worker_load_timeout_s:.0f}s. Log tail:\n{tail}"
        )

    def unload(self) -> None:
        proc = self._proc
        port = self._port
        secret = self._secret
        self._proc = None
        self._port = None
        self._secret = ""
        self._ready = False
        self._last_stage = "idle"

        if proc is not None and proc.poll() is None:
            logger.info("Terminating isolated image worker (pid=%s) to reclaim 100%% VRAM...", proc.pid)
            if port is not None:
                try:
                    httpx.post(
                        f"http://127.0.0.1:{port}/shutdown",
                        headers={"X-Worker-Secret": secret},
                        timeout=1.5,
                    )
                except Exception:
                    pass
            _kill_process_tree(proc, wait_s=5.0)
            time.sleep(0.5)
            _release_cuda_memory()
        elif os.name != "nt" and self._worker_cmd_factory is None:
            # Clean up any orphaned worker from a previous bridge restart.
            subprocess.run(
                ["pkill", "-TERM", "-f", "gpu_bridge.py --image-worker"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

    def generate(self, **kwargs: Any) -> dict[str, Any]:
        if not self.is_loaded or self._port is None:
            raise RuntimeError("Isolated image worker is not running.")

        url = f"http://127.0.0.1:{self._port}/generate"
        headers = {
            "Content-Type": "application/json",
            "X-Worker-Secret": self._secret,
        }
        try:
            resp = httpx.post(
                url,
                headers=headers,
                json=kwargs,
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=self.config.image_worker_infer_timeout_s,
                    write=60.0,
                    pool=10.0,
                ),
            )
        except httpx.HTTPError as exc:
            rc = None
            if self._proc is not None:
                try:
                    rc = self._proc.wait(timeout=0.5)
                except Exception:
                    rc = self._proc.poll()
            tail = self._tail_log(25)
            self.unload()
            hint = " (likely CUDA/RAM OOM kill)" if rc in (-9, 137) else ""
            raise RuntimeError(
                f"Isolated image worker crashed during inference (exit_code={rc}{hint}): {exc}. "
                f"Bridge remained online. Log tail:\n{tail}"
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text[:1000]
            try:
                body = resp.json()
                detail = str(body.get("error") or body.get("detail") or detail)
            except Exception:
                pass
            if resp.status_code == 400:
                raise ValueError(detail)
            # If worker died or hit CUDA OOM, recycle it cleanly so next request starts fresh.
            if self._proc is not None and self._proc.poll() is not None:
                self.unload()
            elif "out of memory" in detail.lower() or "cuda" in detail.lower():
                self.unload()
            raise RuntimeError(detail)

        return resp.json()


# ---------------------------------------------------------------------------
# Subprocess Worker Server Entrypoint (--image-worker)
# ---------------------------------------------------------------------------


def _run_image_worker(host: str, port: int) -> None:
    """Entrypoint for the isolated child image worker subprocess."""
    expected_secret = os.environ.get("IMAGE_WORKER_SECRET", "")
    vram_total_mb = int(os.environ.get("IMAGE_VRAM_TOTAL_MB", "0"))
    cfg = BridgeConfig(
        api_key="worker-internal",
        image_base_repo=os.environ.get("IMAGE_BASE_REPO", IMAGE_BASE_REPO),
        image_quant_repo=os.environ.get("IMAGE_QUANT_REPO", IMAGE_QUANT_REPO),
        image_transformer_subfolder=os.environ.get(
            "IMAGE_TRANSFORMER_SUBFOLDER", IMAGE_SUBFOLDER_NF4
        ),
        image_turbo_lora=os.environ.get("IMAGE_TURBO_LORA", IMAGE_TURBO_LORA),
        both_mode_min_vram_mb=int(
            os.environ.get("BOTH_MODE_MIN_VRAM_MB", str(DEFAULT_BOTH_MODE_MIN_VRAM_MB))
        ),
        vram_total_mb_hint=vram_total_mb,
    )

    engine = QwenImageEngine(cfg)
    state: dict[str, Any] = {
        "ready": False,
        "loading": True,
        "stage": "starting_worker",
        "error": None,
    }
    infer_lock = threading.Lock()

    def _set_stage(stage: str) -> None:
        state["stage"] = stage

    def _loader_thread() -> None:
        try:
            engine.load(vram_total_mb=vram_total_mb, stage_cb=_set_stage)
            state["ready"] = True
            state["loading"] = False
            state["stage"] = "ready"
        except Exception as exc:
            logger.exception("Image worker failed loading Qwen-Image-2.1")
            state["ready"] = False
            state["loading"] = False
            state["stage"] = "error"
            state["error"] = f"{type(exc).__name__}: {exc}"

    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _WorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _authorized(self) -> bool:
            if not expected_secret:
                return True
            got = self.headers.get("X-Worker-Secret", "")
            return hmac.compare_digest(got.encode("utf-8"), expected_secret.encode("utf-8"))

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(403, {"error": "Forbidden"})
                return
            if self.path == "/health":
                self._send_json(200, dict(state))
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(403, {"error": "Forbidden"})
                return
            if self.path == "/shutdown":
                self._send_json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path != "/generate":
                self._send_json(404, {"error": "Not found"})
                return
            if not state["ready"]:
                self._send_json(
                    503,
                    {"error": state["error"] or "Image worker is not ready yet."},
                )
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                with infer_lock:
                    result = engine.generate(**req)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                logger.exception("Image worker generation error")
                err_text = str(exc) if str(exc) == T4_OOM_CLEAN_MESSAGE else f"{type(exc).__name__}: {exc}"
                self._send_json(500, {"error": err_text})

    server = _ReuseHTTPServer((host, port), _WorkerHandler)
    threading.Thread(target=_loader_thread, daemon=True).start()
    logger.info("Image worker listening on http://%s:%d", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.unload()


# ---------------------------------------------------------------------------
# TRELLIS.2-4B Image-to-3D Engine & Isolated Worker
# ---------------------------------------------------------------------------


def _call_filtered_kwargs(fn: Any, **kwargs: Any) -> Any:
    """Call fn passing only kwargs accepted by its signature (or all if **kwargs)."""
    import inspect

    try:
        sig = inspect.signature(fn)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return fn(**kwargs)
        filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return fn(**filtered)
    except (TypeError, ValueError):
        return fn(**kwargs)


def _check_hf_file_access(repo_id: str, filename: str, token: str = "") -> int | None:
    """Quick HTTP check for Hugging Face file access (returns status code or None on network error)."""
    import urllib.error
    import urllib.request

    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "qwen-harness-trellis"}
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return int(getattr(resp, "status", 200))
        except urllib.error.HTTPError as exc:
            if exc.code == 405 and method == "HEAD":
                continue
            return int(exc.code)
        except Exception:
            return None
    return None


def _count_mesh_vertices_faces(glb: Any) -> tuple[int, int]:
    """Safely count vertices and faces on a trimesh.Trimesh or trimesh.Scene without bool-testing ndarrays."""
    verts_attr = getattr(glb, "vertices", None)
    faces_attr = getattr(glb, "faces", None)
    if verts_attr is not None or faces_attr is not None:
        v_count = int(len(verts_attr)) if verts_attr is not None else 0
        f_count = int(len(faces_attr)) if faces_attr is not None else 0
        return v_count, f_count
    geom = getattr(glb, "geometry", None)
    if isinstance(geom, dict):
        v_total = 0
        f_total = 0
        for sub in geom.values():
            sv = getattr(sub, "vertices", None)
            sf = getattr(sub, "faces", None)
            if sv is not None:
                v_total += int(len(sv))
            if sf is not None:
                f_total += int(len(sf))
        return v_total, f_total
    return 0, 0


class Trellis2Engine:
    """Wraps microsoft/TRELLIS.2-4B Image-to-3D pipeline with PBR GLB export."""

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self._pipe: Any | None = None
        self._vram_total_mb: int = int(config.vram_total_mb_hint or 0)
        self._low_vram: bool = should_enable_trellis_low_vram(self._vram_total_mb)

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def model_label(self) -> str:
        return self.config.trellis_repo_id or TRELLIS_REPO_ID

    def _apply_hf_token(self) -> str:
        token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
        if not token:
            info = _read_json_file("/content/trellis_info.json")
            token = str(info.get("hf_token") or "").strip()
        if token:
            os.environ["HF_TOKEN"] = token
            os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        return token

    def _prepare_pipeline_source(self, token: str) -> str:
        """Return repo ID, or a local pipeline.json override swapping gated RMBG-2.0 for open BiRefNet."""
        rmbg_status = _check_hf_file_access("briaai/RMBG-2.0", "config.json", token)
        if rmbg_status not in (401, 403):
            return self.config.trellis_repo_id

        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            src_cfg_path = hf_hub_download(
                self.config.trellis_repo_id,
                "pipeline.json",
                token=token or None,
            )
            raw = json.loads(Path(src_cfg_path).read_text(encoding="utf-8"))
            args = raw.get("args", {})
            models_map = args.get("models", {})
            rewritten_models: dict[str, str] = {}
            for k, v in models_map.items():
                if isinstance(v, str) and v.startswith("ckpts/"):
                    rewritten_models[k] = f"{self.config.trellis_repo_id}/{v}"
                else:
                    rewritten_models[k] = v
            args["models"] = rewritten_models
            args["rembg_model"] = {
                "name": "BiRefNet",
                "args": {"model_name": "ZhengPeng7/BiRefNet"},
            }
            raw["args"] = args
            override_dir = Path("/content/trellis2_pipeline_override")
            override_dir.mkdir(parents=True, exist_ok=True)
            (override_dir / "pipeline.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
            logger.info(
                "briaai/RMBG-2.0 returned HTTP %s; using open-source ZhengPeng7/BiRefNet override at %s.",
                rmbg_status,
                override_dir,
            )
            return str(override_dir)
        except Exception as exc:
            logger.warning("Could not create BiRefNet pipeline override (%s); using upstream repo ID.", exc)
            return self.config.trellis_repo_id

    def load(
        self,
        vram_total_mb: int = 0,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        if self._pipe is not None:
            return

        if vram_total_mb > 0:
            self._vram_total_mb = int(vram_total_mb)
        self._low_vram = should_enable_trellis_low_vram(self._vram_total_mb)

        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        token = self._apply_hf_token()

        info = _read_json_file("/content/trellis_info.json")
        backend = select_trellis_attn_backend(
            str(info.get("attn_backend") or "").strip() or None
        )
        os.environ.setdefault("ATTN_BACKEND", backend)
        os.environ.setdefault("SPARSE_ATTN_BACKEND", backend)

        code_dir = Path(self.config.trellis_code_dir or TRELLIS_LOCAL_REPO_DIR)
        if code_dir.exists() and str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))

        if stage_cb:
            stage_cb("checking_hf_access")

        try:
            from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore
            import o_voxel  # noqa: F401  # type: ignore
            import o_voxel.postprocess  # noqa: F401  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"microsoft/TRELLIS.2 failed to import ({type(exc).__name__}: {exc}). "
                "Run the latest Cell 4 in Qwen_Harness_Colab_GPU.ipynb (and restart Cell 5 if you updated the notebook) "
                "so trellis2, o_voxel, cumesh, flex_gemm, nvdiffrast, utils3d, and flash_attn/xformers are all installed."
            ) from exc

        # Fast-fail before downloading ~16 GB of weights if gated DINOv3 is not yet accepted on HF.
        dinov3_repo = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        dinov3_cached = False
        try:
            from huggingface_hub import try_to_load_from_cache  # type: ignore

            cached_path = try_to_load_from_cache(dinov3_repo, "config.json")
            dinov3_cached = isinstance(cached_path, str) and Path(cached_path).is_file()
        except Exception:
            dinov3_cached = False

        if not dinov3_cached:
            dinov3_status = _check_hf_file_access(dinov3_repo, "config.json", token)
            if dinov3_status in (401, 403):
                raise RuntimeError(
                    f"Access denied (HTTP {dinov3_status}) for gated model {dinov3_repo} required by TRELLIS.2-4B. "
                    f"1) Open https://huggingface.co/{dinov3_repo} and click 'Agree and access repository'. "
                    "2) Add your HF_TOKEN to Google Colab Secrets (key icon -> Name: HF_TOKEN -> enable Notebook access) "
                    "and re-run Cell 4."
                )

        if stage_cb:
            stage_cb("downloading_trellis2_weights")
        pipeline_source = self._prepare_pipeline_source(token)

        if stage_cb:
            stage_cb("loading_trellis2_model")

        logger.info(
            "Loading %s from %s (vram=%d MiB, low_vram=%s)...",
            self.config.trellis_repo_id,
            pipeline_source,
            self._vram_total_mb,
            self._low_vram,
        )
        try:
            pipe = Trellis2ImageTo3DPipeline.from_pretrained(pipeline_source)
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if any(tok in low for tok in ("gated", "401", "403", "unauthorized", "dinov3", "rmbg")):
                raise RuntimeError(
                    "Access denied downloading a gated dependency for microsoft/TRELLIS.2-4B "
                    "(facebook/dinov3-vitl16-pretrain-lvd1689m). "
                    "Accept the model terms at https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m "
                    "and save your HF_TOKEN in Colab Secrets (Name: HF_TOKEN) before running Cell 4."
                ) from exc
            raise

        if self._low_vram and hasattr(pipe, "low_vram"):
            pipe.low_vram = True

        if stage_cb:
            stage_cb("placing_on_cuda")
        pipe.cuda()
        self._pipe = pipe
        logger.info("TRELLIS.2-4B pipeline ready.")

    def unload(self) -> None:
        if self._pipe is not None:
            try:
                del self._pipe
            except Exception:
                pass
            self._pipe = None
        _release_cuda_memory()

    def generate(
        self,
        *,
        image_b64: str,
        pipeline_type: str | None = "auto",
        seed: int | None = None,
        texture_size: int = 2048,
        decimation_target: int = 300000,
        remesh: bool = True,
        preprocess_image: bool = True,
        ss_guidance_strength: float = 7.5,
        ss_sampling_steps: int = 12,
        slat_guidance_strength: float = 7.5,
        slat_sampling_steps: int = 12,
        stage_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if self._pipe is None:
            raise RuntimeError("TRELLIS.2-4B pipeline is not loaded.")

        from PIL import Image
        import o_voxel  # type: ignore

        raw_b64 = str(image_b64 or "").strip()
        if not raw_b64:
            raise ValueError("image_b64 is required for Image-to-3D generation.")
        if raw_b64.startswith("data:") and "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(raw_b64)
            pil_img = Image.open(io.BytesIO(img_bytes))
            if pil_img.mode not in ("RGB", "RGBA"):
                pil_img = pil_img.convert("RGBA" if "A" in pil_img.mode else "RGB")
        except Exception as exc:
            raise ValueError(f"Invalid input image for 3D generation: {exc}") from exc

        notes: list[str] = []
        eff_pipeline_type, tier_note = select_trellis_pipeline_type(pipeline_type, self._vram_total_mb)
        if tier_note:
            notes.append(tier_note)

        eff_tex_size = max(512, min(int(texture_size or 2048), 4096))
        eff_decimation = max(10000, min(int(decimation_target or 300000), 1000000))
        eff_seed = int(seed) if seed is not None else secrets.randbelow(2**31 - 1)
        eff_preprocess = bool(preprocess_image)

        t0 = time.time()
        if stage_cb:
            stage_cb("generating_3d_geometry")

        def _invoke_run(img_obj: Any, do_preprocess: bool) -> Any:
            return _call_filtered_kwargs(
                self._pipe.run,
                image=img_obj,
                seed=eff_seed,
                pipeline_type=eff_pipeline_type,
                preprocess_image=do_preprocess,
                sparse_structure_sampler_params={
                    "steps": max(4, min(int(ss_sampling_steps or 12), 50)),
                    "guidance_strength": float(ss_guidance_strength or 7.5),
                },
                shape_slat_sampler_params={
                    "steps": max(4, min(int(slat_sampling_steps or 12), 50)),
                    "guidance_strength": float(slat_guidance_strength or 7.5),
                },
                tex_slat_sampler_params={
                    "steps": max(4, min(int(slat_sampling_steps or 12), 50)),
                    "guidance_strength": float(slat_guidance_strength or 7.5),
                },
            )

        try:
            try:
                outputs = _invoke_run(pil_img, eff_preprocess)
            except Exception as exc:
                low = str(exc).lower()
                if eff_preprocess and any(tok in low for tok in ("rmbg", "gated", "401", "403")):
                    logger.warning("RMBG-2.0 unavailable (%s); trying rembg fallback.", exc)
                    try:
                        from rembg import remove as rembg_remove  # type: ignore

                        cleaned = rembg_remove(pil_img)
                        notes.append("Used open-source rembg fallback because briaai/RMBG-2.0 was inaccessible.")
                        outputs = _invoke_run(cleaned, False)
                    except Exception as rembg_exc:
                        raise RuntimeError(
                            "Background removal failed (briaai/RMBG-2.0 is gated). "
                            "Accept its terms on Hugging Face and set HF_TOKEN in Colab Cell 4, "
                            "or disable 'Auto remove background' with a transparent PNG."
                        ) from rembg_exc
                else:
                    raise

            mesh = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
            if hasattr(mesh, "simplify"):
                try:
                    mesh.simplify(16777216)
                except Exception:
                    pass

            if stage_cb:
                stage_cb("baking_glb")

            mesh_layout = getattr(mesh, "layout", None)
            attr_layout = mesh_layout if mesh_layout is not None else getattr(self._pipe, "pbr_attr_layout", None)
            glb = _call_filtered_kwargs(
                o_voxel.postprocess.to_glb,
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=attr_layout,
                voxel_size=getattr(mesh, "voxel_size", None),
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=eff_decimation,
                texture_size=eff_tex_size,
                remesh=bool(remesh),
                remesh_band=1,
                remesh_project=0,
                verbose=False,
            )

            with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tf:
                tmp_path = Path(tf.name)
            try:
                try:
                    glb.export(str(tmp_path), extension_webp=True)
                except TypeError:
                    glb.export(str(tmp_path))
                glb_bytes = tmp_path.read_bytes()
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

            vertices, faces = _count_mesh_vertices_faces(glb)
            elapsed_s = round(time.time() - t0, 2)
        except Exception as exc:
            low = str(exc).lower()
            if "out of memory" in low and is_t4_low_vram(self._vram_total_mb):
                _release_cuda_memory()
                raise RuntimeError(TRELLIS_T4_OOM_CLEAN_MESSAGE) from exc
            raise
        finally:
            _release_cuda_memory()

        glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
        payload: dict[str, Any] = {
            "created": int(time.time()),
            "model": self.config.trellis_repo_id,
            "data": [
                {
                    "glb_b64": glb_b64,
                    "seed": eff_seed,
                    "pipeline_type": eff_pipeline_type,
                    "texture_size": eff_tex_size,
                    "decimation_target": eff_decimation,
                    "remesh": bool(remesh),
                    "vertices": vertices,
                    "faces": faces,
                    "size_bytes": len(glb_bytes),
                    "elapsed_s": elapsed_s,
                }
            ],
        }
        if notes:
            payload["note"] = " ".join(notes)
        return payload


class IsolatedTrellisWorker:
    """Runs Trellis2Engine inside a dedicated child Python subprocess.

    Ensures 100% VRAM reclamation when switching back to LLM/Image and keeps
    gpu_bridge.py online even if TRELLIS.2 CUDA extensions OOM or crash.
    """

    def __init__(
        self,
        config: BridgeConfig,
        worker_cmd_factory: Callable[[int, str], list[str]] | None = None,
    ) -> None:
        self.config = config
        self._worker_cmd_factory = worker_cmd_factory
        self._proc: subprocess.Popen[Any] | None = None
        self._port: int | None = None
        self._secret: str = ""
        self._ready: bool = False
        self._last_stage: str = "idle"

    @property
    def is_loaded(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            self._ready = False
            return False
        return self._ready

    def is_process_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _resolve_worker_python(self, info: dict[str, Any] | None = None) -> str:
        """Resolve the Python executable for the isolated TRELLIS.2 worker."""
        resolved_info = info if info is not None else _read_json_file("/content/trellis_info.json")
        cand = str(resolved_info.get("python_bin") or "").strip()
        if cand and Path(cand).is_file():
            return cand
        return sys.executable

    def is_installed(self) -> bool:
        if self._worker_cmd_factory is not None:
            return True
        info = _read_json_file("/content/trellis_info.json")
        if "installed" in info:
            if not bool(info["installed"]):
                return False
            python_bin = str(info.get("python_bin") or "").strip()
            if python_bin and not Path(python_bin).is_file():
                return False
            return True
        return Path(self.config.trellis_code_dir or TRELLIS_LOCAL_REPO_DIR).exists()

    @property
    def model_label(self) -> str:
        return self.config.trellis_repo_id or TRELLIS_REPO_ID

    def _tail_log(self, lines: int = 30) -> str:
        log_path = Path(self.config.trellis_worker_log_path)
        if not log_path.exists():
            return ""
        content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def _default_worker_cmd(
        self,
        port: int,
        _secret: str,
        info: dict[str, Any] | None = None,
    ) -> list[str]:
        return [
            self._resolve_worker_python(info),
            str(Path(__file__).resolve()),
            "--trellis-worker",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    def load(
        self,
        vram_total_mb: int = 0,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        if self.is_loaded:
            return

        self.unload()

        # Re-read trellis_info.json dynamically in case Cell 4 ran after bridge startup.
        info = _read_json_file("/content/trellis_info.json")
        repo_id = str(info.get("model_id") or self.config.trellis_repo_id or TRELLIS_REPO_ID)
        code_dir = str(info.get("repo_dir") or self.config.trellis_code_dir or TRELLIS_LOCAL_REPO_DIR)

        port = pick_free_port(0)
        worker_secret = secrets.token_urlsafe(24)
        cmd = (
            self._worker_cmd_factory(port, worker_secret)
            if self._worker_cmd_factory is not None
            else self._default_worker_cmd(port, worker_secret, info=info)
        )

        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env["PYTHONNOUSERSITE"] = "1"
        if self._worker_cmd_factory is None and cmd and cmd[0] != sys.executable:
            py_path = Path(cmd[0])
            env["VIRTUAL_ENV"] = str(py_path.parent.parent)
            env["PATH"] = f"{py_path.parent}{os.pathsep}{env.get('PATH', '')}"
        env["TRELLIS_WORKER_SECRET"] = worker_secret
        env["TRELLIS_REPO_ID"] = repo_id
        env["TRELLIS_CODE_DIR"] = code_dir
        env["TRELLIS_VRAM_TOTAL_MB"] = str(int(vram_total_mb))
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if info.get("attn_backend"):
            env["ATTN_BACKEND"] = str(info["attn_backend"])
            env["SPARSE_ATTN_BACKEND"] = str(info["attn_backend"])
        if info.get("hf_token") and not env.get("HF_TOKEN"):
            env["HF_TOKEN"] = str(info["hf_token"])

        log_path = Path(self.config.trellis_worker_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", encoding="utf-8")
        try:
            popen_kwargs: dict[str, Any] = {
                "stdout": log_fh,
                "stderr": subprocess.STDOUT,
                "env": env,
            }
            if os.name != "nt":
                popen_kwargs["start_new_session"] = True
            logger.info("Spawning isolated TRELLIS.2 worker (%s) on 127.0.0.1:%d...", cmd[0], port)
            proc = subprocess.Popen(cmd, **popen_kwargs)
        finally:
            log_fh.close()

        self._proc = proc
        self._port = port
        self._secret = worker_secret
        self._ready = False
        self._last_stage = "starting_trellis_worker"
        if stage_cb:
            stage_cb("loading_trellis2_model")

        deadline = time.time() + self.config.trellis_worker_load_timeout_s
        headers = {"X-Worker-Secret": worker_secret}

        while time.time() < deadline:
            rc = proc.poll()
            if rc is not None:
                tail = self._tail_log(25)
                self.unload()
                hint = " (likely CUDA/RAM OOM kill)" if rc in (-9, 137) else ""
                raise RuntimeError(
                    f"Isolated TRELLIS.2 worker crashed during startup with exit code {rc}{hint}. "
                    f"Log tail:\n{tail}"
                )
            try:
                resp = httpx.get(
                    f"http://127.0.0.1:{port}/health",
                    headers=headers,
                    timeout=3.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    stage = str(data.get("stage") or "loading_trellis2_model")
                    self._last_stage = stage
                    if stage_cb:
                        stage_cb(stage)
                    if data.get("ready"):
                        self._ready = True
                        logger.info("Isolated TRELLIS.2 worker ready on 127.0.0.1:%d", port)
                        return
                    if data.get("error"):
                        err_msg = str(data["error"])
                        self.unload()
                        raise RuntimeError(err_msg)
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(0.5)

        tail = self._tail_log(25)
        self.unload()
        raise RuntimeError(
            f"Timed out waiting for TRELLIS.2 worker after {self.config.trellis_worker_load_timeout_s:.0f}s. "
            f"Log tail:\n{tail}"
        )

    def unload(self) -> None:
        proc = self._proc
        port = self._port
        secret = self._secret
        self._proc = None
        self._port = None
        self._secret = ""
        self._ready = False
        self._last_stage = "idle"

        if proc is not None and proc.poll() is None:
            logger.info("Terminating isolated TRELLIS.2 worker (pid=%s) to reclaim 100%% VRAM...", proc.pid)
            if port is not None:
                try:
                    httpx.post(
                        f"http://127.0.0.1:{port}/shutdown",
                        headers={"X-Worker-Secret": secret},
                        timeout=1.5,
                    )
                except Exception:
                    pass
            _kill_process_tree(proc, wait_s=5.0)
            time.sleep(0.5)
            _release_cuda_memory()
        elif os.name != "nt" and self._worker_cmd_factory is None:
            subprocess.run(
                ["pkill", "-TERM", "-f", "gpu_bridge.py --trellis-worker"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

    def generate(
        self,
        stage_cb: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not self.is_loaded or self._port is None:
            raise RuntimeError("Isolated TRELLIS.2 worker is not running.")

        port = self._port
        secret = self._secret
        url = f"http://127.0.0.1:{port}/generate"
        headers = {
            "Content-Type": "application/json",
            "X-Worker-Secret": secret,
        }
        stop_poll = threading.Event()

        def _poll_stage() -> None:
            poll_headers = {"X-Worker-Secret": secret}
            while not stop_poll.wait(1.5):
                try:
                    hr = httpx.get(
                        f"http://127.0.0.1:{port}/health",
                        headers=poll_headers,
                        timeout=2.0,
                    )
                    if hr.status_code == 200:
                        st = str(hr.json().get("stage") or "").strip()
                        if st and st != "ready":
                            self._last_stage = st
                            if stage_cb:
                                stage_cb(st)
                except Exception:
                    pass

        poller: threading.Thread | None = None
        if stage_cb is not None:
            poller = threading.Thread(target=_poll_stage, daemon=True)
            poller.start()

        try:
            resp = httpx.post(
                url,
                headers=headers,
                json=kwargs,
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=self.config.trellis_worker_infer_timeout_s,
                    write=60.0,
                    pool=10.0,
                ),
            )
        except httpx.HTTPError as exc:
            rc = None
            if self._proc is not None:
                try:
                    rc = self._proc.wait(timeout=0.5)
                except Exception:
                    rc = self._proc.poll()
            tail = self._tail_log(25)
            self.unload()
            hint = " (likely CUDA/RAM OOM kill)" if rc in (-9, 137) else ""
            raise RuntimeError(
                f"Isolated TRELLIS.2 worker crashed during inference (exit_code={rc}{hint}): {exc}. "
                f"Bridge remained online. Log tail:\n{tail}"
            ) from exc
        finally:
            stop_poll.set()
            if poller is not None:
                poller.join(timeout=1.0)

        if resp.status_code >= 400:
            detail = resp.text[:1000]
            try:
                body = resp.json()
                detail = str(body.get("error") or body.get("detail") or detail)
            except Exception:
                pass
            if resp.status_code == 400:
                raise ValueError(detail)
            if self._proc is not None and self._proc.poll() is not None:
                self.unload()
            elif "out of memory" in detail.lower() or "cuda" in detail.lower():
                self.unload()
            raise RuntimeError(detail)

        return resp.json()


def _run_trellis_worker(host: str, port: int) -> None:
    """Entrypoint for the isolated child TRELLIS.2 worker subprocess."""
    expected_secret = os.environ.get("TRELLIS_WORKER_SECRET", "")
    vram_total_mb = int(os.environ.get("TRELLIS_VRAM_TOTAL_MB", "0"))
    cfg = BridgeConfig(
        api_key="trellis-worker-internal",
        trellis_repo_id=os.environ.get("TRELLIS_REPO_ID", TRELLIS_REPO_ID),
        trellis_code_dir=os.environ.get("TRELLIS_CODE_DIR", TRELLIS_LOCAL_REPO_DIR),
        vram_total_mb_hint=vram_total_mb,
    )

    engine = Trellis2Engine(cfg)
    state: dict[str, Any] = {
        "ready": False,
        "loading": True,
        "stage": "starting_trellis_worker",
        "error": None,
    }
    infer_lock = threading.Lock()

    def _set_stage(stage: str) -> None:
        state["stage"] = stage

    def _loader_thread() -> None:
        try:
            engine.load(vram_total_mb=vram_total_mb, stage_cb=_set_stage)
            state["ready"] = True
            state["loading"] = False
            state["stage"] = "ready"
        except Exception as exc:
            logger.exception("TRELLIS.2 worker failed loading model")
            state["ready"] = False
            state["loading"] = False
            state["stage"] = "error"
            state["error"] = f"{type(exc).__name__}: {exc}"

    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _WorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _authorized(self) -> bool:
            if not expected_secret:
                return True
            got = self.headers.get("X-Worker-Secret", "")
            return hmac.compare_digest(got.encode("utf-8"), expected_secret.encode("utf-8"))

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(403, {"error": "Forbidden"})
                return
            if self.path == "/health":
                self._send_json(200, dict(state))
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(403, {"error": "Forbidden"})
                return
            if self.path == "/shutdown":
                self._send_json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            if self.path != "/generate":
                self._send_json(404, {"error": "Not found"})
                return
            if not state["ready"]:
                self._send_json(
                    503,
                    {"error": state["error"] or "TRELLIS.2 worker is not ready yet."},
                )
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                with infer_lock:
                    result = engine.generate(**req, stage_cb=_set_stage)
                state["stage"] = "ready"
                self._send_json(200, result)
            except ValueError as exc:
                logger.exception("TRELLIS.2 worker ValueError")
                state["stage"] = "ready"
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                logger.exception("TRELLIS.2 generation error")
                state["stage"] = "ready"
                err_text = (
                    str(exc)
                    if str(exc) == TRELLIS_T4_OOM_CLEAN_MESSAGE
                    else f"{type(exc).__name__}: {exc}"
                )
                self._send_json(500, {"error": err_text})

    server = _ReuseHTTPServer((host, port), _WorkerHandler)
    threading.Thread(target=_loader_thread, daemon=True).start()
    logger.info("TRELLIS.2 worker listening on http://%s:%d", host, port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        engine.unload()


# ---------------------------------------------------------------------------
# Smart GPU Mode Coordinator & Async Image/3D Job Queue
# ---------------------------------------------------------------------------


@dataclass
class ImageJobRecord:
    job_id: str
    kind: Literal["generate", "edit", "image_to_3d"]
    status: Literal["queued", "running", "done", "error"] = "queued"
    stage: str = "queued"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "result": self.result,
            "error": self.error,
        }


class GPUCoordinator:
    """Coordinates LLM and isolated Image worker VRAM residency on a single Colab GPU.

    Uses thread-safe locks and a dedicated background thread for async image jobs so
    heavy model swaps / generations never block FastAPI's event loop and work cleanly
    both under uvicorn and across ephemeral TestClient event loops.
    """

    def __init__(
        self,
        config: BridgeConfig,
        llama: LlamaServerManager | None = None,
        image_engine: Any | None = None,
        trellis_engine: Any | None = None,
    ) -> None:
        self.config = config
        self.llama = llama or LlamaServerManager(config)
        self.image_engine = image_engine or IsolatedImageWorker(config)
        self.trellis_engine = trellis_engine or IsolatedTrellisWorker(config)
        self._mode_lock = threading.Lock()
        self._image_lock = threading.Lock()
        self._trellis_lock = threading.Lock()
        self._jobs_lock = threading.Lock()
        self._last_note: str | None = None
        self._jobs: dict[str, ImageJobRecord] = {}

    def _is_image_active(self) -> bool:
        return bool(self.image_engine.is_loaded) or (
            hasattr(self.image_engine, "is_process_alive")
            and bool(self.image_engine.is_process_alive())
        )

    def _is_trellis_active(self) -> bool:
        return bool(self.trellis_engine.is_loaded) or (
            hasattr(self.trellis_engine, "is_process_alive")
            and bool(self.trellis_engine.is_process_alive())
        )

    def _get_status_sync(self) -> dict[str, Any]:
        gpu = query_gpu_stats()
        llm_ready = self.llama.is_healthy_sync(timeout=1.5)
        image_ready = bool(self.image_engine.is_loaded)
        trellis_ready = bool(self.trellis_engine.is_loaded)
        trellis_installed = (
            bool(self.trellis_engine.is_installed())
            if hasattr(self.trellis_engine, "is_installed")
            else False
        )

        if llm_ready and image_ready:
            active_mode = "both"
        elif trellis_ready:
            active_mode = "3d"
        elif llm_ready:
            active_mode = "llm"
        elif image_ready:
            active_mode = "image"
        else:
            active_mode = "idle"

        if llm_ready and hasattr(self.llama, "get_ctx_size_sync"):
            llm_ctx_size = int(self.llama.get_ctx_size_sync(timeout=1.5))
        else:
            llm_ctx_size = int(
                getattr(self.llama, "_active_ctx_size", None)
                or self.config.llama_ctx_size
                or 32768
            )

        return {
            "ok": True,
            "gpu_name": gpu["gpu_name"],
            "vram_used_mb": gpu["vram_used_mb"],
            "vram_total_mb": gpu["vram_total_mb"] or self.config.vram_total_mb_hint,
            "gpu_util": gpu["gpu_util"],
            "active_mode": active_mode,
            "llm_model": self.config.llama_model_name,
            "llm_ctx_size": int(llm_ctx_size),
            "image_model": self.image_engine.model_label,
            "model_3d": self.trellis_engine.model_label,
            "llm_ready": llm_ready,
            "image_ready": image_ready,
            "trellis_ready": trellis_ready,
            "trellis_installed": trellis_installed,
        }

    async def get_status(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_status_sync)

    def _call_image_load(
        self,
        vram_total: int,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        try:
            self.image_engine.load(vram_total, stage_cb=stage_cb)
        except TypeError:
            # Support custom test doubles with signature load(vram_total_mb).
            self.image_engine.load(vram_total)

    def _call_trellis_load(
        self,
        vram_total: int,
        stage_cb: Callable[[str], None] | None = None,
    ) -> None:
        try:
            self.trellis_engine.load(vram_total, stage_cb=stage_cb)
        except TypeError:
            self.trellis_engine.load(vram_total)

    def _set_mode_sync(
        self,
        mode: Literal["llm", "image", "3d", "both", "idle"],
        stage_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        with self._mode_lock:
            gpu = query_gpu_stats()
            vram_total = gpu["vram_total_mb"] or self.config.vram_total_mb_hint
            can_hold_both = vram_total >= self.config.both_mode_min_vram_mb
            note: str | None = None
            image_active = self._is_image_active()
            trellis_active = self._is_trellis_active()

            if mode == "idle":
                if image_active:
                    self.image_engine.unload()
                if trellis_active:
                    self.trellis_engine.unload()
                if self.llama.is_healthy_sync(timeout=1.5) or self.llama.is_process_alive():
                    self.llama.stop()
                _release_cuda_memory()

            elif mode == "llm":
                if trellis_active:
                    if stage_cb:
                        stage_cb("unloading_trellis2_model")
                    self.trellis_engine.unload()
                if not can_hold_both and image_active:
                    if stage_cb:
                        stage_cb("unloading_image_model")
                    self.image_engine.unload()
                if not self.llama.is_healthy_sync(timeout=1.5):
                    if stage_cb:
                        stage_cb("starting_llm")
                    self.llama.start()

            elif mode == "image":
                if trellis_active:
                    if stage_cb:
                        stage_cb("unloading_trellis2_model")
                    self.trellis_engine.unload()
                if not can_hold_both and (
                    self.llama.is_healthy_sync(timeout=1.5)
                    or self.llama.is_process_alive()
                ):
                    if stage_cb:
                        stage_cb("stopping_llm")
                    self.llama.stop()
                if not self.image_engine.is_loaded:
                    if stage_cb:
                        stage_cb("loading_image_model")
                    self._call_image_load(vram_total, stage_cb)

            elif mode == "3d":
                if image_active:
                    if stage_cb:
                        stage_cb("unloading_image_model")
                    self.image_engine.unload()
                if self.llama.is_healthy_sync(timeout=1.5) or self.llama.is_process_alive():
                    if stage_cb:
                        stage_cb("stopping_llm")
                    self.llama.stop()
                if not self.trellis_engine.is_loaded:
                    if stage_cb:
                        stage_cb("loading_trellis2_model")
                    self._call_trellis_load(vram_total, stage_cb)

            elif mode == "both":
                if trellis_active:
                    self.trellis_engine.unload()
                if can_hold_both:
                    if not self.llama.is_healthy_sync(timeout=1.5):
                        self.llama.start()
                    if not self.image_engine.is_loaded:
                        self._call_image_load(vram_total, stage_cb)
                else:
                    note = (
                        f"Detected {vram_total} MiB VRAM (< {self.config.both_mode_min_vram_mb} MiB); "
                        "automatic on-demand VRAM swap is enabled between LLM, Image, and 3D modes."
                    )
                    if not self.llama.is_healthy_sync(timeout=1.5) and not self.image_engine.is_loaded:
                        self.llama.start()

            self._last_note = note
            status = self._get_status_sync()
            if note:
                status["note"] = note
            return status

    async def set_mode(
        self,
        mode: Literal["llm", "image", "3d", "both", "idle"],
        stage_cb: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._set_mode_sync, mode, stage_cb)

    async def ensure_llm_ready(self) -> None:
        if await self.llama.is_healthy_async(timeout=1.0):
            return
        await self.set_mode("llm")

    def _run_image_job_sync(
        self,
        *,
        stage_cb: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        with self._image_lock:
            if not self.image_engine.is_loaded:
                self._set_mode_sync("image", stage_cb=stage_cb)
            if stage_cb:
                stage_cb("editing" if kwargs.get("images_b64") else "generating")
            return self.image_engine.generate(**kwargs)

    async def run_image_job(
        self,
        *,
        stage_cb: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            lambda: self._run_image_job_sync(stage_cb=stage_cb, **kwargs)
        )

    def _prune_old_jobs(self, max_jobs: int = 32, max_age_s: float = 3600.0) -> None:
        now = time.time()
        with self._jobs_lock:
            finished = [
                jid
                for jid, rec in self._jobs.items()
                if rec.status in ("done", "error")
            ]
            for jid in finished:
                if now - self._jobs[jid].updated_at > max_age_s:
                    self._jobs.pop(jid, None)
            if len(self._jobs) > max_jobs:
                ordered = sorted(
                    (jid for jid, rec in self._jobs.items() if rec.status in ("done", "error")),
                    key=lambda jid: self._jobs[jid].updated_at,
                )
                for jid in ordered[: max(0, len(self._jobs) - max_jobs)]:
                    self._jobs.pop(jid, None)

    def submit_image_job(
        self,
        *,
        kind: Literal["generate", "edit"],
        params: dict[str, Any],
    ) -> ImageJobRecord:
        self._prune_old_jobs()
        job_id = secrets.token_hex(12)
        rec = ImageJobRecord(job_id=job_id, kind=kind, status="queued", stage="queued")
        with self._jobs_lock:
            self._jobs[job_id] = rec

        def _update_stage(stage: str) -> None:
            with self._jobs_lock:
                rec.stage = stage
                rec.updated_at = time.time()

        def _worker_thread() -> None:
            with self._jobs_lock:
                rec.status = "running"
                rec.stage = "preparing"
                rec.updated_at = time.time()
            try:
                result = self._run_image_job_sync(stage_cb=_update_stage, **params)
                with self._jobs_lock:
                    rec.status = "done"
                    rec.stage = "done"
                    rec.result = result
                    rec.error = None
                    rec.updated_at = time.time()
            except Exception as exc:
                logger.exception("Async image job %s failed", job_id)
                with self._jobs_lock:
                    rec.status = "error"
                    rec.stage = "error"
                    rec.result = None
                    rec.error = str(exc)
                    rec.updated_at = time.time()

        threading.Thread(
            target=_worker_thread,
            name=f"img-job-{job_id[:8]}",
            daemon=True,
        ).start()
        return rec

    def _run_3d_job_sync(
        self,
        *,
        stage_cb: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._trellis_lock.locked() and stage_cb:
            stage_cb("waiting_for_previous_3d_job")
        with self._trellis_lock:
            if not self.trellis_engine.is_loaded:
                self._set_mode_sync("3d", stage_cb=stage_cb)
            if stage_cb:
                stage_cb("generating_3d_geometry")
            try:
                return self.trellis_engine.generate(stage_cb=stage_cb, **kwargs)
            except TypeError:
                return self.trellis_engine.generate(**kwargs)

    async def run_3d_job(
        self,
        *,
        stage_cb: Callable[[str], None] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            lambda: self._run_3d_job_sync(stage_cb=stage_cb, **kwargs)
        )

    def submit_3d_job(self, *, params: dict[str, Any]) -> ImageJobRecord:
        self._prune_old_jobs()
        job_id = secrets.token_hex(12)
        rec = ImageJobRecord(job_id=job_id, kind="image_to_3d", status="queued", stage="queued")
        with self._jobs_lock:
            self._jobs[job_id] = rec

        def _update_stage(stage: str) -> None:
            with self._jobs_lock:
                rec.stage = stage
                rec.updated_at = time.time()

        def _worker_thread() -> None:
            with self._jobs_lock:
                rec.status = "running"
                rec.stage = "preparing"
                rec.updated_at = time.time()
            try:
                result = self._run_3d_job_sync(stage_cb=_update_stage, **params)
                with self._jobs_lock:
                    rec.status = "done"
                    rec.stage = "done"
                    rec.result = result
                    rec.error = None
                    rec.updated_at = time.time()
            except Exception as exc:
                logger.exception("Async 3D job %s failed", job_id)
                with self._jobs_lock:
                    rec.status = "error"
                    rec.stage = "error"
                    rec.result = None
                    rec.error = str(exc)
                    rec.updated_at = time.time()

        threading.Thread(
            target=_worker_thread,
            name=f"3d-job-{job_id[:8]}",
            daemon=True,
        ).start()
        return rec

    def get_job(self, job_id: str) -> ImageJobRecord | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class ModeSwitchRequest(BaseModel):
    mode: Literal["llm", "image", "3d", "both", "idle"]


class TrellisJobCreateRequest(BaseModel):
    image_b64: str = Field(..., min_length=1)
    pipeline_type: str | None = "auto"
    seed: int | None = None
    texture_size: int = 2048
    decimation_target: int = 300000
    remesh: bool = True
    preprocess_image: bool = True
    ss_guidance_strength: float = 7.5
    ss_sampling_steps: int = 12
    slat_guidance_strength: float = 7.5
    slat_sampling_steps: int = 12


class ImageGenerationRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    turbo: bool = True


class ImageEditRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    image_b64: str | None = None
    images_b64: list[str] | None = None
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    turbo: bool = True


class ImageJobCreateRequest(BaseModel):
    kind: Literal["generate", "edit"] = "generate"
    prompt: str = Field(..., min_length=1)
    image_b64: str | None = None
    images_b64: list[str] | None = None
    negative_prompt: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int | None = None
    turbo: bool = True


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def create_app(
    config: BridgeConfig | None = None,
    coordinator: GPUCoordinator | None = None,
) -> FastAPI:
    cfg = config or BridgeConfig.from_environment()
    coord = coordinator or GPUCoordinator(cfg)

    app = FastAPI(
        title="Qwen Harness Colab GPU Bridge",
        version="1.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.config = cfg
    app.state.coordinator = coord

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_bearer_auth(request: Request) -> None:
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            raise HTTPException(
                status_code=401,
                detail="Missing Bearer authorization token.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = auth[7:].strip()
        if not token or not hmac.compare_digest(
            token.encode("utf-8"), cfg.api_key.encode("utf-8")
        ):
            raise HTTPException(status_code=403, detail="Invalid Bearer token.")

    @app.get("/api/gpu/status", dependencies=[Depends(require_bearer_auth)])
    async def gpu_status() -> dict[str, Any]:
        return await coord.get_status()

    @app.post("/api/gpu/mode", dependencies=[Depends(require_bearer_auth)])
    async def gpu_mode(req: ModeSwitchRequest) -> dict[str, Any]:
        try:
            return await coord.set_mode(req.mode)
        except Exception as exc:
            logger.exception("Failed switching GPU mode to %s", req.mode)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/v1/models", dependencies=[Depends(require_bearer_auth)])
    async def list_models() -> dict[str, Any]:
        status = await coord.get_status()
        now = int(time.time())
        models = [
            {
                "id": cfg.llama_alias,
                "object": "model",
                "created": now,
                "owned_by": "AtomicChat",
                "capabilities": ["chat", "tools", "thinking"],
                "quant": cfg.llama_model_name,
                "ready": status["llm_ready"],
            },
            {
                "id": IMAGE_MODEL_ID,
                "object": "model",
                "created": now,
                "owned_by": "chatrlabs",
                "capabilities": ["text-to-image", "image-to-image", "turbo-4step", "async-jobs"],
                "quant": cfg.image_transformer_subfolder,
                "ready": status["image_ready"],
            },
            {
                "id": TRELLIS_MODEL_ID,
                "object": "model",
                "created": now,
                "owned_by": "microsoft",
                "capabilities": ["image-to-3d", "pbr-glb", "async-jobs"],
                "quant": cfg.trellis_repo_id,
                "ready": status.get("trellis_ready", False),
            },
        ]
        return {"object": "list", "data": models}

    @app.post("/v1/chat/completions", dependencies=[Depends(require_bearer_auth)])
    async def chat_completions(request: Request) -> Response:
        raw_body = await request.body()
        try:
            await coord.ensure_llm_ready()
        except Exception as exc:
            logger.exception("Failed to ensure LLM ready")
            return JSONResponse(status_code=503, content={"error": str(exc)})

        upstream_url = f"{coord.llama.base_url}/v1/chat/completions"
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0)
        )
        try:
            upstream_req = client.build_request(
                "POST",
                upstream_url,
                content=raw_body,
                headers={"Content-Type": "application/json"},
            )
            upstream_resp = await client.send(upstream_req, stream=True)
        except Exception as exc:
            await client.aclose()
            return JSONResponse(
                status_code=502, content={"error": f"llama-server unreachable: {exc}"}
            )

        ctype = upstream_resp.headers.get("content-type", "application/json")
        if upstream_resp.status_code >= 400 or "text/event-stream" not in ctype.lower():
            data = await upstream_resp.aread()
            status_code = upstream_resp.status_code
            await upstream_resp.aclose()
            await client.aclose()
            return Response(content=data, status_code=status_code, media_type=ctype)

        async def stream_sse():
            try:
                async for chunk in upstream_resp.aiter_raw():
                    if chunk:
                        yield chunk
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_sse(),
            status_code=upstream_resp.status_code,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post(
        "/v1/images/jobs",
        status_code=202,
        dependencies=[Depends(require_bearer_auth)],
    )
    async def create_image_job(req: ImageJobCreateRequest) -> JSONResponse:
        images: list[str] | None = None
        if req.kind == "edit":
            images = []
            if req.images_b64:
                images.extend([s for s in req.images_b64 if s and s.strip()])
            if req.image_b64 and req.image_b64.strip():
                images.insert(0, req.image_b64.strip())
            if not images:
                raise HTTPException(
                    status_code=400,
                    detail="Either 'image_b64' or non-empty 'images_b64' is required for edit jobs.",
                )

        params = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": req.width,
            "height": req.height,
            "steps": req.steps,
            "guidance_scale": req.guidance_scale,
            "seed": req.seed,
            "turbo": req.turbo,
            "images_b64": images,
        }
        rec = coord.submit_image_job(kind=req.kind, params=params)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": rec.job_id,
                "status": rec.status,
                "stage": rec.stage,
            },
        )

    @app.get("/v1/images/jobs/{job_id}", dependencies=[Depends(require_bearer_auth)])
    async def get_image_job(job_id: str) -> dict[str, Any]:
        rec = coord.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Image job not found: {job_id}")
        return rec.to_dict()

    @app.post("/v1/images/generations", dependencies=[Depends(require_bearer_auth)])
    async def images_generations(req: ImageGenerationRequest) -> dict[str, Any]:
        try:
            return await coord.run_image_job(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                width=req.width,
                height=req.height,
                steps=req.steps,
                guidance_scale=req.guidance_scale,
                seed=req.seed,
                turbo=req.turbo,
                images_b64=None,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Image generation failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/v1/images/edits", dependencies=[Depends(require_bearer_auth)])
    async def images_edits(req: ImageEditRequest) -> dict[str, Any]:
        images: list[str] = []
        if req.images_b64:
            images.extend([s for s in req.images_b64 if s and s.strip()])
        if req.image_b64 and req.image_b64.strip():
            images.insert(0, req.image_b64.strip())
        if not images:
            raise HTTPException(
                status_code=400,
                detail="Either 'image_b64' or non-empty 'images_b64' is required.",
            )
        try:
            return await coord.run_image_job(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                width=req.width,
                height=req.height,
                steps=req.steps,
                guidance_scale=req.guidance_scale,
                seed=req.seed,
                turbo=req.turbo,
                images_b64=images,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Image edit failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post(
        "/v1/3d/jobs",
        status_code=202,
        dependencies=[Depends(require_bearer_auth)],
    )
    async def create_3d_job(req: TrellisJobCreateRequest) -> JSONResponse:
        params = req.model_dump()
        rec = coord.submit_3d_job(params=params)
        return JSONResponse(
            status_code=202,
            content={
                "job_id": rec.job_id,
                "status": rec.status,
                "stage": rec.stage,
            },
        )

    @app.get("/v1/3d/jobs/{job_id}", dependencies=[Depends(require_bearer_auth)])
    async def get_3d_job(job_id: str) -> dict[str, Any]:
        rec = coord.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"3D job not found: {job_id}")
        return rec.to_dict()

    @app.post("/v1/3d/generations", dependencies=[Depends(require_bearer_auth)])
    async def generate_3d_sync(req: TrellisJobCreateRequest) -> dict[str, Any]:
        try:
            return await coord.run_3d_job(**req.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("3D generation failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Qwen Harness Colab GPU Bridge")
    parser.add_argument(
        "--image-worker",
        action="store_true",
        help="Run as isolated child image-generation worker subprocess.",
    )
    parser.add_argument(
        "--trellis-worker",
        action="store_true",
        help="Run as isolated child TRELLIS.2 Image-to-3D worker subprocess.",
    )
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)

    if args.image_worker:
        _run_image_worker(
            host=args.host or "127.0.0.1",
            port=int(args.port or pick_free_port(0)),
        )
        return
    if args.trellis_worker:
        _run_trellis_worker(
            host=args.host or "127.0.0.1",
            port=int(args.port or pick_free_port(0)),
        )
        return

    import uvicorn

    cfg = BridgeConfig.from_environment()
    if args.host:
        cfg.bridge_host = args.host
    if args.port:
        cfg.bridge_port = int(args.port)
    app = create_app(cfg)
    logger.info(
        "Starting Qwen Harness GPU Bridge on http://%s:%d (llama=127.0.0.1:%d)",
        cfg.bridge_host,
        cfg.bridge_port,
        cfg.llama_port,
    )
    uvicorn.run(
        app,
        host=cfg.bridge_host,
        port=cfg.bridge_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
