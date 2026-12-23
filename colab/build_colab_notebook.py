"""Build and validate Qwen_Harness_Colab_GPU.ipynb from colab/gpu_bridge.py.

Generates a valid nbformat 4 Google Colab notebook (default GPU: L4 24GB;
also supports A100 40/80GB and T4 15GB) hosting:
1. AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF (llama.cpp b13005 CUDA 12.8 on 127.0.0.1:18080)
2. chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized + 4-step Turbo LoRA on
   base Qwen/Qwen-Image-2.1 (Diffusers QwenImage21Pipeline)
3. Unified FastAPI GPU Bridge (gpu_bridge.py on 127.0.0.1:18000) behind a
   cloudflared quick tunnel with mandatory Bearer token auth and smart VRAM swap.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

COLAB_DIR = Path(__file__).resolve().parent
BRIDGE_PATH = COLAB_DIR / "gpu_bridge.py"
OUTPUT_IPYNB = COLAB_DIR / "Qwen_Harness_Colab_GPU.ipynb"


def _to_source_lines(text: str) -> list[str]:
    """Convert text into nbformat source line list preserving newlines."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    return lines


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _to_source_lines(text.lstrip("\n")),
    }


def _code_cell(code: str) -> dict:
    cleaned = code.lstrip("\n")
    # Validate pure Python syntax before emitting into the notebook.
    ast.parse(cleaned)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _to_source_lines(cleaned),
    }


def build_notebook() -> dict:
    bridge_src = BRIDGE_PATH.read_text(encoding="utf-8")
    # Validate gpu_bridge.py parses cleanly as well.
    ast.parse(bridge_src, filename=str(BRIDGE_PATH))

    cell0_md = """
# Qwen Harness — Dual-Model Uncensored GPU Bridge (Google Colab)

Self-contained Colab GPU backend powering **Qwen Harness** on **GitHub Pages** (`https://christbinea.github.io/qwen-harness/`) for both **Laptop** and **Phone** over a **Bearer-token-authenticated** public tunnel (`localhost.run` default, with `pinggy`, `cloudflared`, and `ngrok` options).

### Models Hosted
1. **LLM (Chat, Thinking & Tool Calling):** [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) via `ggml-org/llama.cpp` (`b13005` CUDA 12.8 prebuilt binary with automatic source-build fallback) on private loopback port `18080`.
2. **Image Generation & Image Editing:** [`chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized`](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) (quantized transformer + **4-step Turbo LoRA** `chatrlabs-omni-turbo-4step-fp32.safetensors`) paired with base [`Qwen/Qwen-Image-2.1`](https://huggingface.co/Qwen/Qwen-Image-2.1) text encoder (`Qwen3-VL-8B`), processor, and VAE via Diffusers `QwenImage21Pipeline`.
3. **Image-to-3D (PBR GLB Assets — Cell 4):** [`microsoft/TRELLIS.2-4B`](https://huggingface.co/microsoft/TRELLIS.2-4B) (`o_voxel.postprocess.to_glb`) running in its own isolated Python 3.12 virtualenv (`/content/trellis2_venv`) with automatic `low_vram` offloading on L4 (24 GB) / T4 (15 GB) and automatic open-source `ZhengPeng7/BiRefNet` fallback.

### Automatic VRAM, Context & Quantization Strategy
| Colab GPU | VRAM | Qwen4-35B-A3B GGUF | LLM Context Ladder (`-np 1 -ctk q4_0 -ctv q4_0`) | Qwen-Image-2.1 Transformer + Text Encoder | Residency Mode |
| --- | --- | --- | --- | --- | --- |
| **A100 / H100** | 80 GB | `AD-Q4_K_M` | `131072` -> `65536` -> `32768` | `FP8-torchao` (7.12 GB) + BF16 TE | Simultaneous (`both`) |
| **A100** | 40 GB | `AD-Q4_K_M` | `131072` -> `65536` -> `32768` | `FP8-torchao` (7.12 GB) + BF16 TE | Auto-swap (isolated worker) |
| **L4 (Primary)** | 24 GB | `AD-IQ3_S` | `65536` -> `32768` -> `16384` | `NF4-bnb` (3.67 GB) + **4-bit NF4 TE** (~10 GB CUDA) | Auto-swap (isolated worker) |
| **T4** | 15 GB | `AD-IQ2_XS` | `32768` -> `16384` -> `8192` | `NF4-bnb` + **4-bit TE freed pre-denoise** + VAE slicing + 0.75x OOM retry | Auto-swap (isolated worker) |

> **One-time 3D Setup (for hands-free Run All):**
> 1. Click **Agree and access repository** on [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m).
> 2. In Colab left sidebar -> **Secrets (key icon)** -> add `HF_TOKEN` with your Hugging Face token and toggle **Notebook access** ON.

> **How to use:** Select **Runtime -> Change runtime type -> L4 GPU** (or A100 / T4), click **Runtime -> Run all**, wait for **Cell 6** to print your **1-Tap Links** for Laptop (`Full Harness Mode`) and Phone (`Simple Mode`), and click the link!
"""

    cell1_setup = '''
# @title 1. GPU Check, Python Dependencies & llama.cpp (b13005 CUDA 12.8) Setup
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

def run(cmd, check=True):
    print(f"$ {cmd}")
    return subprocess.run(cmd, shell=True, check=check)

print("=== GPU Info ===")
smi = subprocess.check_output(
    "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader",
    shell=True,
    text=True,
).strip()
print(smi)
cuda_line = subprocess.check_output(
    "nvidia-smi | grep -i 'CUDA Version' || true", shell=True, text=True
).strip()
print(cuda_line)

print("\\n=== Installing aria2 ===")
run("apt-get update -qq && apt-get install -y -qq aria2 >/dev/null")

print("\\n=== Installing GPU Bridge & Qwen-Image-2.1 Diffusers Dependencies ===")
pip_packages = [
    "fastapi",
    "uvicorn[standard]",
    "httpx",
    "pydantic>=2.0",
    "pillow",
    "huggingface_hub>=0.27.0",
    "safetensors",
    "accelerate>=1.0.0",
    "peft>=0.14.0",
    "bitsandbytes>=0.48.0",
    "torchao",
    "transformers>=5.17.0",
    "diffusers>=0.42.1",
]
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pip_packages],
    check=True,
)

# Verify QwenImage21Pipeline is importable; fall back to diffusers git main if needed.
check_diffusers = subprocess.run(
    [
        sys.executable,
        "-c",
        "from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel; print('Diffusers QwenImage21Pipeline OK')",
    ],
    capture_output=True,
    text=True,
)
if check_diffusers.returncode != 0:
    print("PyPI diffusers missing QwenImage21Pipeline; installing diffusers from GitHub main...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "git+https://github.com/huggingface/diffusers.git",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel; print('Diffusers git QwenImage21Pipeline OK')",
        ],
        check=True,
    )
else:
    print(check_diffusers.stdout.strip())

print("\\n=== Setting up ggml-org/llama.cpp b13005 (CUDA 12.8) ===")
LLAMA_BIN_DIR = Path("/content/llama-bin")
LLAMA_BIN_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13005"
ARCHIVES = [
    "llama-b13005-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-b13005-bin-ubuntu-cuda-12.8-x64.tar.gz",
]

for arc in ARCHIVES:
    dst = f"/content/{arc}"
    if not Path(dst).exists() or Path(dst).stat().st_size == 0:
        run(f"curl -fL --retry 3 -o {dst} {BASE_URL}/{arc}")
    run(f"tar -xzf {dst} -C {LLAMA_BIN_DIR}")

def find_llama_env(root: Path):
    bins = [b for b in root.rglob("llama-server") if b.is_file()]
    if not bins:
        return None, ""
    server_bin = str(bins[0])
    os.chmod(server_bin, 0o755)
    so_dirs = sorted({str(p.parent) for p in root.rglob("*.so*")})
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_path = ":".join([*so_dirs, *([existing] if existing else [])])
    return server_bin, ld_path

server_bin, ld_path = find_llama_env(LLAMA_BIN_DIR)
prebuilt_ok = False
if server_bin:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_path
    res = subprocess.run(
        [server_bin, "--version"], env=env, capture_output=True, text=True
    )
    if res.returncode == 0:
        prebuilt_ok = True
        print(f"\\nPrebuilt llama-server OK: {server_bin}")
        print(res.stdout.strip() or res.stderr.strip())
    else:
        print(f"\\nPrebuilt llama-server failed (rc={res.returncode}):\\n{res.stderr}")

setup_mode = "prebuilt_b13005"
if not prebuilt_ok:
    setup_mode = "source_build_b13005"
    print("\\n=== Falling back to building llama.cpp b13005 from source ===")
    if Path("/content/llama.cpp").exists():
        shutil.rmtree("/content/llama.cpp")
    run(
        "git clone --depth 1 --branch b13005 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp"
    )
    run(
        'cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;80;89" -DLLAMA_CURL=OFF'
    )
    run(
        'cmake --build /content/llama.cpp/build --config Release -j"$(nproc)" --target llama-server'
    )
    server_bin = "/content/llama.cpp/build/bin/llama-server"
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_path = (
        f"/content/llama.cpp/build/bin:{existing}"
        if existing
        else "/content/llama.cpp/build/bin"
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ld_path
    res = subprocess.run(
        [server_bin, "--version"], env=env, capture_output=True, text=True, check=True
    )
    print(f"Source-built llama-server OK: {server_bin}")
    print(res.stdout.strip() or res.stderr.strip())

Path("/content/llama_env.json").write_text(
    json.dumps(
        {
            "server_bin": server_bin,
            "ld_library_path": ld_path,
            "setup_mode": setup_mode,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print(f"\\nSaved /content/llama_env.json (mode={setup_mode})")
'''

    cell2_download = r'''
# @title 2. Download Qwen4-35B-A3B-Uncensored-GGUF & Pre-Cache Qwen-Image-2.1-Uncensored-Omni
import json
import re
import subprocess
import time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

IMAGE_QUANT_VARIANT = "auto"  # @param ["auto", "nf4", "fp8", "bf16"]
PRECACHE_IMAGE_MODEL = True  # @param {type:"boolean"}

LLM_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"

vram_mb = int(
    subprocess.check_output(
        "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits",
        shell=True,
        text=True,
    )
    .strip()
    .splitlines()[0]
    .strip()
)

# 1) Auto-size AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF to GPU VRAM
if vram_mb >= 38000:
    model_file = "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
elif vram_mb >= 21000:
    model_file = "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"
else:
    model_file = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"

def resolve_gguf_shards(repo_id: str, base_filename: str):
    """Resolve either a single GGUF file or multi-part split shards (e.g. -00001-of-00002.gguf)."""
    stem = base_filename[:-5] if base_filename.endswith(".gguf") else base_filename
    shard_re = re.compile(rf"^{re.escape(stem)}-\d{{5}}-of-\d{{5}}\.gguf$")
    try:
        top_files = [f for f in HfApi().list_repo_files(repo_id) if "/" not in f and f.endswith(".gguf")]
        if base_filename in top_files:
            return [base_filename]
        shards = sorted(f for f in top_files if shard_re.match(f))
        if shards:
            return shards
    except Exception as exc:
        print(f"Warning: could not list repo files on {repo_id} ({exc}); assuming 2-part split.")
    return [f"{stem}-00001-of-00002.gguf", f"{stem}-00002-of-00002.gguf"]

model_dir = Path("/content/models")
model_dir.mkdir(parents=True, exist_ok=True)
shard_files = resolve_gguf_shards(LLM_REPO, model_file)

print(f"Detected GPU VRAM: {vram_mb} MiB -> Selected LLM quant: {model_file}")
print(f"Resolved GGUF file(s) ({len(shard_files)}): {shard_files}")

t0 = time.time()
total_bytes = 0
any_downloaded = False
for shard in shard_files:
    shard_path = model_dir / shard
    shard_url = f"https://huggingface.co/{LLM_REPO}/resolve/main/{shard}"
    if (
        shard_path.exists()
        and shard_path.stat().st_size > 500_000_000
        and not (model_dir / f"{shard}.aria2").exists()
    ):
        print(f"Shard already downloaded: {shard_path} ({shard_path.stat().st_size / 1e9:.2f} GB)")
    else:
        any_downloaded = True
        print(f"Downloading {shard}...")
        cmd = [
            "aria2c",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
            "--file-allocation=none",
            "--continue=true",
            "--max-tries=5",
            "--retry-wait=3",
            "--summary-interval=15",
            "-d",
            str(model_dir),
            "-o",
            shard,
            shard_url,
        ]
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            print(f"aria2c exited with {res.returncode} for {shard}; falling back to hf_hub_download...")
            hf_hub_download(
                repo_id=LLM_REPO,
                filename=shard,
                local_dir=str(model_dir),
            )
    total_bytes += shard_path.stat().st_size

dl_seconds = round(time.time() - t0, 2) if any_downloaded else 0.0
primary_file = shard_files[0]
model_path = model_dir / primary_file
size_gb = round(total_bytes / 1e9, 2)
print(f"LLM ready: {model_path} ({len(shard_files)} file(s)) | Total size: {size_gb} GB | Download time: {dl_seconds} s")

Path("/content/model_info.json").write_text(
    json.dumps(
        {
            "model_file": primary_file,
            "model_files": shard_files,
            "model_path": str(model_path),
            "size_gb": size_gb,
            "download_seconds": dl_seconds,
            "vram_total_mb": vram_mb,
        },
        indent=2,
    ),
    encoding="utf-8",
)

# 2) Auto-size chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized
IMAGE_BASE_REPO = "Qwen/Qwen-Image-2.1"
IMAGE_QUANT_REPO = "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized"
IMAGE_TURBO_LORA = "chatrlabs-omni-turbo-4step-fp32.safetensors"

variant_map = {
    "nf4": "qwen-image-2.1-step90000-NF4-bnb",
    "fp8": "qwen-image-2.1-step90000-FP8-torchao",
    "bf16": "qwen-image-2.1-step90000-BF16",
}
if IMAGE_QUANT_VARIANT in variant_map:
    image_subfolder = variant_map[IMAGE_QUANT_VARIANT]
elif vram_mb >= 38000:
    image_subfolder = "qwen-image-2.1-step90000-FP8-torchao"
else:
    image_subfolder = "qwen-image-2.1-step90000-NF4-bnb"

print(f"\nSelected Qwen-Image-2.1 transformer: {IMAGE_QUANT_REPO}/{image_subfolder}")
print(f"Selected 4-step Turbo LoRA: {IMAGE_TURBO_LORA}")

img_dl_seconds = 0.0
if PRECACHE_IMAGE_MODEL:
    t_img = time.time()
    print("\n=== Pre-caching Qwen/Qwen-Image-2.1 base text_encoder, processor & VAE (skipping base transformer) ===")
    snapshot_download(
        repo_id=IMAGE_BASE_REPO,
        ignore_patterns=["transformer/*", "transformer/**"],
    )
    print(f"=== Pre-caching quantized transformer: {image_subfolder} ===")
    snapshot_download(
        repo_id=IMAGE_QUANT_REPO,
        allow_patterns=[f"{image_subfolder}/*"],
    )
    print(f"=== Pre-caching 4-step Turbo LoRA: {IMAGE_TURBO_LORA} ===")
    hf_hub_download(
        repo_id=IMAGE_QUANT_REPO,
        filename=IMAGE_TURBO_LORA,
    )
    img_dl_seconds = round(time.time() - t_img, 2)
    print(f"Qwen-Image-2.1 cache ready in {img_dl_seconds} s")

Path("/content/image_info.json").write_text(
    json.dumps(
        {
            "base_repo": IMAGE_BASE_REPO,
            "quant_repo": IMAGE_QUANT_REPO,
            "transformer_subfolder": image_subfolder,
            "turbo_lora": IMAGE_TURBO_LORA,
            "variant": IMAGE_QUANT_VARIANT,
            "precached": bool(PRECACHE_IMAGE_MODEL),
            "download_seconds": img_dl_seconds,
            "vram_total_mb": vram_mb,
        },
        indent=2,
    ),
    encoding="utf-8",
)
'''

    cell3_llama = r'''
# @title 3. Launch Private llama-server (127.0.0.1:18080) & Smoke Test
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

def pick_free_port(preferred=18080):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

llama_env = json.loads(Path("/content/llama_env.json").read_text(encoding="utf-8"))
model_info = json.loads(Path("/content/model_info.json").read_text(encoding="utf-8"))
SERVER_BIN = llama_env["server_bin"]
MODEL_PATH = model_info["model_path"]
LOG_PATH = Path("/content/llama-server.log")

subprocess.run("pkill -f llama-server || true", shell=True)
time.sleep(1)

# Always bind private loopback port 18080 (never Colab's reserved default proxy port).
LLAMA_PORT = pick_free_port(18080)
print(f"Using private loopback port: 127.0.0.1:{LLAMA_PORT}")

vram_mb = int(model_info.get("vram_total_mb") or 0)
if not vram_mb:
    try:
        vram_mb = int(
            subprocess.check_output(
                "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits",
                shell=True,
                text=True,
            )
            .strip()
            .splitlines()[0]
            .strip()
        )
    except Exception:
        vram_mb = 0

if vram_mb >= 38000:
    ctx_ladder = [131072, 65536, 32768]
elif vram_mb >= 21000:
    ctx_ladder = [65536, 32768, 16384]
else:
    ctx_ladder = [32768, 16384, 8192]
print(f"Detected VRAM: {vram_mb} MiB -> Context window ladder: {ctx_ladder}")

env = os.environ.copy()
if llama_env.get("ld_library_path"):
    env["LD_LIBRARY_PATH"] = llama_env["ld_library_path"]

base_common = [
    SERVER_BIN,
    "-m",
    MODEL_PATH,
    "--host",
    "127.0.0.1",
    "--port",
    str(LLAMA_PORT),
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
    "qwen4-35b-a3b-uncensored",
]

attempts = [
    (
        f"ple_cpu_c{ctx}",
        ctx,
        base_common
        + ["-ngl", "99", "-ot", r"per_layer_token_embd\.weight=CPU", "-c", str(ctx)],
    )
    for ctx in ctx_ladder
] + [
    (f"fallback_fit_c{ctx_ladder[1]}", ctx_ladder[1], base_common + ["-ngl", "99", "--fit", "on", "-c", str(ctx_ladder[1])]),
    (f"fallback_fit_c{ctx_ladder[-1]}", ctx_ladder[-1], base_common + ["-ngl", "99", "--fit", "on", "-c", str(ctx_ladder[-1])]),
    ("fallback_ngl32_c8192", 8192, base_common + ["-ngl", "32", "-c", "8192"]),
]

def tail_log(n=30):
    if not LOG_PATH.exists():
        return ""
    lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-n:])

healthy = False
load_seconds = None
used_profile = None
used_ctx_size = None

for profile_name, ctx_size, cmd in attempts:
    subprocess.run("pkill -f llama-server || true", shell=True)
    time.sleep(1)
    print(f"Launching llama-server [{profile_name}, ctx={ctx_size}] on 127.0.0.1:{LLAMA_PORT}...")
    print(" ".join(cmd))
    log_fh = open(LOG_PATH, "w", encoding="utf-8")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )

    deadline = t0 + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[{profile_name}] Process exited early with code {proc.returncode}.")
            print("--- Last 30 lines of /content/llama-server.log ---")
            print(tail_log(30))
            break
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{LLAMA_PORT}/health", timeout=2
            ) as r:
                if r.status == 200:
                    load_seconds = round(time.time() - t0, 2)
                    healthy = True
                    used_profile = profile_name
                    used_ctx_size = ctx_size
                    break
        except urllib.error.HTTPError:
            pass
        except Exception:
            pass
        time.sleep(1)

    log_fh.close()
    if healthy:
        break

if not healthy:
    raise RuntimeError(
        "llama-server failed to become healthy on all launch profiles. Check /content/llama-server.log."
    )

Path("/content/server_info.json").write_text(
    json.dumps(
        {
            "llama_port": LLAMA_PORT,
            "profile": used_profile,
            "ctx_size": used_ctx_size,
            "load_seconds": load_seconds,
        },
        indent=2,
    ),
    encoding="utf-8",
)

print(f"\nMODEL_LOAD_SECONDS={load_seconds} (profile={used_profile}, ctx_size={used_ctx_size})")

print("\n=== GPU & RAM Usage ===")
print(
    subprocess.check_output(
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv",
        shell=True,
        text=True,
    ).strip()
)
print(subprocess.check_output("free -h", shell=True, text=True).strip())

print("\n=== LLM Smoke Test ===")
payload = json.dumps(
    {
        "model": "qwen4-35b-a3b-uncensored",
        "messages": [{"role": "user", "content": "Say hello in 5 words."}],
        "max_tokens": 64,
        "temperature": 0.7,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req, timeout=120) as resp:
    data = json.loads(resp.read().decode("utf-8"))

reply = data["choices"][0]["message"].get("content", "")
timings = data.get("timings", {})
tps = timings.get("predicted_per_second")
if not tps and timings.get("predicted_n") and timings.get("predicted_ms"):
    tps = timings["predicted_n"] / (timings["predicted_ms"] / 1000.0)
print(f"Reply: {reply!r}")
print(f"Speed: {tps:.2f} tokens/sec" if tps else f"Usage: {data.get('usage')}")
'''

    # Embed gpu_bridge.py verbatim as readable multiline raw string (fallback to repr if needed).
    if "'''" not in bridge_src and not bridge_src.endswith("\\"):
        embedded_literal = "r'''" + bridge_src + "'''"
    else:
        embedded_literal = repr(bridge_src)

    supervisor_src = r'''"""Lightweight auto-restart supervisor for /content/gpu_bridge.py."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BRIDGE_SCRIPT = Path(os.environ.get("BRIDGE_SCRIPT", "/content/gpu_bridge.py"))
BRIDGE_LOG = Path(os.environ.get("BRIDGE_LOG", "/content/gpu_bridge.log"))
PID_FILE = Path("/content/bridge_supervisor.pid")

_stopping = False
_child = None


def _handle_stop(signum, _frame):
    global _stopping
    _stopping = True
    if _child is not None and _child.poll() is None:
        try:
            _child.terminate()
        except Exception:
            pass


def main():
    global _child
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    backoff = 1.5
    while not _stopping:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(BRIDGE_LOG, "a", encoding="utf-8") as log_fh:
            log_fh.write(f"\n[{ts}] [supervisor] Starting {BRIDGE_SCRIPT}...\n")
            log_fh.flush()
            _child = subprocess.Popen(
                [sys.executable, str(BRIDGE_SCRIPT)],
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=os.environ.copy(),
            )
            rc = _child.wait()
            ts_end = time.strftime("%Y-%m-%d %H:%M:%S")
            log_fh.write(
                f"[{ts_end}] [supervisor] gpu_bridge.py exited (rc={rc}).\n"
            )
            log_fh.flush()

        if _stopping:
            break
        time.sleep(backoff)


if __name__ == "__main__":
    main()
'''

    cell4_bridge = f'''
# @title 5. Deploy & Start Unified FastAPI GPU Bridge (127.0.0.1:18000, Supervised & Bearer-Locked)
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GPU_BRIDGE_SRC = {embedded_literal}
SUPERVISOR_SRC = {supervisor_src!r}

bridge_script = Path("/content/gpu_bridge.py")
bridge_script.write_text(GPU_BRIDGE_SRC, encoding="utf-8")
print(f"Wrote {{bridge_script}} ({{len(GPU_BRIDGE_SRC)}} bytes)")

supervisor_script = Path("/content/bridge_supervisor.py")
supervisor_script.write_text(SUPERVISOR_SRC, encoding="utf-8")
print(f"Wrote {{supervisor_script}} ({{len(SUPERVISOR_SRC)}} bytes)")

auth_file = Path("/content/bridge_auth.json")
if auth_file.exists():
    BRIDGE_API_KEY = json.loads(auth_file.read_text(encoding="utf-8")).get("api_key", "")
else:
    BRIDGE_API_KEY = ""
if not BRIDGE_API_KEY:
    BRIDGE_API_KEY = secrets.token_urlsafe(32)
    auth_file.write_text(json.dumps({{"api_key": BRIDGE_API_KEY}}, indent=2), encoding="utf-8")

def pick_bridge_port(preferred=18000):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

# Stop any prior supervisor, bridge, or isolated image worker cleanly.
subprocess.run("pkill -f '/content/bridge_supervisor.py' || true", shell=True)
subprocess.run("pkill -f '/content/gpu_bridge.py' || true", shell=True)
time.sleep(1.5)

BRIDGE_PORT = pick_bridge_port(18000)
BRIDGE_LOG = Path("/content/gpu_bridge.log")
BRIDGE_LOG.write_text("", encoding="utf-8")

env = os.environ.copy()
env["BRIDGE_API_KEY"] = BRIDGE_API_KEY
env["BRIDGE_HOST"] = "127.0.0.1"
env["BRIDGE_PORT"] = str(BRIDGE_PORT)
env["BRIDGE_SCRIPT"] = str(bridge_script)
env["BRIDGE_LOG"] = str(BRIDGE_LOG)
env["PYTHONUNBUFFERED"] = "1"

_sup_proc = subprocess.Popen(
    [sys.executable, str(supervisor_script)],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    env=env,
    start_new_session=True,
)

ready = False
deadline = time.time() + 45
while time.time() < deadline:
    if _sup_proc.poll() is not None:
        print(BRIDGE_LOG.read_text(encoding="utf-8", errors="replace")[-3000:])
        raise RuntimeError(f"bridge_supervisor.py exited early with code {{_sup_proc.returncode}}")
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{{BRIDGE_PORT}}/api/gpu/status",
            headers={{"Authorization": f"Bearer {{BRIDGE_API_KEY}}"}},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            if r.status == 200:
                status_payload = json.loads(r.read().decode("utf-8"))
                ready = True
                break
    except Exception:
        time.sleep(0.75)

if not ready:
    print(BRIDGE_LOG.read_text(encoding="utf-8", errors="replace")[-3000:])
    raise RuntimeError("GPU Bridge did not become healthy within 45s.")

# Verify unauthenticated requests are rejected (401/403).
try:
    urllib.request.urlopen(f"http://127.0.0.1:{{BRIDGE_PORT}}/api/gpu/status", timeout=3)
    raise RuntimeError("SECURITY ERROR: unauthenticated /api/gpu/status unexpectedly succeeded!")
except urllib.error.HTTPError as e:
    assert e.code in (401, 403), f"Expected 401/403 without token, got {{e.code}}"
    print(f"Auth check OK: unauthenticated request rejected with HTTP {{e.code}}")

Path("/content/bridge_info.json").write_text(
    json.dumps(
        {{
            "bridge_port": BRIDGE_PORT,
            "bridge_script": str(bridge_script),
            "supervisor_script": str(supervisor_script),
            "log_path": str(BRIDGE_LOG),
        }},
        indent=2,
    ),
    encoding="utf-8",
)
print(f"Supervised GPU Bridge live at http://127.0.0.1:{{BRIDGE_PORT}}")
print(json.dumps(status_payload, indent=2))
'''

    tunnel_runner_src = r'''"""Persistent public tunnel supervisor for Qwen Harness Cell 6."""
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LOG_PATH = Path(os.environ.get("TUNNEL_LOG", "/content/harness_tunnel.log"))
PROVIDER = os.environ.get("TUNNEL_PROVIDER", "gradio").strip().lower()
PORT = int(os.environ.get("HARNESS_PORT", "18100"))
NGROK_TOKEN = os.environ.get("NGROK_AUTHTOKEN", "").strip()
CF_BIN = os.environ.get("CF_BIN", "/usr/local/bin/cloudflared")
FRPC_BIN = os.environ.get("FRPC_BIN", "/usr/local/bin/frpc_linux_amd64")


def _log(msg: str) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
        fh.flush()


def _stream_cmd(cmd: list[str], *, keep_stdin_open: bool = False) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if keep_stdin_open else subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        proc.wait()


def main() -> None:
    _log(f"[runner] Starting tunnel provider={PROVIDER} for 127.0.0.1:{PORT}")
    if PROVIDER == "gradio":
        remote_host, remote_port = "gradio-live.com", 7000
        try:
            with urllib.request.urlopen("https://api.gradio.app/v2/tunnel-request", timeout=15) as r:
                payload = json.loads(r.read().decode("utf-8"))
                if isinstance(payload, list) and payload:
                    remote_host = str(payload[0].get("host") or remote_host)
                    remote_port = int(payload[0].get("port") or remote_port)
        except Exception as exc:
            _log(f"[runner] tunnel-request lookup failed ({exc}); using default {remote_host}:{remote_port}")
        share_token = secrets.token_urlsafe(32)
        _stream_cmd(
            [
                FRPC_BIN,
                "http",
                "-n",
                share_token,
                "-l",
                str(PORT),
                "-i",
                "127.0.0.1",
                "--uc",
                "--sd",
                "random",
                "--ue",
                "--server_addr",
                f"{remote_host}:{remote_port}",
                "--disable_log_color",
            ],
            keep_stdin_open=False,
        )
    elif PROVIDER == "localhost.run":
        _stream_cmd(
            [
                "ssh",
                "-T",
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
                "-o", "BatchMode=yes",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
                "-o", "ExitOnForwardFailure=yes",
                "-R", f"80:127.0.0.1:{PORT}",
                "nokey@localhost.run",
            ],
            keep_stdin_open=True,
        )
    elif PROVIDER == "pinggy":
        import pinggy  # type: ignore

        tunnel = pinggy.start_tunnel(
            forwardto=f"127.0.0.1:{PORT}",
            allowpreflight=True,
            autoreconnect=True,
        )
        for u in getattr(tunnel, "urls", []) or []:
            _log(f"TUNNEL_URL={u}")
        tunnel.wait()
    elif PROVIDER == "cloudflared":
        _stream_cmd(
            [
                CF_BIN,
                "tunnel",
                "--no-autoupdate",
                "--protocol",
                "http2",
                "--url",
                f"http://127.0.0.1:{PORT}",
            ],
            keep_stdin_open=False,
        )
    elif PROVIDER == "ngrok":
        from pyngrok import ngrok  # type: ignore

        if NGROK_TOKEN:
            ngrok.set_auth_token(NGROK_TOKEN)
        t = ngrok.connect(PORT, "http")
        _log(f"TUNNEL_URL={t.public_url}")
        while True:
            time.sleep(30)
    else:
        raise SystemExit(f"Unsupported TUNNEL_PROVIDER: {PROVIDER}")


if __name__ == "__main__":
    main()
'''

    cell5_harness = f'''
# @title 6. Start Full Harness Backend & Public Magic Link (GitHub Pages — Laptop & Phone)
GITHUB_REPO_URL = "https://github.com/christbinea/qwen-harness.git"  # @param {{type:"string"}}
GITHUB_PAGES_URL = "https://christbinea.github.io/qwen-harness/"  # @param {{type:"string"}}
TUNNEL_PROVIDER = "gradio"  # @param ["gradio", "pinggy", "cloudflared", "ngrok", "localhost.run"]
NGROK_AUTHTOKEN = ""  # @param {{type:"string"}}

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

repo_dir = Path("/content/qwen-harness")
if GITHUB_REPO_URL.strip():
    if (repo_dir / ".git").exists():
        print("Updating existing repo at /content/qwen-harness...")
        fetch_rc = subprocess.run(
            ["git", "-C", str(repo_dir), "fetch", "origin", "main", "--depth", "1"],
            check=False,
        ).returncode
        if fetch_rc == 0:
            subprocess.run(["git", "-C", str(repo_dir), "reset", "--hard", "origin/main"], check=False)
        else:
            subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    else:
        print(f"Cloning {{GITHUB_REPO_URL.strip()}}...")
        subprocess.run(["git", "clone", "--depth", "1", GITHUB_REPO_URL.strip(), str(repo_dir)], check=True)
elif not (repo_dir / "backend" / "server.py").exists():
    raise RuntimeError(
        "Set GITHUB_REPO_URL to your GitHub repo URL (e.g. https://github.com/<user>/qwen-harness.git) "
        "or upload the repo to /content/qwen-harness first."
    )

# Install lightweight harness backend dependencies without touching torch/CUDA.
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "fastapi",
        "uvicorn",
        "httpx",
        "pydantic",
        "pillow",
        "python-multipart",
        "ddgs",
        "beautifulsoup4",
        "qrcode",
    ],
    check=False,
)

bridge_info = (
    json.loads(Path("/content/bridge_info.json").read_text(encoding="utf-8"))
    if Path("/content/bridge_info.json").exists()
    else {{}}
)
auth_info = (
    json.loads(Path("/content/bridge_auth.json").read_text(encoding="utf-8"))
    if Path("/content/bridge_auth.json").exists()
    else {{}}
)
BRIDGE_PORT = int(globals().get("BRIDGE_PORT") or bridge_info.get("bridge_port", 18000))
BRIDGE_API_KEY = globals().get("BRIDGE_API_KEY") or auth_info.get("api_key", "")
if not BRIDGE_API_KEY:
    raise RuntimeError("BRIDGE_API_KEY not found. Run Cell 5 first.")

def _check_local_bridge(port: int, api_key: str) -> bool:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{{port}}/api/gpu/status",
            headers={{"Authorization": f"Bearer {{api_key}}"}},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

# Sync updated gpu_bridge.py from repo before checking/starting the local GPU Bridge.
repo_bridge = repo_dir / "colab" / "gpu_bridge.py"
bridge_script = Path(bridge_info.get("bridge_script", "/content/gpu_bridge.py"))
if repo_bridge.is_file() and (
    not bridge_script.exists() or repo_bridge.read_bytes() != bridge_script.read_bytes()
):
    print("Syncing updated colab/gpu_bridge.py -> /content/gpu_bridge.py and restarting GPU Bridge...")
    bridge_script.write_bytes(repo_bridge.read_bytes())
    subprocess.run("pkill -f '/content/bridge_supervisor.py' || true", shell=True)
    subprocess.run("pkill -f '/content/gpu_bridge.py' || true", shell=True)
    time.sleep(1.2)

# Ensure local GPU Bridge (port 18000) is alive before booting Full Harness.
if not _check_local_bridge(BRIDGE_PORT, BRIDGE_API_KEY):
    print(f"GPU Bridge not responding on 127.0.0.1:{{BRIDGE_PORT}}; auto-starting...")
    bridge_script = Path(bridge_info.get("bridge_script", "/content/gpu_bridge.py"))
    supervisor_script = Path(bridge_info.get("supervisor_script", "/content/bridge_supervisor.py"))
    bridge_log = Path(bridge_info.get("log_path", "/content/gpu_bridge.log"))
    if bridge_script.exists():
        b_env = os.environ.copy()
        b_env["BRIDGE_API_KEY"] = BRIDGE_API_KEY
        b_env["BRIDGE_HOST"] = "127.0.0.1"
        b_env["BRIDGE_PORT"] = str(BRIDGE_PORT)
        b_env["BRIDGE_SCRIPT"] = str(bridge_script)
        b_env["BRIDGE_LOG"] = str(bridge_log)
        b_env["PYTHONUNBUFFERED"] = "1"
        target_script = supervisor_script if supervisor_script.exists() else bridge_script
        subprocess.Popen(
            [sys.executable, str(target_script)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=b_env,
            start_new_session=True,
        )
        b_deadline = time.time() + 45
        while time.time() < b_deadline:
            if _check_local_bridge(BRIDGE_PORT, BRIDGE_API_KEY):
                print(f"GPU Bridge auto-started on http://127.0.0.1:{{BRIDGE_PORT}}")
                break
            time.sleep(0.75)
        else:
            print("[WARN] GPU Bridge did not come up within 45s; continuing with Full Harness boot.")
    else:
        print("[WARN] /content/gpu_bridge.py not found; run Cell 5 so GPU endpoints work.")

data_dir = Path("/content/harness_data")
data_dir.mkdir(parents=True, exist_ok=True)
drive_ws = Path("/content/drive/MyDrive/qwen-harness-workspace")
ws_dir = drive_ws if Path("/content/drive/MyDrive").exists() else Path("/content/harness_workspace")
ws_dir.mkdir(parents=True, exist_ok=True)

cfg_path = data_dir / "config.json"
existing_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {{}}
existing_cfg.update(
    {{
        "colab_base_url": f"http://127.0.0.1:{{BRIDGE_PORT}}",
        "colab_api_key": BRIDGE_API_KEY,
        "active_workspace_path": str(ws_dir),
    }}
)
cfg_path.write_text(json.dumps(existing_cfg, indent=2), encoding="utf-8")

HARNESS_PORT = 18100
subprocess.run("pkill -f 'uvicorn backend.server:app.*18100' || true", shell=True)
subprocess.run("pkill -f '/content/harness_tunnel_runner.py' || true", shell=True)
subprocess.run("pkill -f 'frpc_linux_amd64' || true", shell=True)
subprocess.run("pkill -f 'nokey@localhost.run' || true", shell=True)
subprocess.run(f"pkill -f 'cloudflared.*127\\\\.0\\\\.0\\\\.1:{{HARNESS_PORT}}' || true", shell=True)
time.sleep(1.0)

env = os.environ.copy()
env["QWEN_HARNESS_ACCESS_TOKEN"] = BRIDGE_API_KEY
env["QWEN_HARNESS_CONFIG_PATH"] = str(cfg_path)
env["QWEN_HARNESS_DB_PATH"] = str(data_dir / "harness.db")
env["QWEN_HARNESS_MCP_CONFIG_PATH"] = str(data_dir / "mcp_servers.json")
env["QWEN_HARNESS_WORKSPACE"] = str(ws_dir)
env["QWEN_HARNESS_CONNECT_MCP"] = "0"
env["PYTHONUNBUFFERED"] = "1"

harness_log = Path("/content/harness_server.log")
harness_log_fh = open(harness_log, "w", encoding="utf-8")
subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(HARNESS_PORT),
    ],
    cwd=str(repo_dir),
    env=env,
    stdout=harness_log_fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

ready = False
deadline = time.time() + 45
while time.time() < deadline:
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{{HARNESS_PORT}}/api/health",
            headers={{"Authorization": f"Bearer {{BRIDGE_API_KEY}}"}},
        )
        with urllib.request.urlopen(req, timeout=3) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(0.75)

if not ready:
    print(harness_log.read_text(encoding="utf-8", errors="replace")[-3000:])
    raise RuntimeError("Full Harness backend did not start within 45s.")

# Verify unauthenticated requests are rejected (401).
try:
    urllib.request.urlopen(f"http://127.0.0.1:{{HARNESS_PORT}}/api/health", timeout=3)
    raise RuntimeError("SECURITY ERROR: unauthenticated /api/health succeeded!")
except urllib.error.HTTPError as e:
    assert e.code == 401, f"Expected 401 without token, got {{e.code}}"
    print("Harness Auth OK: unauthenticated request rejected with HTTP 401")

# Write persistent tunnel runner script (keeps SSH stdin open after cell returns).
TUNNEL_RUNNER_SRC = {tunnel_runner_src!r}
runner_script = Path("/content/harness_tunnel_runner.py")
runner_script.write_text(TUNNEL_RUNNER_SRC, encoding="utf-8")

pages_origin = "https://christbinea.github.io"
if GITHUB_PAGES_URL.strip():
    parsed_pages = urllib.parse.urlparse(GITHUB_PAGES_URL.strip())
    if parsed_pages.scheme and parsed_pages.netloc:
        pages_origin = f"{{parsed_pages.scheme}}://{{parsed_pages.netloc}}"

URL_PATTERNS = {{
    "gradio": re.compile(r"https://[a-zA-Z0-9.-]+\\.gradio\\.live"),
    "localhost.run": re.compile(r"https://[a-zA-Z0-9.-]+\\.lhr\\.(?:life|rocks)"),
    "pinggy": re.compile(r"https://[a-zA-Z0-9.-]+\\.(?:pinggy\\.net|pinggy\\.link|pinggy\\.online|pinggy-free\\.link)"),
    "cloudflared": re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com"),
    "ngrok": re.compile(r"https://[a-zA-Z0-9.-]+\\.ngrok(?:-free)?\\.(?:app|dev|io)"),
}}

def _provider_extra_headers(provider: str) -> dict:
    if provider == "pinggy":
        return {{"X-Pinggy-No-Screen": "1"}}
    if provider == "ngrok":
        return {{"ngrok-skip-browser-warning": "true"}}
    return {{}}

FRPC_URL = "https://cdn-media.huggingface.co/frpc-gradio-0.3/frpc_linux_amd64"
FRPC_SHA256 = "c791d1f047b41ff5885772fc4bf20b797c6059bbd82abb9e31de15e55d6a57c4"

def _verify_sha256(path: Path, expected: str) -> bool:
    if not path.exists():
        return False
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected.lower()

def _prepare_provider(provider: str) -> str:
    if provider == "gradio":
        frpc_bin = Path("/usr/local/bin/frpc_linux_amd64")
        if frpc_bin.exists() and not _verify_sha256(frpc_bin, FRPC_SHA256):
            print("[WARN] Cached frpc_linux_amd64 checksum mismatch; re-downloading...")
            frpc_bin.unlink(missing_ok=True)
        if not frpc_bin.exists():
            print("Downloading Gradio frpc tunnel binary...")
            subprocess.run(["curl", "-fsSL", "-o", str(frpc_bin), FRPC_URL], check=True)
            if not _verify_sha256(frpc_bin, FRPC_SHA256):
                frpc_bin.unlink(missing_ok=True)
                raise RuntimeError("Downloaded frpc_linux_amd64 failed SHA-256 verification.")
        os.chmod(frpc_bin, 0o755)
        return str(frpc_bin)
    if provider == "pinggy":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pinggy"], check=True)
    elif provider == "ngrok":
        tok = (NGROK_AUTHTOKEN or os.environ.get("NGROK_AUTHTOKEN", "")).strip()
        if not tok:
            raise RuntimeError("Set NGROK_AUTHTOKEN above when TUNNEL_PROVIDER='ngrok'.")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyngrok"], check=True)
    elif provider == "cloudflared":
        cf_bin = Path("/usr/local/bin/cloudflared")
        if not cf_bin.exists():
            print("Installing cloudflared...")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "-o",
                    str(cf_bin),
                    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                ],
                check=True,
            )
            os.chmod(cf_bin, 0o755)
        return str(cf_bin)
    return "/usr/local/bin/cloudflared"

def _kill_tunnels() -> None:
    subprocess.run("pkill -f '/content/harness_tunnel_runner.py' || true", shell=True)
    subprocess.run("pkill -f 'frpc_linux_amd64' || true", shell=True)
    subprocess.run("pkill -f 'nokey@localhost.run' || true", shell=True)
    subprocess.run(f"pkill -f 'cloudflared.*127\\\\.0\\\\.0\\\\.1:{{HARNESS_PORT}}' || true", shell=True)
    time.sleep(0.8)

def _start_and_verify_tunnel(provider: str) -> tuple[str, bool, Path]:
    cf_log = Path("/content/harness_tunnel.log")
    _kill_tunnels()
    cf_log.write_text("", encoding="utf-8")
    bin_path = _prepare_provider(provider)

    t_env = os.environ.copy()
    t_env["TUNNEL_LOG"] = str(cf_log)
    t_env["TUNNEL_PROVIDER"] = provider
    t_env["HARNESS_PORT"] = str(HARNESS_PORT)
    t_env["FRPC_BIN"] = bin_path if provider == "gradio" else "/usr/local/bin/frpc_linux_amd64"
    t_env["CF_BIN"] = bin_path if provider == "cloudflared" else "/usr/local/bin/cloudflared"
    t_env["NGROK_AUTHTOKEN"] = (NGROK_AUTHTOKEN or os.environ.get("NGROK_AUTHTOKEN", "")).strip()
    t_env["PYTHONUNBUFFERED"] = "1"

    subprocess.Popen(
        [sys.executable, str(runner_script)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=t_env,
        start_new_session=True,
    )

    url_re = URL_PATTERNS[provider]
    url = ""
    t_deadline = time.time() + 45
    while time.time() < t_deadline:
        txt = cf_log.read_text(encoding="utf-8", errors="replace")
        m = url_re.search(txt)
        if m:
            url = m.group(0)
            break
        time.sleep(1.0)

    if not url:
        return "", False, cf_log

    print(f"Verifying {{provider}} tunnel (Chrome UA + CORS + JSON): {{url}} ...")
    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    extra = _provider_extra_headers(provider)
    verified = False
    for _ in range(12):
        try:
            opt_headers = {{
                "User-Agent": ua,
                "Origin": pages_origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
                **extra,
            }}
            opt_req = urllib.request.Request(
                f"{{url}}/api/health",
                method="OPTIONS",
                headers=opt_headers,
            )
            with urllib.request.urlopen(opt_req, timeout=8) as r_opt:
                if r_opt.status != 200 or not r_opt.headers.get("access-control-allow-origin"):
                    time.sleep(2)
                    continue

            get_headers = {{
                "User-Agent": ua,
                "Origin": pages_origin,
                "Authorization": f"Bearer {{BRIDGE_API_KEY}}",
                **extra,
            }}
            get_req = urllib.request.Request(f"{{url}}/api/health", headers=get_headers)
            with urllib.request.urlopen(get_req, timeout=8) as r_get:
                body_text = r_get.read().decode("utf-8", errors="replace")
                parsed = json.loads(body_text)
                if r_get.status == 200 and r_get.headers.get("access-control-allow-origin") and parsed.get("ok"):
                    verified = True
                    break
        except Exception:
            pass
        time.sleep(2)
    return url, verified, cf_log

selected = TUNNEL_PROVIDER.strip().lower()
if selected == "ngrok":
    provider_order = ["ngrok"]
else:
    provider_order = [selected] + [p for p in ("gradio", "pinggy", "cloudflared", "localhost.run") if p != selected]

active_provider = selected
harness_tunnel_url = ""
tunnel_verified = False
cf_log = Path("/content/harness_tunnel.log")

for cand in provider_order:
    print(f"\\n--- Starting tunnel via {{cand}} ---")
    try:
        u, ok, log_file = _start_and_verify_tunnel(cand)
        cf_log = log_file
        if u:
            active_provider = cand
            harness_tunnel_url = u
            tunnel_verified = ok
        if ok:
            break
        print(f"[WARN] {{cand}} did not pass live verification; trying next provider...")
    except Exception as exc:
        print(f"[WARN] {{cand}} failed to start ({{exc}}); trying next provider...")

if not harness_tunnel_url:
    print(cf_log.read_text(encoding="utf-8", errors="replace")[-2000:])
    raise RuntimeError("Failed to obtain a public HTTPS tunnel URL on all providers.")

if not tunnel_verified:
    print("[WARN] Tunnel URL acquired, but live HTTPS + CORS + JSON verification timed out:")
    print(cf_log.read_text(encoding="utf-8", errors="replace")[-1500:])

pages_base = GITHUB_PAGES_URL.strip().rstrip("/")
if pages_base:
    pages_base += "/"
full_hash = urllib.parse.urlencode({{"backend": harness_tunnel_url, "token": BRIDGE_API_KEY, "ui": "full"}})
simple_hash = urllib.parse.urlencode({{"backend": harness_tunnel_url, "token": BRIDGE_API_KEY, "ui": "simple"}})

bar = "=" * 72
print(bar)
print("  QWEN HARNESS — GITHUB PAGES READY (LAPTOP & PHONE)")
print(bar)
print(f"Tunnel Provider     : {{active_provider}}")
print(f"Harness Backend URL : {{harness_tunnel_url}}")
print(f"Access Token        : {{BRIDGE_API_KEY}}")
print(f"Tunnel Status       : {{'Verified Online (HTTPS + CORS + JSON OK)' if tunnel_verified else 'Warning (check /content/harness_tunnel.log)'}}")
print(f"Workspace           : {{ws_dir}}")
if pages_base:
    print(bar)
    print(f"1-Tap Link (Full Harness Mode — Laptop):\\n  {{pages_base}}#{{full_hash}}")
    print(f"\\n1-Tap Link (Simple Mode — Phone):\\n  {{pages_base}}#{{simple_hash}}")
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(f"{{pages_base}}#{{simple_hash}}")
        qr.print_ascii(invert=True)
    except Exception:
        pass
else:
    print(bar)
    print("Tip: Set GITHUB_PAGES_URL above to print a 1-tap Magic Link for Laptop & Phone.")
print(bar)
'''

    cell6_trellis = r'''
# @title 4. Install & Pre-Cache microsoft/TRELLIS.2-4B (3D Studio)
INSTALL_TRELLIS2 = True  # @param {type:"boolean"}
PRECACHE_TRELLIS2_WEIGHTS = True  # @param {type:"boolean"}
HF_TOKEN = ""  # @param {type:"string"}

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

TRELLIS_REPO_URL = "https://github.com/microsoft/TRELLIS.2.git"
TRELLIS_REPO_DIR = Path("/content/TRELLIS.2")
TRELLIS_MODEL_ID = "microsoft/TRELLIS.2-4B"
TRELLIS_VENV_DIR = Path("/content/trellis2_venv")
TRELLIS_PYTHON = TRELLIS_VENV_DIR / "bin" / "python"
EXT_DIR = Path("/tmp/extensions")
CUDA_WHEELS_INDEX_BASE = "https://pozzettiandrea.github.io/cuda-wheels"
CUDA_WHEELS_RELEASES_BASE = "https://github.com/PozzettiAndrea/cuda-wheels/releases/expanded_assets"
FLEX_GEMM_CACHE_URL = "https://raw.githubusercontent.com/JeffreyXiang/FlexGEMM/main/autotune_cache.json"

token = HF_TOKEN.strip() or os.environ.get("HF_TOKEN", "").strip()
if not token:
    try:
        from google.colab import userdata  # type: ignore

        token = (userdata.get("HF_TOKEN") or "").strip()
    except Exception:
        pass

if token:
    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    print("HF_TOKEN configured for gated TRELLIS.2 dependencies (dinov3 / RMBG-2.0).")
else:
    print(
        "Tip: microsoft/TRELLIS.2-4B uses gated Hugging Face helpers "
        "(facebook/dinov3-vitl16-pretrain-lvd1689m and briaai/RMBG-2.0). "
        "Accept their terms on HF and paste HF_TOKEN above (or store it in Colab Secrets) if downloads fail with 401/403."
    )

def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    if extra:
        env.update(extra)
    return env

def _detect_driver_cuda_version() -> tuple[int, int]:
    """Read driver max CUDA version (major, minor) from nvidia-smi."""
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return (12, 8)

def _detect_gpu_capability() -> tuple[int, int, str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        if out:
            first = out.splitlines()[0]
            name, cc = [p.strip() for p in first.rsplit(",", 1)]
            maj_s, min_s = cc.split(".", 1)
            return int(maj_s), int(min_s), name
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            maj, mn = torch.cuda.get_device_capability(0)
            return int(maj), int(mn), torch.cuda.get_device_name(0)
    except Exception:
        pass
    return (8, 9, "unknown")

def _ensure_uv_cmd() -> list[str]:
    uv_bin = shutil.which("uv")
    if uv_bin:
        return [uv_bin]
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "uv"],
        check=True,
    )
    uv_bin = shutil.which("uv")
    return [uv_bin] if uv_bin else [sys.executable, "-m", "uv"]

def _verify_import(import_stmt: str, py_exe: str | None = None) -> tuple[bool, str]:
    target = py_exe or (str(TRELLIS_PYTHON) if TRELLIS_PYTHON.is_file() else sys.executable)
    res = subprocess.run(
        [target, "-c", import_stmt],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode == 0, out

def _detect_total_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
        m = re.search(r"MemTotal:\s+(\d+)\s+kB", meminfo)
        if m:
            return int(m.group(1)) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 12.0

def _ensure_eigen_headers(target_eigen_dir: Path) -> None:
    """Populate missing eigen submodule headers from Ubuntu libeigen3-dev."""
    if (target_eigen_dir / "Eigen").exists():
        return
    sys_eigen = Path("/usr/include/eigen3/Eigen")
    if sys_eigen.exists():
        target_eigen_dir.mkdir(parents=True, exist_ok=True)
        dst = target_eigen_dir / "Eigen"
        if dst.exists() or dst.is_symlink():
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        shutil.copytree(sys_eigen, dst)
        print(f"Copied system Eigen headers into {dst}")

def _list_cuda_wheel_urls(index_slug: str, release_tag: str) -> list[str]:
    """Fetch prebuilt wheel URLs from GitHub Pages index (no API rate limit), falling back to release HTML."""
    headers = {"User-Agent": "qwen-harness-colab"}
    index_url = f"{CUDA_WHEELS_INDEX_BASE}/{index_slug}/"
    try:
        req = urllib.request.Request(index_url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as r:
            html = r.read().decode("utf-8", errors="replace")
        urls = re.findall(r'href="([^"]+\.whl)"', html)
        if urls:
            return [urllib.parse.urljoin(index_url, u) for u in urls]
    except Exception as exc:
        print(f"[WARN] Could not read wheel index {index_url}: {exc}")

    assets_url = f"{CUDA_WHEELS_RELEASES_BASE}/{release_tag}"
    try:
        req = urllib.request.Request(assets_url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as r:
            html = r.read().decode("utf-8", errors="replace")
        paths = re.findall(r'/PozzettiAndrea/cuda-wheels/releases/download/[^\s"<>]+\.whl', html)
        if paths:
            return [f"https://github.com{p}" for p in paths]
    except Exception as exc:
        print(f"[WARN] Could not read release assets {assets_url}: {exc}")

    return []

def _pick_matching_wheel_urls(urls: list[str], py_tag: str, cu_tag: str, torch_mm: str) -> list[str]:
    """Select Linux x86_64 wheels matching Python/Torch/CUDA with exact version boundaries."""
    py_marker = f"-{py_tag.lower()}-{py_tag.lower()}-"
    torch_compact = torch_mm.replace(".", "")
    cu_m = re.fullmatch(r"cu(\d+)", cu_tag.lower())
    cur_cu_num = int(cu_m.group(1)) if cu_m else None
    cur_cu_major = (cur_cu_num // 10) if cur_cu_num is not None else None

    exact_tokens = (
        f"+{cu_tag.lower()}torch{torch_mm.lower()}-",
        f"+{cu_tag.lower()}torch{torch_compact.lower()}-",
    )
    fallback_pat = re.compile(
        r"\+cu(\d+)torch(?:" + re.escape(torch_mm.lower()) + r"|" + re.escape(torch_compact.lower()) + r")-"
    )

    tier1: list[str] = []
    tier2: list[tuple[tuple[int, int], str]] = []
    seen: set[str] = set()

    for url in urls:
        decoded_name = urllib.parse.unquote(url.rsplit("/", 1)[-1]).lower()
        if (
            "linux" not in decoded_name
            or "x86_64" not in decoded_name
            or "win_amd64" in decoded_name
            or py_marker not in decoded_name
        ):
            continue
        if any(tok in decoded_name for tok in exact_tokens):
            if url not in seen:
                seen.add(url)
                tier1.append(url)
            continue
        if cur_cu_num is not None and cur_cu_major is not None:
            m = fallback_pat.search(decoded_name)
            if m:
                cand_cu = int(m.group(1))
                if cand_cu // 10 == cur_cu_major and url not in seen:
                    seen.add(url)
                    # Prefer closest CUDA minor <= current runtime, then closest > current.
                    sort_key = (0, cur_cu_num - cand_cu) if cand_cu <= cur_cu_num else (1, cand_cu - cur_cu_num)
                    tier2.append((sort_key, url))

    tier2.sort(key=lambda item: item[0])
    return tier1 + [u for _, u in tier2]

def _try_install_prebuilt_wheel(
    name: str,
    pkg_name: str,
    index_slug: str,
    release_tag: str,
    import_check: str,
    *,
    uv_cmd: list[str],
    target_python: str,
    py_tag: str,
    cu_tag: str,
    torch_mm: str,
) -> bool:
    """Install a matching prebuilt CUDA wheel from PozzettiAndrea/cuda-wheels and verify in target venv."""
    if not cu_tag or not torch_mm:
        return False
    all_urls = _list_cuda_wheel_urls(index_slug, release_tag)
    candidates = _pick_matching_wheel_urls(all_urls, py_tag, cu_tag, torch_mm)
    if not candidates:
        print(f"[INFO] No prebuilt wheel found for {name} ({py_tag}/{cu_tag}/torch{torch_mm}).")
        return False

    for wheel_url in candidates[:2]:
        wheel_name = urllib.parse.unquote(wheel_url.rsplit("/", 1)[-1])
        print(f"--- Installing prebuilt wheel for {name}: {wheel_name} ---")
        res = subprocess.run(
            [*uv_cmd, "pip", "install", "--python", target_python, "--no-deps", "--reinstall", wheel_url],
            capture_output=True,
            text=True,
            env=_clean_env(),
            check=False,
        )
        if res.returncode != 0:
            tail = (res.stdout + "\n" + res.stderr).strip()[-1800:]
            print(f"[WARN] Prebuilt wheel install failed for {name} (rc={res.returncode}):\n{tail}")
            continue
        ok, err_out = _verify_import(import_check, target_python)
        if ok:
            print(f"[OK] Installed & verified prebuilt {name} ({wheel_name}).")
            return True
        print(f"[WARN] Prebuilt {name} wheel installed but failed import check:\n{err_out[-1200:]}")
        subprocess.run(
            [*uv_cmd, "pip", "uninstall", "--python", target_python, pkg_name],
            capture_output=True,
            text=True,
            env=_clean_env(),
            check=False,
        )
    return False

def _ensure_flex_gemm_autotune_cache() -> None:
    cache_path = Path.home() / ".flex_gemm" / "autotune_cache.json"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(FLEX_GEMM_CACHE_URL, headers={"User-Agent": "qwen-harness-colab"})
        with urllib.request.urlopen(req, timeout=20) as r:
            cache_path.write_bytes(r.read())
        print(f"[OK] Cached FlexGEMM autotune config at {cache_path}")
    except Exception as exc:
        print(f"[WARN] Could not download FlexGEMM autotune_cache.json ({exc}); first run may autotune.")

failed_steps = []
verify_error = ""
attn_backend = "xformers"
installed_ok = False
py_tag = "cp312"
torch_ver = ""
torch_mm = ""
cu_tag = ""
gpu_cc_major, gpu_cc_minor, gpu_label = _detect_gpu_capability()
driver_cuda = _detect_driver_cuda_version()
total_ram_gb = _detect_total_ram_gb()
safe_max_jobs = "2" if total_ram_gb >= 24.0 else "1"

if driver_cuda >= (12, 8):
    PIN_CU_TAG = "cu128"
    PIN_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
    PIN_TORCH_SPEC = "torch==2.8.0+cu128"
    PIN_TV_SPEC = "torchvision==0.23.0+cu128"
    PIN_XFORMERS_SPEC = "xformers==0.0.32.post2"
    PIN_TORCH_MM = "2.8"
else:
    PIN_CU_TAG = "cu126"
    PIN_TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
    PIN_TORCH_SPEC = "torch==2.6.0+cu126"
    PIN_TV_SPEC = "torchvision==0.21.0+cu126"
    PIN_XFORMERS_SPEC = "xformers==0.0.29.post3"
    PIN_TORCH_MM = "2.6"

if INSTALL_TRELLIS2:
    t0 = time.time()
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["CUDA_HOME"] = "/usr/local/cuda"
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["MAX_JOBS"] = safe_max_jobs
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{gpu_cc_major}.{gpu_cc_minor}"

    print(
        f"Host Colab Python {sys.version_info.major}.{sys.version_info.minor} | "
        f"GPU={gpu_label} (SM {gpu_cc_major}.{gpu_cc_minor}) | Driver CUDA {driver_cuda[0]}.{driver_cuda[1]} | "
        f"RAM={total_ram_gb:.1f} GiB | MAX_JOBS={safe_max_jobs}"
    )
    print(
        f"Isolating TRELLIS.2 in {TRELLIS_VENV_DIR} (Python 3.12 + {PIN_TORCH_SPEC}) — "
        "100% prebuilt CUDA wheels, zero conflict with Qwen-Image-2.1 on host Python."
    )

    print("\n=== [1/6] Installing system dependencies (incl. libeigen3-dev) ===")
    subprocess.run(
        "apt-get update -qq && apt-get install -y -qq ninja-build libopenexr-dev libgl1-mesa-dev libjpeg-dev libeigen3-dev >/dev/null",
        shell=True,
        check=False,
    )

    print(f"\n=== [2/6] Preparing {TRELLIS_REPO_DIR} ===")
    if not TRELLIS_REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", "--recursive", TRELLIS_REPO_URL, str(TRELLIS_REPO_DIR)],
            check=True,
        )
    else:
        print(f"TRELLIS.2 repository already present at {TRELLIS_REPO_DIR}")
    subprocess.run(
        ["git", "-C", str(TRELLIS_REPO_DIR), "submodule", "update", "--init", "--recursive"],
        check=False,
    )
    _ensure_eigen_headers(TRELLIS_REPO_DIR / "o-voxel" / "third_party" / "eigen")

    print(f"\n=== [3/6] Creating isolated Python 3.12 venv at {TRELLIS_VENV_DIR} ===")
    uv_cmd = _ensure_uv_cmd()
    if not TRELLIS_PYTHON.is_file():
        subprocess.run(
            [*uv_cmd, "venv", str(TRELLIS_VENV_DIR), "--python", "3.12", "--seed"],
            check=True,
        )
    else:
        print(f"Reusing existing venv at {TRELLIS_VENV_DIR}")

    target_python = str(TRELLIS_PYTHON)
    res_torch = subprocess.run(
        [
            *uv_cmd,
            "pip",
            "install",
            "--python",
            target_python,
            "--index-url",
            PIN_TORCH_INDEX,
            PIN_TORCH_SPEC,
            PIN_TV_SPEC,
        ],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )
    if res_torch.returncode != 0:
        print((res_torch.stdout + "\n" + res_torch.stderr)[-2000:])
        failed_steps.append(f"venv_torch (rc={res_torch.returncode})")

    py_deps = [
        # Pinned to prevent uv from upgrading torch/torchvision
        PIN_TORCH_SPEC,
        PIN_TV_SPEC,
        # Isolated worker HTTP runtime
        "fastapi",
        "httpx",
        "pydantic",
        # TRELLIS.2 + HF runtime
        "transformers==4.57.3",
        "huggingface-hub",
        "safetensors",
        "accelerate",
        "einops",
        "pillow",
        "scipy",
        "scikit-image",
        "pandas",
        "imageio",
        "imageio-ffmpeg",
        "tqdm",
        "easydict",
        "opencv-python-headless",
        "ninja",
        "trimesh",
        "xatlas",
        "lpips",
        "zstandard",
        "kornia",
        "timm",
        "plyfile",
        "rembg",
        "onnxruntime-gpu",
    ]
    res_py = subprocess.run(
        [
            *uv_cmd,
            "pip",
            "install",
            "--python",
            target_python,
            "--extra-index-url",
            PIN_TORCH_INDEX,
            "--index-strategy",
            "unsafe-best-match",
            *py_deps,
        ],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )
    if res_py.returncode != 0:
        print((res_py.stdout + "\n" + res_py.stderr)[-2000:])
        failed_steps.append(f"python_deps (rc={res_py.returncode})")

    if not _verify_import("import utils3d", target_python)[0]:
        res_u3d = subprocess.run(
            [
                *uv_cmd,
                "pip",
                "install",
                "--python",
                target_python,
                "--no-deps",
                "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
            ],
            capture_output=True,
            text=True,
            env=_clean_env(),
            check=False,
        )
        if res_u3d.returncode != 0:
            print((res_u3d.stdout + "\n" + res_u3d.stderr)[-1500:])
            failed_steps.append(f"utils3d (rc={res_u3d.returncode})")

    # Probe exact runtime matrix inside the isolated venv
    probe_code = (
        "import json, sys, torch; "
        "v=torch.__version__.split('+',1)[0]; "
        "p=v.split('.'); "
        "cu=(getattr(torch.version,'cuda',None) or '').replace('.',''); "
        "print(json.dumps({'py':f'cp{sys.version_info.major}{sys.version_info.minor}',"
        "'torch':v,'torch_mm':'.'.join(p[:2]),'cu':f'cu{cu}' if cu else ''}))"
    )
    probe = subprocess.run(
        [target_python, "-c", probe_code],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )
    if probe.returncode == 0:
        pinfo = json.loads(probe.stdout.strip().splitlines()[-1])
        py_tag = pinfo["py"]
        torch_ver = pinfo["torch"]
        torch_mm = pinfo["torch_mm"]
        cu_tag = pinfo["cu"]
    else:
        py_tag = "cp312"
        torch_mm = PIN_TORCH_MM
        cu_tag = PIN_CU_TAG
        print(f"[WARN] Could not probe venv torch matrix: {probe.stderr[-500:]}")
    print(f"Venv runtime matrix: python={py_tag} | torch={torch_ver or torch_mm} (mm={torch_mm}) | cuda={cu_tag}")

    print("\n=== [4/6] Selecting fast attention backend (SM-aware flash_attn wheel or xformers) ===")
    if gpu_cc_major >= 8:
        if _verify_import("import flash_attn", target_python)[0]:
            attn_backend = "flash_attn"
            print("Using existing flash_attn installation in venv.")
        elif _try_install_prebuilt_wheel(
            "flash_attn",
            "flash-attn",
            "flash-attn",
            "flash_attn-latest",
            "import flash_attn",
            uv_cmd=uv_cmd,
            target_python=target_python,
            py_tag=py_tag,
            cu_tag=cu_tag,
            torch_mm=torch_mm,
        ):
            attn_backend = "flash_attn"
        else:
            attn_backend = "xformers"
            print("No compatible prebuilt flash_attn wheel; falling back to xformers...")
    else:
        attn_backend = "xformers"
        print(
            f"GPU compute capability {gpu_cc_major}.{gpu_cc_minor} < 8.0 (FlashAttention-2 requires SM >= 8.0); "
            "using xformers attention backend."
        )

    if attn_backend == "xformers":
        if not _verify_import("import xformers", target_python)[0]:
            res_xf = subprocess.run(
                [
                    *uv_cmd,
                    "pip",
                    "install",
                    "--python",
                    target_python,
                    "--no-deps",
                    "--extra-index-url",
                    PIN_TORCH_INDEX,
                    "--index-strategy",
                    "unsafe-best-match",
                    PIN_XFORMERS_SPEC,
                ],
                capture_output=True,
                text=True,
                env=_clean_env(),
                check=False,
            )
            if res_xf.returncode != 0:
                print((res_xf.stdout + "\n" + res_xf.stderr)[-1500:])
                failed_steps.append(f"xformers (rc={res_xf.returncode})")
        if _verify_import("import xformers", target_python)[0]:
            print("Using xformers attention backend (ATTN_BACKEND=xformers).")
        else:
            failed_steps.append("attention_backend (neither flash_attn nor xformers importable)")

    print("\n=== [5/6] Installing TRELLIS.2 CUDA extensions (prebuilt cp312 wheels first) ===")
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    ovoxel_src = TRELLIS_REPO_DIR / "o-voxel"
    ovoxel_dst = EXT_DIR / "o-voxel"

    def _install_ext(
        name: str,
        pkg_name: str,
        index_slug: str,
        release_tag: str,
        import_check: str,
        clone_cmd: list[str] | None,
        target_dir: Path,
        *,
        required: bool = True,
        eigen_subpath: Path | None = None,
        prepare_fn=None,
    ) -> bool:
        ok, _ = _verify_import(import_check, target_python)
        if ok:
            print(f"[OK] {name} already importable in venv.")
            return True

        if _try_install_prebuilt_wheel(
            name,
            pkg_name,
            index_slug,
            release_tag,
            import_check,
            uv_cmd=uv_cmd,
            target_python=target_python,
            py_tag=py_tag,
            cu_tag=cu_tag,
            torch_mm=torch_mm,
        ):
            return True

        print(
            f"[INFO] No working prebuilt wheel for {name} ({py_tag}/{cu_tag}/torch{torch_mm}); "
            f"falling back to low-RAM source build (MAX_JOBS={safe_max_jobs})..."
        )
        if prepare_fn is not None:
            prepare_fn()
        if clone_cmd is not None:
            if target_dir.exists():
                shutil.rmtree(target_dir, ignore_errors=True)
            rc = subprocess.run(clone_cmd, check=False).returncode
            if rc != 0:
                msg = f"{name} clone failed (rc={rc})"
                print(f"[{'FAIL' if required else 'WARN'}] {msg}")
                if required:
                    failed_steps.append(msg)
                return False
        if eigen_subpath is not None:
            _ensure_eigen_headers(eigen_subpath)

        build_env = _clean_env({"MAX_JOBS": safe_max_jobs})
        res = subprocess.run(
            [target_python, "-m", "pip", "install", "-v", "--no-build-isolation", "--no-deps", str(target_dir)],
            capture_output=True,
            text=True,
            env=build_env,
            check=False,
        )
        if res.returncode != 0:
            tail = (res.stdout + "\n" + res.stderr).strip()[-3500:]
            print(f"[{'FAIL' if required else 'WARN'}] {name} source build failed (rc={res.returncode}):\n{tail}")
            if required:
                failed_steps.append(f"{name} build failed (rc={res.returncode})")
            return False

        ok_after, err_after = _verify_import(import_check, target_python)
        if not ok_after:
            print(f"[{'FAIL' if required else 'WARN'}] {name} built but failed import check:\n{err_after[-1500:]}")
            if required:
                failed_steps.append(f"{name} import failed after build")
            return False
        print(f"[OK] Built & verified {name} from source.")
        return True

    _install_ext(
        "nvdiffrast",
        "nvdiffrast",
        "nvdiffrast",
        "nvdiffrast-latest",
        "import nvdiffrast.torch",
        ["git", "clone", "-b", "v0.4.0", "--depth", "1", "https://github.com/NVlabs/nvdiffrast.git", str(EXT_DIR / "nvdiffrast")],
        EXT_DIR / "nvdiffrast",
        required=True,
    )
    _install_ext(
        "CuMesh",
        "cumesh",
        "cumesh",
        "cumesh-latest",
        "import cumesh",
        ["git", "clone", "--recursive", "https://github.com/JeffreyXiang/CuMesh.git", str(EXT_DIR / "CuMesh")],
        EXT_DIR / "CuMesh",
        required=True,
        eigen_subpath=EXT_DIR / "CuMesh" / "third_party" / "cubvh" / "third_party" / "eigen",
    )
    flex_ok = _install_ext(
        "FlexGEMM",
        "flex_gemm",
        "flex-gemm",
        "flex_gemm-latest",
        "import flex_gemm",
        ["git", "clone", "--recursive", "https://github.com/JeffreyXiang/FlexGEMM.git", str(EXT_DIR / "FlexGEMM")],
        EXT_DIR / "FlexGEMM",
        required=True,
    )
    if flex_ok:
        _ensure_flex_gemm_autotune_cache()

    def _prepare_ovoxel_src() -> None:
        if ovoxel_dst.exists():
            shutil.rmtree(ovoxel_dst, ignore_errors=True)
        shutil.copytree(ovoxel_src, ovoxel_dst)
        _ensure_eigen_headers(ovoxel_dst / "third_party" / "eigen")

    _install_ext(
        "o_voxel",
        "o_voxel",
        "o-voxel",
        "o_voxel-latest",
        "import o_voxel, o_voxel.postprocess",
        None,
        ovoxel_dst,
        required=True,
        eigen_subpath=ovoxel_dst / "third_party" / "eigen",
        prepare_fn=_prepare_ovoxel_src,
    )

    # Best-effort optional renderer (not required by o_voxel.postprocess.to_glb)
    _install_ext(
        "nvdiffrec",
        "nvdiffrec_render",
        "nvdiffrec-render",
        "nvdiffrec_render-latest",
        "import nvdiffrec_render",
        ["git", "clone", "-b", "renderutils", "--depth", "1", "https://github.com/JeffreyXiang/nvdiffrec.git", str(EXT_DIR / "nvdiffrec")],
        EXT_DIR / "nvdiffrec",
        required=False,
    )

    print("\n=== [6/6] Verifying full TRELLIS.2 worker imports inside venv ===")
    verify_code = (
        "import os, sys; "
        f"sys.path.insert(0, {str(TRELLIS_REPO_DIR)!r}); "
        f"os.environ['ATTN_BACKEND'] = {attn_backend!r}; "
        f"os.environ['SPARSE_ATTN_BACKEND'] = {attn_backend!r}; "
        "import fastapi, httpx, pydantic, PIL, transformers; "
        "import utils3d, nvdiffrast.torch, cumesh, flex_gemm, o_voxel, o_voxel.postprocess; "
        "from trellis2.pipelines import Trellis2ImageTo3DPipeline; "
        "print('ALL_TRELLIS2_IMPORTS_OK')"
    )
    ver = subprocess.run(
        [target_python, "-c", verify_code],
        capture_output=True,
        text=True,
        env=_clean_env(),
        check=False,
    )
    installed_ok = ver.returncode == 0 and "ALL_TRELLIS2_IMPORTS_OK" in ver.stdout
    if installed_ok:
        print(f"\nALL_TRELLIS2_IMPORTS_OK (venv={TRELLIS_VENV_DIR}, attn_backend={attn_backend}, elapsed {time.time() - t0:.1f}s)")
    else:
        verify_error = (ver.stdout + "\n" + ver.stderr).strip()[-2000:]
        print(f"\n[ERROR] TRELLIS.2 verification failed:\n{verify_error}")

if PRECACHE_TRELLIS2_WEIGHTS and installed_ok:
    print(f"\n=== Pre-caching {TRELLIS_MODEL_ID} & helper weights ===")
    subprocess.run(
        [
            str(TRELLIS_PYTHON),
            "-c",
            (
                "from huggingface_hub import snapshot_download; "
                f"snapshot_download(repo_id={TRELLIS_MODEL_ID!r}, token={token or None!r}); "
                "snapshot_download(repo_id='microsoft/TRELLIS-image-large', "
                "allow_patterns=['ckpts/ss_dec_conv3d_16l8_fp16*'], "
                f"token={token or None!r}); "
                f"snapshot_download(repo_id='ZhengPeng7/BiRefNet', token={token or None!r})"
            ),
        ],
        env=_clean_env(),
        check=True,
    )
    print(f"Pre-cached {TRELLIS_MODEL_ID}, TRELLIS-image-large decoder, and ZhengPeng7/BiRefNet.")

    # Check gated facebook/dinov3-vitl16-pretrain-lvd1689m non-fatally so Run All continues to Cells 5 & 6.
    dinov3_repo = "facebook/dinov3-vitl16-pretrain-lvd1689m"
    dinov3_ok = False
    try:
        headers = {"User-Agent": "qwen-harness-colab"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"https://huggingface.co/{dinov3_repo}/resolve/main/config.json",
            headers=headers,
            method="HEAD",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            dinov3_ok = r.status == 200
    except urllib.error.HTTPError as exc:
        print(
            f"\n[WARN] Hugging Face returned HTTP {exc.code} for gated {dinov3_repo}.\n"
            f"       1) Visit https://huggingface.co/{dinov3_repo} and click 'Agree and access repository'.\n"
            "       2) Store your HF token in Colab Secrets (key icon -> Name: HF_TOKEN -> Notebook access ON).\n"
            "       Run All will continue to Cells 5 & 6 so Chat & Image Studio stay online."
        )
    except Exception as exc:
        print(f"\n[WARN] Could not check {dinov3_repo} access ({exc}).")

    if dinov3_ok:
        subprocess.run(
            [
                str(TRELLIS_PYTHON),
                "-c",
                (
                    "from huggingface_hub import snapshot_download; "
                    f"snapshot_download(repo_id={dinov3_repo!r}, token={token or None!r})"
                ),
            ],
            env=_clean_env(),
            check=True,
        )
        print(f"Pre-cached {dinov3_repo}.")

trellis_info = {
    "installed": bool(installed_ok),
    "repo_dir": str(TRELLIS_REPO_DIR),
    "venv_dir": str(TRELLIS_VENV_DIR),
    "python_bin": str(TRELLIS_PYTHON),
    "model_id": TRELLIS_MODEL_ID,
    "hf_token": token,
    "attn_backend": attn_backend,
    "runtime_matrix": {
        "python": py_tag,
        "torch": torch_mm,
        "cuda": cu_tag,
        "arch": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
    },
    "failed_steps": failed_steps,
    "verify_error": verify_error,
}
Path("/content/trellis_info.json").write_text(json.dumps(trellis_info, indent=2), encoding="utf-8")
print("Wrote /content/trellis_info.json")

if INSTALL_TRELLIS2 and not installed_ok:
    raise RuntimeError(
        f"TRELLIS.2-4B installation incomplete (failed_steps={failed_steps}). "
        f"Verification output:\n{verify_error}"
    )
'''

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(cell0_md),
            _code_cell(cell1_setup),
            _code_cell(cell2_download),
            _code_cell(cell3_llama),
            _code_cell(cell6_trellis),
            _code_cell(cell4_bridge),
            _code_cell(cell5_harness),
        ],
    }
    return notebook


def validate_notebook(nb: dict) -> None:
    assert nb.get("nbformat") == 4, "Notebook must be nbformat 4"
    assert nb.get("metadata", {}).get("colab", {}).get("gpuType") == "L4"
    assert nb.get("metadata", {}).get("accelerator") == "GPU"

    all_code_parts: list[str] = []
    code_cells = 0
    for idx, cell in enumerate(nb.get("cells", [])):
        src = "".join(cell.get("source", []))
        if cell.get("cell_type") == "code":
            code_cells += 1
            tree = ast.parse(src, filename=f"cell_{idx}")
            all_code_parts.append(src)
            # Ensure no cell binds Colab's reserved default port (bare 8080).
            if re.search(r"(?<!\d)8080(?!\d)", src):
                raise AssertionError(f"Cell {idx} references forbidden port 8080!")
            # Verify embedded GPU_BRIDGE_SRC and SUPERVISOR_SRC parse cleanly as valid Python.
            for node in tree.body:
                if (
                    isinstance(node, ast.Assign)
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    target_name = node.targets[0].id
                    if target_name == "GPU_BRIDGE_SRC":
                        embedded_src = node.value.value
                        ast.parse(embedded_src, filename="embedded_gpu_bridge.py")
                        disk_src = BRIDGE_PATH.read_text(encoding="utf-8")
                        if embedded_src != disk_src:
                            raise AssertionError("Embedded GPU_BRIDGE_SRC differs from colab/gpu_bridge.py!")
                    elif target_name == "SUPERVISOR_SRC":
                        ast.parse(node.value.value, filename="embedded_bridge_supervisor.py")

    if code_cells != 6:
        raise AssertionError(f"Expected exactly 6 code cells, got {code_cells}")
    combined = "\n".join(all_code_parts)
    required_markers = [
        "b13005",
        "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf",
        "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf",
        "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf",
        "per_layer_token_embd",
        "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
        "Qwen/Qwen-Image-2.1",
        "qwen-image-2.1-step90000-NF4-bnb",
        "qwen-image-2.1-step90000-FP8-torchao",
        "chatrlabs-omni-turbo-4step-fp32.safetensors",
        "QwenImage21Pipeline",
        "QwenImage21Transformer2DModel",
        "hmac.compare_digest",
        "/api/gpu/status",
        "/api/gpu/mode",
        "/v1/models",
        "/v1/chat/completions",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/images/jobs",
        "should_quantize_text_encoder",
        "IsolatedImageWorker",
        "bridge_supervisor.py",
        "_check_local_bridge",
        "select_llm_ctx_ladder",
        "llm_ctx_size",
        "q4_0",
        "131072",
        "65536",
        "32768",
        "enable_slicing",
        "T4_OOM_CLEAN_MESSAGE",
        "cloudflared",
        "18080",
        "18000",
        "18100",
        "QWEN_HARNESS_ACCESS_TOKEN",
        "microsoft/TRELLIS.2-4B",
        "o_voxel",
        "/v1/3d/jobs",
        "IsolatedTrellisWorker",
        "trellis_info.json",
        "pozzettiandrea.github.io/cuda-wheels",
        "trellis2_venv",
        "_resolve_worker_python",
        "frpc_linux_amd64",
        "nokey@localhost.run",
        "allowpreflight=True",
        "harness_tunnel_runner.py",
    ]
    missing = [m for m in required_markers if m not in combined]
    if missing:
        raise AssertionError(f"Notebook missing required markers: {missing}")

    print(
        f"Validated {code_cells} code cells (nbformat 4, L4 GPU, AST OK, zero port-8080 bindings, all {len(required_markers)} markers present)."
    )


def main() -> int:
    nb = build_notebook()
    validate_notebook(nb)
    OUTPUT_IPYNB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_IPYNB} ({OUTPUT_IPYNB.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
