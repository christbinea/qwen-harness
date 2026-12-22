"""Image generation and image editing tools backed by Colab Qwen-Image-2.1."""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .filesystem import resolve_workspace_path, to_rel_posix
from .registry import ToolContext, ToolRegistry, ToolSpec


def _extract_image_item(resp: dict[str, Any]) -> dict[str, Any]:
    """Normalize Colab / colab_client image response regardless of top-level vs data[] shape."""
    if not isinstance(resp, dict):
        raise ValueError("Invalid response from Colab image service.")
    if resp.get("b64_json"):
        return resp
    data = resp.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        merged = dict(resp)
        merged.update(data[0])
        return merged
    raise ValueError(resp.get("error") or "Colab image response did not contain image data.")


def _decode_base64_image(b64_str: str) -> bytes:
    cleaned = str(b64_str or "").strip()
    if cleaned.startswith("data:") and "," in cleaned:
        cleaned = cleaned.split(",", 1)[1]
    raw = base64.b64decode(cleaned)
    if not raw:
        raise ValueError("Decoded image payload is empty.")
    return raw


def _probe_dimensions(raw_bytes: bytes) -> tuple[Optional[int], Optional[int]]:
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw_bytes)) as img:
            return int(img.width), int(img.height)
    except Exception:
        return None, None


def _normalize_workspace_image_arg(image_path: str) -> str:
    """Accept workspace-relative path OR /preview/... OR /api/files/raw?path=... URL."""
    raw = str(image_path or "").strip()
    if raw.startswith("/api/files/raw"):
        qs = parse_qs(urlparse(raw).query)
        if "path" in qs and qs["path"]:
            return unquote(qs["path"][0])
    if raw.startswith("/preview/"):
        return unquote(raw[len("/preview/") :].split("?", 1)[0])
    return raw


def _save_png(workspace_root: Path, prefix: str, image_bytes: bytes) -> tuple[str, str]:
    out_dir = Path(workspace_root).resolve() / ".harness" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}.png"
    target = out_dir / filename
    target.write_bytes(image_bytes)
    rel_path = f".harness/images/{filename}"
    url = f"/api/files/raw?path={rel_path}"
    return rel_path, url


def _filter_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


async def _handle_generate_image(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.colab_client is None:
        return {
            "ok": False,
            "error": "Colab GPU Bridge client is not configured. Connect your Colab URL in Compute settings.",
        }

    prompt = str(args.get("prompt", "") or "").strip()
    if not prompt:
        return {"ok": False, "error": "Missing required argument: prompt"}

    negative_prompt = str(args.get("negative_prompt", "") or "")
    width = max(256, min(int(args.get("width", 1024) or 1024), 2048))
    height = max(256, min(int(args.get("height", 1024) or 1024), 2048))
    turbo = bool(args.get("turbo", True))
    default_steps = 4 if turbo else 35
    steps = max(1, min(int(args.get("steps", default_steps) or default_steps), 80))
    seed = int(args["seed"]) if args.get("seed") is not None else None
    guidance_scale = (
        float(args["guidance_scale"]) if args.get("guidance_scale") is not None else None
    )

    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "turbo": turbo,
        "seed": seed,
    }
    if guidance_scale is not None:
        call_kwargs["guidance_scale"] = guidance_scale

    fn = ctx.colab_client.generate_image
    raw_resp = fn(**_filter_kwargs(fn, call_kwargs))
    if inspect.isawaitable(raw_resp):
        raw_resp = await raw_resp

    item = _extract_image_item(raw_resp)
    img_bytes = _decode_base64_image(item["b64_json"])
    rel_path, url = await asyncio.to_thread(_save_png, ctx.workspace_root, "gen", img_bytes)

    probed_w, probed_h = _probe_dimensions(img_bytes)
    out_width = int(item.get("width") or probed_w or width)
    out_height = int(item.get("height") or probed_h or height)
    out_seed = item.get("seed", seed)
    elapsed_s = float(item.get("elapsed_s") or 0.0)

    payload = {
        "id": uuid.uuid4().hex[:10],
        "ok": True,
        "action": "generate",
        "mode": "generate",
        "path": rel_path,
        "url": url,
        "prompt": prompt,
        "seed": out_seed,
        "width": out_width,
        "height": out_height,
        "elapsed_s": round(elapsed_s, 3),
    }
    await ctx.emit_event("image", payload)
    return {
        "ok": True,
        "path": rel_path,
        "url": url,
        "seed": out_seed,
        "width": out_width,
        "height": out_height,
        "elapsed_s": round(elapsed_s, 3),
    }


async def _handle_edit_image(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.colab_client is None:
        return {
            "ok": False,
            "error": "Colab GPU Bridge client is not configured. Connect your Colab URL in Compute settings.",
        }

    image_path_raw = str(args.get("image_path", "") or "").strip()
    if not image_path_raw:
        return {"ok": False, "error": "Missing required argument: image_path"}

    prompt = str(args.get("prompt", "") or "").strip()
    if not prompt:
        return {"ok": False, "error": "Missing required argument: prompt"}

    normalized_path = _normalize_workspace_image_arg(image_path_raw)
    src_file = resolve_workspace_path(ctx.workspace_root, normalized_path, allow_root=False)
    if not src_file.exists() or not src_file.is_file():
        return {"ok": False, "error": f"Source image file not found: {image_path_raw}"}

    src_bytes = await asyncio.to_thread(src_file.read_bytes)
    image_b64 = base64.b64encode(src_bytes).decode("ascii")
    src_rel = to_rel_posix(ctx.workspace_root, src_file)

    negative_prompt = str(args.get("negative_prompt", "") or "")
    turbo = bool(args.get("turbo", True))
    default_steps = 4 if turbo else 35
    steps = max(1, min(int(args.get("steps", default_steps) or default_steps), 80))
    seed = int(args["seed"]) if args.get("seed") is not None else None
    width = int(args["width"]) if args.get("width") is not None else None
    height = int(args["height"]) if args.get("height") is not None else None
    guidance_scale = (
        float(args["guidance_scale"]) if args.get("guidance_scale") is not None else None
    )

    call_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "image_b64": image_b64,
        "negative_prompt": negative_prompt,
        "steps": steps,
        "turbo": turbo,
        "seed": seed,
    }
    if width is not None:
        call_kwargs["width"] = max(256, min(width, 2048))
    if height is not None:
        call_kwargs["height"] = max(256, min(height, 2048))
    if guidance_scale is not None:
        call_kwargs["guidance_scale"] = guidance_scale

    fn = ctx.colab_client.edit_image
    raw_resp = fn(**_filter_kwargs(fn, call_kwargs))
    if inspect.isawaitable(raw_resp):
        raw_resp = await raw_resp

    item = _extract_image_item(raw_resp)
    img_bytes = _decode_base64_image(item["b64_json"])
    rel_path, url = await asyncio.to_thread(_save_png, ctx.workspace_root, "edit", img_bytes)

    probed_w, probed_h = _probe_dimensions(img_bytes)
    out_width = int(item.get("width") or probed_w or width or 1024)
    out_height = int(item.get("height") or probed_h or height or 1024)
    out_seed = item.get("seed", seed)
    elapsed_s = float(item.get("elapsed_s") or 0.0)

    payload = {
        "id": uuid.uuid4().hex[:10],
        "ok": True,
        "action": "edit",
        "mode": "edit",
        "source_path": src_rel,
        "path": rel_path,
        "url": url,
        "prompt": prompt,
        "seed": out_seed,
        "width": out_width,
        "height": out_height,
        "elapsed_s": round(elapsed_s, 3),
    }
    await ctx.emit_event("image", payload)
    return {
        "ok": True,
        "path": rel_path,
        "url": url,
        "source_path": src_rel,
        "seed": out_seed,
        "width": out_width,
        "height": out_height,
        "elapsed_s": round(elapsed_s, 3),
    }


def _save_glb(workspace_root: Path, glb_bytes: bytes) -> tuple[str, str]:
    out_dir = Path(workspace_root).resolve() / ".harness" / "models3d"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"mesh_{stamp}_{uuid.uuid4().hex[:8]}.glb"
    target = out_dir / filename
    target.write_bytes(glb_bytes)
    rel_path = f".harness/models3d/{filename}"
    return rel_path, f"/api/files/raw?path={rel_path}"


async def _handle_image_to_3d(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if ctx.colab_client is None:
        return {
            "ok": False,
            "error": "Colab GPU Bridge client is not configured. Connect your Colab URL in Compute settings.",
        }
    raw_path = _normalize_workspace_image_arg(str(args.get("image_path", "") or ""))
    if not raw_path:
        return {"ok": False, "error": "Missing required argument: image_path"}
    try:
        src_path = resolve_workspace_path(ctx.workspace_root, raw_path)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if not src_path.exists() or not src_path.is_file():
        return {"ok": False, "error": f"Source image not found: {raw_path}"}

    img_bytes = await asyncio.to_thread(src_path.read_bytes)
    image_b64 = base64.b64encode(img_bytes).decode("ascii")
    pipeline_type = str(args.get("pipeline_type") or "auto")
    texture_size = int(args.get("texture_size", 2048) or 2048)
    decimation_target = int(args.get("decimation_target", 300000) or 300000)
    remesh = bool(args.get("remesh", True))
    preprocess_image = bool(args.get("preprocess_image", True))
    seed = int(args["seed"]) if args.get("seed") is not None else None

    fn = ctx.colab_client.generate_3d_from_image
    raw_resp = fn(
        image_b64,
        **_filter_kwargs(
            fn,
            {
                "pipeline_type": pipeline_type,
                "texture_size": texture_size,
                "decimation_target": decimation_target,
                "remesh": remesh,
                "preprocess_image": preprocess_image,
                "seed": seed,
            },
        ),
    )
    if inspect.isawaitable(raw_resp):
        raw_resp = await raw_resp

    glb_b64 = str(raw_resp.get("glb_b64") or "")
    if not glb_b64:
        return {"ok": False, "error": "TRELLIS.2 response did not contain glb_b64."}
    glb_bytes = base64.b64decode(glb_b64)
    rel_path, url = await asyncio.to_thread(_save_glb, ctx.workspace_root, glb_bytes)
    return {
        "ok": True,
        "path": rel_path,
        "url": url,
        "source_path": to_rel_posix(ctx.workspace_root, src_path),
        "vertices": int(raw_resp.get("vertices") or 0),
        "faces": int(raw_resp.get("faces") or 0),
        "size_bytes": len(glb_bytes),
        "pipeline_type": raw_resp.get("pipeline_type", pipeline_type),
        "seed": raw_resp.get("seed", seed),
        "elapsed_s": round(float(raw_resp.get("elapsed_s") or 0.0), 3),
    }


def register_image_tools(registry: ToolRegistry) -> None:
    """Register Qwen-Image-2.1 text-to-image and image-editing tools."""
    specs = [
        ToolSpec(
            name="generate_image",
            description=(
                "Generate an image from a text prompt using Qwen-Image-2.1 on the Colab GPU Bridge "
                "and save it into the workspace gallery."
            ),
            category="image",
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed visual description of the image to generate.",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Elements to avoid in the generated image.",
                        "default": "",
                    },
                    "width": {
                        "type": "integer",
                        "description": "Image width in pixels (default 1024).",
                        "default": 1024,
                    },
                    "height": {
                        "type": "integer",
                        "description": "Image height in pixels (default 1024).",
                        "default": 1024,
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Inference steps (default 4 for Turbo, or 35 for full quality).",
                        "default": 4,
                    },
                    "turbo": {
                        "type": "boolean",
                        "description": "Enable 4-step Turbo LoRA mode for fast generation (default true).",
                        "default": True,
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Optional integer random seed for reproducibility.",
                    },
                },
                "required": ["prompt"],
            },
            handler=_handle_generate_image,
        ),
        ToolSpec(
            name="edit_image",
            description=(
                "Edit an existing workspace image using Qwen-Image-2.1 Omni image-to-image editing "
                "and save the resulting PNG into the workspace gallery."
            ),
            category="image",
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Relative path within the workspace to the source image.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Editing instruction describing how to transform the image.",
                    },
                    "negative_prompt": {
                        "type": "string",
                        "description": "Elements to avoid in the edited image.",
                        "default": "",
                    },
                    "steps": {
                        "type": "integer",
                        "description": "Inference steps (default 4 for Turbo).",
                        "default": 4,
                    },
                    "turbo": {
                        "type": "boolean",
                        "description": "Enable 4-step Turbo LoRA mode (default true).",
                        "default": True,
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Optional integer random seed.",
                    },
                },
                "required": ["image_path", "prompt"],
            },
            handler=_handle_edit_image,
        ),
        ToolSpec(
            name="image_to_3d",
            description=(
                "Convert a workspace image into a textured PBR 3D mesh (.glb) using "
                "microsoft/TRELLIS.2-4B on Colab and save it inside .harness/models3d/."
            ),
            category="image",
            parameters={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Relative path within the workspace to the source image.",
                    },
                    "pipeline_type": {
                        "type": "string",
                        "enum": ["auto", "512", "1024_cascade", "1536_cascade"],
                        "default": "auto",
                    },
                    "texture_size": {
                        "type": "integer",
                        "default": 2048,
                    },
                    "decimation_target": {
                        "type": "integer",
                        "default": 300000,
                    },
                    "remesh": {
                        "type": "boolean",
                        "default": True,
                    },
                    "preprocess_image": {
                        "type": "boolean",
                        "default": True,
                    },
                    "seed": {
                        "type": "integer",
                    },
                },
                "required": ["image_path"],
            },
            handler=_handle_image_to_3d,
        ),
    ]
    for spec in specs:
        registry.register(spec)
