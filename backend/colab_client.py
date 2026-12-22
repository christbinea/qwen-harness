"""Async HTTP client for the remote Colab GPU Bridge (Qwen4-35B + Qwen-Image-2.1)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from backend.config import ConfigManager


class ColabBridgeError(RuntimeError):
    """Raised when the remote Colab GPU Bridge is unreachable or returns an error."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ColabClient:
    """Async httpx client talking to the Colab GPU Bridge with Bearer authentication."""

    DEFAULT_JOB_POLL_INTERVAL = 2.0
    DEFAULT_JOB_TIMEOUT_S = 600.0
    MAX_POLL_TRANSIENT_ERRORS = 5

    def __init__(
        self,
        config_manager: ConfigManager | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        job_poll_interval: float = DEFAULT_JOB_POLL_INTERVAL,
        job_timeout_s: float = DEFAULT_JOB_TIMEOUT_S,
    ) -> None:
        self._config_manager = config_manager
        self._override_base_url = base_url.rstrip("/") if base_url else None
        self._override_api_key = api_key
        self.job_poll_interval = float(job_poll_interval)
        self.job_timeout_s = float(job_timeout_s)

    @property
    def base_url(self) -> str:
        if self._override_base_url is not None:
            return self._override_base_url
        if self._config_manager is not None:
            return self._config_manager.get().colab_base_url.rstrip("/")
        return ""

    @property
    def api_key(self) -> str:
        if self._override_api_key is not None:
            return self._override_api_key
        if self._config_manager is not None:
            return self._config_manager.get().colab_api_key
        return ""

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        key = self.api_key
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _require_base_url(self) -> str:
        url = self.base_url
        if not url:
            raise ColabBridgeError(
                "Colab GPU Bridge URL is not configured. Open the Compute panel to enter your tunnel URL and Bearer token.",
                status_code=503,
            )
        return url

    @staticmethod
    def _offline_status(error: str) -> dict[str, Any]:
        return {
            "connected": False,
            "ok": False,
            "gpu_name": "",
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "gpu_util": 0,
            "active_mode": "offline",
            "llm_model": "Qwen4-35B-A3B-Uncensored",
            "image_model": "Qwen-Image-2.1-Uncensored-Omni",
            "model_3d": "microsoft/TRELLIS.2-4B",
            "llm_ctx_size": None,
            "llm_ready": False,
            "image_ready": False,
            "trellis_ready": False,
            "trellis_installed": False,
            "error": error,
        }

    @staticmethod
    def _extract_error(resp: httpx.Response) -> str:
        try:
            data = resp.json()
            if isinstance(data, dict):
                if isinstance(data.get("detail"), str):
                    return data["detail"]
                if isinstance(data.get("error"), dict) and data["error"].get("message"):
                    return str(data["error"]["message"])
                if isinstance(data.get("error"), str):
                    return data["error"]
                if isinstance(data.get("message"), str):
                    return data["message"]
        except Exception:
            pass
        text = resp.text.strip()
        if resp.status_code in (401, 403):
            return f"Authentication failed ({resp.status_code}): check your Colab Bearer token."
        return f"Colab GPU Bridge HTTP {resp.status_code}: {text[:300]}" if text else f"Colab GPU Bridge HTTP {resp.status_code}"

    # ------------------------------------------------------------------
    # GPU Telemetry & Mode Control
    # ------------------------------------------------------------------

    async def get_gpu_status(self) -> dict[str, Any]:
        url = self.base_url
        if not url:
            return self._offline_status("Colab GPU Bridge URL not configured")

        timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(f"{url}/api/gpu/status", headers=self._headers())
            if resp.status_code >= 400:
                return self._offline_status(self._extract_error(resp))
            data = resp.json()
            if not isinstance(data, dict):
                return self._offline_status("Invalid GPU status payload from Colab GPU Bridge")
            raw_ctx = data.get("llm_ctx_size")
            llm_ctx_size: int | None = None
            if raw_ctx is not None:
                try:
                    parsed_ctx = int(raw_ctx)
                    if parsed_ctx > 0:
                        llm_ctx_size = parsed_ctx
                except (TypeError, ValueError):
                    llm_ctx_size = None
            return {
                "connected": True,
                "ok": bool(data.get("ok", True)),
                "gpu_name": str(data.get("gpu_name", "Colab GPU")),
                "vram_used_mb": int(data.get("vram_used_mb", 0)),
                "vram_total_mb": int(data.get("vram_total_mb", 0)),
                "gpu_util": int(data.get("gpu_util", 0)),
                "active_mode": str(data.get("active_mode", "idle")),
                "llm_model": str(data.get("llm_model", "Qwen4-35B-A3B-Uncensored")),
                "image_model": str(data.get("image_model", "Qwen-Image-2.1-Uncensored-Omni")),
                "model_3d": str(data.get("model_3d", "microsoft/TRELLIS.2-4B")),
                "llm_ctx_size": llm_ctx_size,
                "llm_ready": bool(data.get("llm_ready", False)),
                "image_ready": bool(data.get("image_ready", False)),
                "trellis_ready": bool(data.get("trellis_ready", False)),
                "trellis_installed": bool(data.get("trellis_installed", False)),
                "error": data.get("error"),
            }
        except httpx.TimeoutException:
            return self._offline_status("Timed out connecting to Colab GPU Bridge")
        except httpx.HTTPError as exc:
            return self._offline_status(f"Cannot reach Colab GPU Bridge: {exc}")
        except Exception as exc:
            return self._offline_status(f"GPU status check failed: {exc}")

    async def set_gpu_mode(self, mode: str) -> dict[str, Any]:
        url = self._require_base_url()
        if mode not in ("llm", "image", "3d", "both", "idle"):
            raise ColabBridgeError(f"Unsupported GPU mode: {mode}", status_code=400)

        timeout = httpx.Timeout(connect=10.0, read=180.0, write=10.0, pool=10.0)
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.post(
                    f"{url}/api/gpu/mode",
                    headers=self._headers(),
                    json={"mode": mode},
                )
            if resp.status_code >= 400:
                raise ColabBridgeError(self._extract_error(resp), status_code=resp.status_code)
            data = resp.json()
            if isinstance(data, dict):
                data.setdefault("connected", True)
                data.setdefault("ok", True)
                return data
            return await self.get_gpu_status()
        except ColabBridgeError:
            raise
        except httpx.HTTPError as exc:
            raise ColabBridgeError(f"Failed to switch Colab GPU mode: {exc}", status_code=503) from exc

    async def list_models(self) -> dict[str, Any]:
        url = self.base_url
        if not url:
            return {"object": "list", "data": [], "connected": False, "error": "Colab GPU Bridge URL not configured"}

        timeout = httpx.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.get(f"{url}/v1/models", headers=self._headers())
            if resp.status_code >= 400:
                return {"object": "list", "data": [], "connected": False, "error": self._extract_error(resp)}
            data = resp.json()
            if isinstance(data, dict):
                data.setdefault("connected", True)
                return data
            return {"object": "list", "data": [], "connected": True}
        except Exception as exc:
            return {"object": "list", "data": [], "connected": False, "error": str(exc)}

    # ------------------------------------------------------------------
    # LLM Streaming Chat Completions
    # ------------------------------------------------------------------

    async def stream_chat_completions(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        model: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream OpenAI-compatible chat completion chunks from the Colab GPU Bridge."""
        url = self._require_base_url()

        payload: dict[str, Any] = {
            "model": model or "qwen4-35b-a3b-uncensored",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = self._headers()
        headers["Accept"] = "text/event-stream, application/json"
        timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0)

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                async with client.stream(
                    "POST",
                    f"{url}/v1/chat/completions",
                    headers=headers,
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        await resp.aread()
                        raise ColabBridgeError(self._extract_error(resp), status_code=resp.status_code)

                    content_type = resp.headers.get("content-type", "").lower()
                    if "text/event-stream" not in content_type and "application/json" in content_type:
                        raw = await resp.aread()
                        data = json.loads(raw.decode("utf-8"))
                        # Convert single non-streaming completion response into chunk shape.
                        choices = data.get("choices") or []
                        if choices:
                            msg = choices[0].get("message") or {}
                            delta: dict[str, Any] = {}
                            if msg.get("reasoning_content"):
                                delta["reasoning_content"] = msg["reasoning_content"]
                            if msg.get("content") is not None:
                                delta["content"] = msg["content"]
                            if msg.get("tool_calls"):
                                delta["tool_calls"] = [
                                    {"index": i, **tc} for i, tc in enumerate(msg["tool_calls"])
                                ]
                            yield {
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": delta,
                                        "finish_reason": choices[0].get("finish_reason", "stop"),
                                    }
                                ]
                            }
                        return

                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        stripped = line.strip()
                        if not stripped or stripped.startswith(":"):
                            continue
                        if stripped.startswith("data:"):
                            data_str = stripped[5:].strip()
                            if not data_str:
                                continue
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            if isinstance(chunk, dict):
                                if "error" in chunk and "choices" not in chunk:
                                    err = chunk["error"]
                                    msg_text = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                                    raise ColabBridgeError(msg_text, status_code=500)
                                yield chunk
        except ColabBridgeError:
            raise
        except httpx.TimeoutException as exc:
            raise ColabBridgeError(
                "Timed out waiting for Colab LLM response. Check that the Colab notebook is still running.",
                status_code=504,
            ) from exc
        except httpx.HTTPError as exc:
            raise ColabBridgeError(
                f"Lost connection to Colab GPU Bridge: {exc}",
                status_code=503,
            ) from exc

    # ------------------------------------------------------------------
    # Qwen-Image-2.1 Generation & Editing
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_image_response(data: dict[str, Any], default_w: int, default_h: int) -> dict[str, Any]:
        items = data.get("data")
        first: dict[str, Any] = {}
        if isinstance(items, list) and items and isinstance(items[0], dict):
            first = items[0]
        elif "b64_json" in data:
            first = data

        b64_json = first.get("b64_json")
        if not b64_json:
            raise ColabBridgeError("Colab GPU Bridge returned no image data (missing b64_json)", status_code=502)

        normalized = {
            "created": int(data.get("created", 0)),
            "b64_json": str(b64_json),
            "seed": first.get("seed"),
            "width": int(first.get("width") or default_w),
            "height": int(first.get("height") or default_h),
            "elapsed_s": first.get("elapsed_s"),
            "data": [
                {
                    "b64_json": str(b64_json),
                    "seed": first.get("seed"),
                    "width": int(first.get("width") or default_w),
                    "height": int(first.get("height") or default_h),
                    "elapsed_s": first.get("elapsed_s"),
                }
            ],
        }
        return normalized

    async def _run_image_job_or_sync(
        self,
        url: str,
        *,
        kind: str,
        payload: dict[str, Any],
        default_w: int,
        default_h: int,
        fallback_path: str,
        action_label: str,
        write_timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Submit image work to async /v1/images/jobs and poll; fall back to sync on 404/405."""
        submit_timeout = httpx.Timeout(connect=15.0, read=60.0, write=write_timeout, pool=15.0)
        poll_timeout = httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)
        sync_timeout = httpx.Timeout(connect=15.0, read=300.0, write=write_timeout, pool=15.0)
        headers = self._headers()

        try:
            async with httpx.AsyncClient(timeout=submit_timeout, follow_redirects=True) as client:
                submit_resp = await client.post(
                    f"{url}/v1/images/jobs",
                    headers=headers,
                    json={"kind": kind, **payload},
                )

                if submit_resp.status_code in (404, 405):
                    # Older bridge or mock server without async jobs: use legacy sync endpoint.
                    sync_resp = await client.post(
                        f"{url}{fallback_path}",
                        headers=headers,
                        json=payload,
                        timeout=sync_timeout,
                    )
                    if sync_resp.status_code >= 400:
                        raise ColabBridgeError(self._extract_error(sync_resp), status_code=sync_resp.status_code)
                    return self._normalize_image_response(sync_resp.json(), default_w, default_h)

                if submit_resp.status_code >= 400:
                    raise ColabBridgeError(self._extract_error(submit_resp), status_code=submit_resp.status_code)

                job_data = submit_resp.json()
                if not isinstance(job_data, dict):
                    raise ColabBridgeError("Invalid response from Colab /v1/images/jobs endpoint.", status_code=502)

                status = str(job_data.get("status") or "").lower()
                if status in ("done", "completed", "succeeded"):
                    result_payload = job_data.get("result") if isinstance(job_data.get("result"), dict) else job_data
                    return self._normalize_image_response(result_payload, default_w, default_h)
                if status in ("error", "failed"):
                    err_msg = job_data.get("error") or job_data.get("message") or f"Colab {action_label} job failed."
                    raise ColabBridgeError(str(err_msg), status_code=500)

                job_id = str(job_data.get("job_id") or "").strip()
                if not job_id:
                    if "data" in job_data or "b64_json" in job_data:
                        return self._normalize_image_response(job_data, default_w, default_h)
                    raise ColabBridgeError("Colab GPU Bridge returned no job_id for image job.", status_code=502)

                deadline = time.monotonic() + self.job_timeout_s
                consecutive_transient = 0
                first_poll = True

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ColabBridgeError(
                            f"Timed out waiting for Qwen-Image-2.1 {action_label} on Colab.",
                            status_code=504,
                        )
                    delay = min(0.2, self.job_poll_interval) if first_poll else self.job_poll_interval
                    first_poll = False
                    await asyncio.sleep(min(delay, remaining))

                    try:
                        poll_resp = await client.get(
                            f"{url}/v1/images/jobs/{job_id}",
                            headers=headers,
                            timeout=poll_timeout,
                        )
                    except (httpx.TimeoutException, httpx.HTTPError) as exc:
                        consecutive_transient += 1
                        if consecutive_transient >= self.MAX_POLL_TRANSIENT_ERRORS:
                            raise ColabBridgeError(
                                f"Lost connection to Colab while polling {action_label} job: {exc}",
                                status_code=503,
                            ) from exc
                        continue

                    if poll_resp.status_code in (401, 403):
                        raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)
                    if poll_resp.status_code == 404:
                        raise ColabBridgeError(
                            f"Colab {action_label} job '{job_id}' was not found (bridge may have restarted). Please retry.",
                            status_code=502,
                        )
                    if poll_resp.status_code in (502, 503, 504):
                        consecutive_transient += 1
                        if consecutive_transient >= self.MAX_POLL_TRANSIENT_ERRORS:
                            raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)
                        continue
                    if poll_resp.status_code >= 400:
                        raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)

                    consecutive_transient = 0
                    poll_data = poll_resp.json()
                    if not isinstance(poll_data, dict):
                        continue

                    poll_status = str(poll_data.get("status") or "").lower()
                    if poll_status in ("done", "completed", "succeeded"):
                        result_payload = (
                            poll_data.get("result")
                            if isinstance(poll_data.get("result"), dict)
                            else poll_data
                        )
                        return self._normalize_image_response(result_payload, default_w, default_h)
                    if poll_status in ("error", "failed"):
                        err_msg = (
                            poll_data.get("error")
                            or poll_data.get("message")
                            or f"Colab {action_label} job failed."
                        )
                        raise ColabBridgeError(str(err_msg), status_code=500)
        except ColabBridgeError:
            raise
        except httpx.TimeoutException as exc:
            raise ColabBridgeError(f"Timed out waiting for Qwen-Image-2.1 {action_label} on Colab.", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise ColabBridgeError(f"Failed to reach Colab image {action_label} endpoint: {exc}", status_code=503) from exc

    async def generate_image(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        steps: int = 4,
        guidance_scale: float | None = None,
        seed: int | None = None,
        turbo: bool = True,
    ) -> dict[str, Any]:
        url = self._require_base_url()
        eff_guidance = guidance_scale if guidance_scale is not None else (1.0 if turbo else 4.0)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt or "",
            "width": int(width),
            "height": int(height),
            "steps": int(steps),
            "guidance_scale": float(eff_guidance),
            "turbo": bool(turbo),
        }
        if seed is not None:
            payload["seed"] = int(seed)

        return await self._run_image_job_or_sync(
            url,
            kind="generate",
            payload=payload,
            default_w=int(width),
            default_h=int(height),
            fallback_path="/v1/images/generations",
            action_label="generation",
            write_timeout=30.0,
        )

    async def edit_image(
        self,
        prompt: str,
        image_b64: str,
        negative_prompt: str = "",
        width: int | None = None,
        height: int | None = None,
        steps: int = 4,
        guidance_scale: float | None = None,
        seed: int | None = None,
        turbo: bool = True,
    ) -> dict[str, Any]:
        url = self._require_base_url()
        eff_guidance = guidance_scale if guidance_scale is not None else (1.0 if turbo else 4.0)
        # Strip optional data URL prefix so bridge always receives raw base64.
        clean_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") and "," in image_b64 else image_b64
        payload: dict[str, Any] = {
            "prompt": prompt,
            "image_b64": clean_b64,
            "negative_prompt": negative_prompt or "",
            "steps": int(steps),
            "guidance_scale": float(eff_guidance),
            "turbo": bool(turbo),
        }
        if width is not None:
            payload["width"] = int(width)
        if height is not None:
            payload["height"] = int(height)
        if seed is not None:
            payload["seed"] = int(seed)

        return await self._run_image_job_or_sync(
            url,
            kind="edit",
            payload=payload,
            default_w=int(width or 1024),
            default_h=int(height or 1024),
            fallback_path="/v1/images/edits",
            action_label="editing",
            write_timeout=60.0,
        )

    # ------------------------------------------------------------------
    # TRELLIS.2-4B Image-to-3D (Async Jobs + Sync Fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_3d_response(data: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
        items = data.get("data")
        first = items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else data
        glb_b64 = first.get("glb_b64") or data.get("glb_b64") or ""
        if not glb_b64:
            raise ColabBridgeError("Colab 3D response did not include glb_b64 payload.", status_code=502)
        return {
            "glb_b64": str(glb_b64),
            "seed": first.get("seed", defaults.get("seed")),
            "pipeline_type": str(first.get("pipeline_type") or defaults.get("pipeline_type") or "1024_cascade"),
            "texture_size": int(first.get("texture_size") or defaults.get("texture_size") or 2048),
            "decimation_target": int(first.get("decimation_target") or defaults.get("decimation_target") or 300000),
            "remesh": bool(first.get("remesh", defaults.get("remesh", True))),
            "vertices": int(first.get("vertices") or 0),
            "faces": int(first.get("faces") or 0),
            "size_bytes": int(first.get("size_bytes") or 0),
            "elapsed_s": float(first.get("elapsed_s") or 0.0),
            "model": str(data.get("model") or "microsoft/TRELLIS.2-4B"),
            "note": data.get("note"),
        }

    async def generate_3d_from_image(
        self,
        image_b64: str,
        *,
        pipeline_type: str = "auto",
        seed: int | None = None,
        texture_size: int = 2048,
        decimation_target: int = 300000,
        remesh: bool = True,
        preprocess_image: bool = True,
        ss_guidance_strength: float = 7.5,
        ss_sampling_steps: int = 12,
        slat_guidance_strength: float = 7.5,
        slat_sampling_steps: int = 12,
        on_stage: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        url = self._require_base_url()
        clean_b64 = image_b64.split(",", 1)[1] if image_b64.startswith("data:") and "," in image_b64 else image_b64
        payload: dict[str, Any] = {
            "image_b64": clean_b64,
            "pipeline_type": pipeline_type or "auto",
            "texture_size": int(texture_size),
            "decimation_target": int(decimation_target),
            "remesh": bool(remesh),
            "preprocess_image": bool(preprocess_image),
            "ss_guidance_strength": float(ss_guidance_strength),
            "ss_sampling_steps": int(ss_sampling_steps),
            "slat_guidance_strength": float(slat_guidance_strength),
            "slat_sampling_steps": int(slat_sampling_steps),
        }
        if seed is not None:
            payload["seed"] = int(seed)

        submit_timeout = httpx.Timeout(connect=15.0, read=60.0, write=60.0, pool=15.0)
        poll_timeout = httpx.Timeout(connect=10.0, read=20.0, write=10.0, pool=10.0)
        sync_timeout = httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0)
        headers = self._headers()
        job_timeout_s = max(self.job_timeout_s, 900.0)

        try:
            async with httpx.AsyncClient(timeout=submit_timeout, follow_redirects=True) as client:
                submit_resp = await client.post(
                    f"{url}/v1/3d/jobs",
                    headers=headers,
                    json=payload,
                )
                if submit_resp.status_code in (404, 405):
                    if on_stage:
                        on_stage("generating_3d_geometry")
                    sync_resp = await client.post(
                        f"{url}/v1/3d/generations",
                        headers=headers,
                        json=payload,
                        timeout=sync_timeout,
                    )
                    if sync_resp.status_code >= 400:
                        raise ColabBridgeError(self._extract_error(sync_resp), status_code=sync_resp.status_code)
                    return self._normalize_3d_response(sync_resp.json(), payload)

                if submit_resp.status_code >= 400:
                    raise ColabBridgeError(self._extract_error(submit_resp), status_code=submit_resp.status_code)

                job_data = submit_resp.json()
                status = str(job_data.get("status") or "").lower()
                if status in ("done", "completed", "succeeded"):
                    result_payload = job_data.get("result") if isinstance(job_data.get("result"), dict) else job_data
                    return self._normalize_3d_response(result_payload, payload)
                if status in ("error", "failed"):
                    raise ColabBridgeError(str(job_data.get("error") or "Colab 3D job failed."), status_code=500)

                job_id = str(job_data.get("job_id") or "").strip()
                if not job_id:
                    raise ColabBridgeError("Colab GPU Bridge returned no job_id for 3D job.", status_code=502)

                deadline = time.monotonic() + job_timeout_s
                consecutive_transient = 0
                first_poll = True
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ColabBridgeError("Timed out waiting for TRELLIS.2 3D generation on Colab.", status_code=504)
                    delay = min(0.2, self.job_poll_interval) if first_poll else self.job_poll_interval
                    first_poll = False
                    await asyncio.sleep(min(delay, remaining))

                    try:
                        poll_resp = await client.get(
                            f"{url}/v1/3d/jobs/{job_id}",
                            headers=headers,
                            timeout=poll_timeout,
                        )
                    except (httpx.TimeoutException, httpx.HTTPError) as exc:
                        consecutive_transient += 1
                        if consecutive_transient >= self.MAX_POLL_TRANSIENT_ERRORS:
                            raise ColabBridgeError(
                                f"Lost connection to Colab while polling 3D job: {exc}",
                                status_code=503,
                            ) from exc
                        continue

                    if poll_resp.status_code in (401, 403):
                        raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)
                    if poll_resp.status_code == 404:
                        raise ColabBridgeError(
                            f"Colab 3D job '{job_id}' was not found (bridge may have restarted). Please retry.",
                            status_code=502,
                        )
                    if poll_resp.status_code in (502, 503, 504):
                        consecutive_transient += 1
                        if consecutive_transient >= self.MAX_POLL_TRANSIENT_ERRORS:
                            raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)
                        continue
                    if poll_resp.status_code >= 400:
                        raise ColabBridgeError(self._extract_error(poll_resp), status_code=poll_resp.status_code)

                    consecutive_transient = 0
                    poll_data = poll_resp.json()
                    if on_stage and isinstance(poll_data.get("stage"), str):
                        on_stage(poll_data["stage"])

                    poll_status = str(poll_data.get("status") or "").lower()
                    if poll_status in ("done", "completed", "succeeded"):
                        result_payload = (
                            poll_data.get("result")
                            if isinstance(poll_data.get("result"), dict)
                            else poll_data
                        )
                        return self._normalize_3d_response(result_payload, payload)
                    if poll_status in ("error", "failed"):
                        raise ColabBridgeError(str(poll_data.get("error") or "Colab 3D job failed."), status_code=500)
        except ColabBridgeError:
            raise
        except httpx.TimeoutException as exc:
            raise ColabBridgeError("Timed out waiting for TRELLIS.2 3D generation on Colab.", status_code=504) from exc
        except httpx.HTTPError as exc:
            raise ColabBridgeError(f"Failed to reach Colab 3D endpoint: {exc}", status_code=503) from exc
