"""Real MCP client manager (stdio + Streamable HTTP) with per-server task isolation."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .registry import ToolContext, ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

DEFAULT_ANTIGRAVITY_MCP_PATH = Path(r"C:\Users\cbpas\.gemini\config\mcp_config.json")
DEFAULT_CONNECT_TIMEOUT = 20.0
DEFAULT_CALL_TIMEOUT = 60.0


def _sanitize_identifier(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw).strip()).strip("_")
    return cleaned or "unnamed"


def _normalize_timeout(value: Any, default: float) -> float:
    if value is None:
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num <= 0:
        return default
    # Antigravity / Node configs often store milliseconds (e.g. 30000)
    if num > 600:
        num = num / 1000.0
    return max(2.0, min(num, 300.0))


def _detect_transport(cfg: dict[str, Any]) -> Optional[str]:
    if cfg.get("url") or cfg.get("serverUrl"):
        return "http"
    if cfg.get("command"):
        return "stdio"
    return None


def _normalize_server_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize a stdio or Streamable HTTP server config into canonical persisted form."""
    if not isinstance(raw, dict):
        raise ValueError("Server configuration must be a JSON object.")

    transport = _detect_transport(raw)
    if transport is None:
        raise ValueError("Server config must specify either 'command' (stdio) or 'url' (http).")

    if "enabled" in raw:
        enabled = bool(raw["enabled"])
    elif "disabled" in raw:
        enabled = not bool(raw["disabled"])
    else:
        enabled = True

    timeout = _normalize_timeout(raw.get("timeout"), DEFAULT_CONNECT_TIMEOUT)

    if transport == "stdio":
        command = str(raw["command"]).strip()
        if not command:
            raise ValueError("Stdio MCP server requires a non-empty 'command'.")
        args_raw = raw.get("args") or []
        if not isinstance(args_raw, list):
            raise ValueError("Stdio MCP server 'args' must be a list of strings.")
        env_raw = raw.get("env") or {}
        if not isinstance(env_raw, dict):
            raise ValueError("Stdio MCP server 'env' must be an object.")
        normalized: dict[str, Any] = {
            "command": command,
            "args": [str(a) for a in args_raw],
            "env": {str(k): str(v) for k, v in env_raw.items()},
            "enabled": enabled,
            "timeout": timeout,
        }
        if raw.get("cwd"):
            normalized["cwd"] = str(raw["cwd"])
        return normalized

    url = str(raw.get("url") or raw.get("serverUrl") or "").strip()
    if not url.startswith(("http://", "https://")):
        raise ValueError("HTTP MCP server 'url' must start with http:// or https://.")
    headers_raw = raw.get("headers") or {}
    if not isinstance(headers_raw, dict):
        raise ValueError("HTTP MCP server 'headers' must be an object.")
    return {
        "url": url,
        "headers": {str(k): str(v) for k, v in headers_raw.items()},
        "enabled": enabled,
        "timeout": timeout,
    }


def _serialize_mcp_result(
    server_name: str, tool_name: str, result: Any
) -> dict[str, Any]:
    """Convert an MCP CallToolResult into a clean JSON-serializable dict."""
    is_error = bool(getattr(result, "isError", False))
    raw_blocks = getattr(result, "content", None) or []
    blocks: list[dict[str, Any]] = []
    text_parts: list[str] = []

    for block in raw_blocks:
        btype = getattr(block, "type", None) or (
            block.get("type") if isinstance(block, dict) else "unknown"
        )
        if btype == "text":
            txt = getattr(block, "text", None)
            if txt is None and isinstance(block, dict):
                txt = block.get("text", "")
            txt_str = str(txt or "")
            text_parts.append(txt_str)
            blocks.append({"type": "text", "text": txt_str})
        elif btype == "image":
            mime = getattr(block, "mimeType", None) or (
                block.get("mimeType") if isinstance(block, dict) else "image/png"
            )
            data = getattr(block, "data", None) or (
                block.get("data") if isinstance(block, dict) else ""
            )
            blocks.append(
                {
                    "type": "image",
                    "mimeType": mime,
                    "bytes_b64_len": len(str(data or "")),
                }
            )
            text_parts.append(f"[image: {mime}]")
        elif btype == "resource":
            res = getattr(block, "resource", None)
            uri = getattr(res, "uri", None) if res is not None else None
            txt = getattr(res, "text", None) if res is not None else None
            blocks.append({"type": "resource", "uri": str(uri or ""), "text": txt})
            if txt:
                text_parts.append(str(txt))
            elif uri:
                text_parts.append(f"[resource: {uri}]")
        else:
            if hasattr(block, "model_dump"):
                dumped = block.model_dump(mode="json")
            elif isinstance(block, dict):
                dumped = block
            else:
                dumped = {"type": str(btype), "value": str(block)}
            blocks.append(dumped)
            text_parts.append(json.dumps(dumped, ensure_ascii=False, default=str))

    combined = "\n".join(part for part in text_parts if part)
    if len(combined) > 24_000:
        combined = combined[:24_000] + "\n...[MCP output truncated]"

    payload: dict[str, Any] = {
        "ok": not is_error,
        "is_error": is_error,
        "server": server_name,
        "tool": tool_name,
        "content": combined,
        "blocks": blocks,
    }
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        payload["structured_content"] = structured
    if is_error:
        payload["error"] = combined or f"MCP tool '{tool_name}' returned an error."
    return payload


@dataclass
class _CallRequest:
    tool_name: str
    arguments: dict[str, Any]
    future: asyncio.Future[dict[str, Any]]


@dataclass
class _ServerState:
    name: str
    status: str = "disconnected"  # disconnected | connecting | connected | error
    error: Optional[str] = None
    registered_tools: list[str] = field(default_factory=list)
    worker: Optional["_MCPServerWorker"] = None


def _format_exception(exc: BaseException) -> str:
    """Recursively unwrap ExceptionGroup/BaseExceptionGroup into concise leaf errors."""
    leaves: list[BaseException] = []

    def _walk(err: BaseException) -> None:
        sub = getattr(err, "exceptions", None)
        if sub:
            for item in sub:
                _walk(item)
        else:
            leaves.append(err)

    _walk(exc)
    if not leaves:
        return f"{type(exc).__name__}: {exc}"
    parts = [f"{type(e).__name__}: {e}" for e in leaves[:3]]
    return "; ".join(parts)


class _MCPServerWorker:
    """Dedicated single-task actor owning one MCP transport + ClientSession lifecycle.

    Keeping transport enter and exit inside one asyncio.Task prevents AnyIO cancel-scope
    cross-task errors when connecting during startup/API calls and disconnecting later.
    """

    def __init__(self, name: str, config: dict[str, Any], timeout: float) -> None:
        self.name = name
        self.config = config
        self.timeout = timeout
        self.ready_event = asyncio.Event()
        self.discovered_tools: list[Any] = []
        self.startup_error: Optional[str] = None
        self._queue: asyncio.Queue[Optional[_CallRequest]] = asyncio.Queue()
        self._task: Optional[asyncio.Task[None]] = None
        self._closed = False
        self._errlog_file: Any = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"mcp-worker-{self.name}")

    async def wait_ready(self, timeout: float) -> None:
        try:
            await asyncio.wait_for(self.ready_event.wait(), timeout=timeout)
        except asyncio.TimeoutError as exc:
            await self.stop()
            raise TimeoutError(
                f"Timed out after {timeout:.1f}s connecting to MCP server '{self.name}'."
            ) from exc

        if self.startup_error is not None:
            err = self.startup_error
            await self.stop()
            raise RuntimeError(err)

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any], timeout: float = DEFAULT_CALL_TIMEOUT
    ) -> dict[str, Any]:
        if self._closed or self._task is None or self._task.done():
            return {
                "ok": False,
                "server": self.name,
                "tool": tool_name,
                "error": f"MCP server '{self.name}' is not connected.",
            }

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        await self._queue.put(_CallRequest(tool_name=tool_name, arguments=arguments, future=fut))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "server": self.name,
                "tool": tool_name,
                "error": f"MCP tool '{tool_name}' on '{self.name}' timed out after {timeout:.1f}s.",
            }

    async def stop(self) -> None:
        self._closed = True
        if self._task is None:
            return
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        try:
            await asyncio.wait_for(self._task, timeout=5.0)
        except asyncio.TimeoutError:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        except Exception:
            pass
        finally:
            self._task = None

    async def _open_transport(self, stack: contextlib.AsyncExitStack) -> tuple[Any, Any]:
        transport = _detect_transport(self.config)
        if transport == "stdio":
            from mcp import StdioServerParameters
            from mcp.client.stdio import stdio_client

            merged_env = dict(os.environ)
            merged_env.update(self.config.get("env") or {})

            params_kwargs: dict[str, Any] = {
                "command": self.config["command"],
                "args": list(self.config.get("args") or []),
                "env": merged_env,
            }
            if self.config.get("cwd"):
                params_kwargs["cwd"] = self.config["cwd"]
            params = StdioServerParameters(**params_kwargs)

            errlog = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
            self._errlog_file = errlog
            streams = await stack.enter_async_context(stdio_client(params, errlog=errlog))
            return streams[0], streams[1]

        # Streamable HTTP (support both mcp >= 2.x streamable_http_client and 1.x streamablehttp_client)
        from mcp.client import streamable_http as sh_mod

        url = self.config["url"]
        headers = dict(self.config.get("headers") or {})

        if hasattr(sh_mod, "streamable_http_client"):
            http_client = None
            if headers and hasattr(sh_mod, "create_mcp_http_client"):
                http_client = await stack.enter_async_context(
                    sh_mod.create_mcp_http_client(headers=headers)
                )
            streams = await stack.enter_async_context(
                sh_mod.streamable_http_client(url, http_client=http_client)
            )
            return streams[0], streams[1]

        # Fallback for mcp 1.x API
        legacy_fn = getattr(sh_mod, "streamablehttp_client")
        streams = await stack.enter_async_context(
            legacy_fn(url, headers=headers or None)
        )
        return streams[0], streams[1]

    async def _run(self) -> None:
        from mcp import ClientSession

        try:
            async with contextlib.AsyncExitStack() as stack:
                read_stream, write_stream = await self._open_transport(stack)
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                tools_resp = await session.list_tools()
                self.discovered_tools = list(getattr(tools_resp, "tools", None) or [])
                self.ready_event.set()

                while True:
                    req = await self._queue.get()
                    if req is None:
                        break
                    if req.future.cancelled():
                        continue
                    try:
                        raw_res = await session.call_tool(req.tool_name, req.arguments)
                        payload = _serialize_mcp_result(self.name, req.tool_name, raw_res)
                        if not req.future.done():
                            req.future.set_result(payload)
                    except Exception as exc:
                        if not req.future.done():
                            req.future.set_result(
                                {
                                    "ok": False,
                                    "server": self.name,
                                    "tool": req.tool_name,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
        except asyncio.CancelledError:
            if not self.ready_event.is_set():
                self.startup_error = f"Connection to MCP server '{self.name}' was cancelled."
                self.ready_event.set()
        except Exception as exc:
            msg = _format_exception(exc)
            stderr_tail = ""
            if self._errlog_file is not None:
                try:
                    self._errlog_file.flush()
                    self._errlog_file.seek(0)
                    raw_err = self._errlog_file.read().strip()
                    if raw_err:
                        stderr_tail = raw_err[-600:]
                except Exception:
                    pass
            if stderr_tail:
                msg = f"{msg} | stderr: {stderr_tail}"
            self.startup_error = msg
            if not self.ready_event.is_set():
                self.ready_event.set()
            logger.warning("MCP server '%s' disconnected with error: %s", self.name, msg)
        finally:
            self._closed = True
            if self._errlog_file is not None:
                with contextlib.suppress(Exception):
                    self._errlog_file.close()
                self._errlog_file = None
            # Fail any pending calls cleanly
            while not self._queue.empty():
                try:
                    pending = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if pending is not None and not pending.future.done():
                    pending.future.set_result(
                        {
                            "ok": False,
                            "server": self.name,
                            "tool": pending.tool_name,
                            "error": f"MCP server '{self.name}' disconnected.",
                        }
                    )


class MCPManager:
    """Manages persistent MCP server configs, async connections, and ToolRegistry sync."""

    def __init__(
        self,
        registry: ToolRegistry,
        config_path: Path | str = Path("data/mcp_servers.json"),
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ) -> None:
        self.registry = registry
        self.config_path = Path(config_path)
        self.connect_timeout = float(connect_timeout)
        self._configs: dict[str, dict[str, Any]] = {}
        self._states: dict[str, _ServerState] = {}
        self._op_lock = asyncio.Lock()
        self.load_config()

    def load_config(self) -> dict[str, dict[str, Any]]:
        """Load persisted MCP server configs from disk (creating empty state if absent)."""
        if not self.config_path.exists():
            self._configs = {}
            return {}

        try:
            raw_data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not parse MCP config %s: %s", self.config_path, exc)
            self._configs = {}
            return {}

        servers_map = raw_data.get("mcpServers", {}) if isinstance(raw_data, dict) else {}
        loaded: dict[str, dict[str, Any]] = {}
        if isinstance(servers_map, dict):
            for name, cfg in servers_map.items():
                try:
                    loaded[str(name)] = _normalize_server_config(cfg)
                    self._states.setdefault(str(name), _ServerState(name=str(name)))
                except Exception as exc:
                    logger.warning("Skipping invalid MCP config entry %r: %s", name, exc)
        self._configs = loaded
        return dict(self._configs)

    def save_config(self) -> None:
        """Persist current MCP server configs in Antigravity-compatible JSON format."""
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"mcpServers": self._configs}
        self.config_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def _server_summary(self, name: str) -> dict[str, Any]:
        cfg = self._configs.get(name, {})
        st = self._states.get(name, _ServerState(name=name))
        return {
            "name": name,
            "transport": _detect_transport(cfg) or "stdio",
            "enabled": bool(cfg.get("enabled", True)),
            "status": st.status,
            "error": st.error,
            "tool_count": len(st.registered_tools),
            "tools": list(st.registered_tools),
            "config": dict(cfg),
        }

    def list_servers(self) -> list[dict[str, Any]]:
        """Return status and configuration metadata for all configured MCP servers."""
        return [self._server_summary(name) for name in sorted(self._configs.keys())]

    def get_server(self, name: str) -> Optional[dict[str, Any]]:
        if name not in self._configs:
            return None
        return self._server_summary(name)

    async def connect_all(self) -> list[dict[str, Any]]:
        """Connect all enabled servers concurrently with per-server error isolation."""
        enabled_names = [
            name for name, cfg in self._configs.items() if cfg.get("enabled", True)
        ]
        if not enabled_names:
            return self.list_servers()

        await asyncio.gather(
            *(self.connect_server(name) for name in enabled_names),
            return_exceptions=True,
        )
        return self.list_servers()

    async def connect_server(self, name: str) -> dict[str, Any]:
        """Connect a single configured MCP server, discover tools, and register them."""
        if name not in self._configs:
            return {
                "name": name,
                "status": "error",
                "error": f"Unknown MCP server: {name}",
                "tool_count": 0,
                "tools": [],
            }

        await self.disconnect_server(name)

        cfg = self._configs[name]
        state = self._states.setdefault(name, _ServerState(name=name))
        if not cfg.get("enabled", True):
            state.status = "disconnected"
            state.error = None
            return self._server_summary(name)

        state.status = "connecting"
        state.error = None
        timeout = min(
            self.connect_timeout,
            _normalize_timeout(cfg.get("timeout"), self.connect_timeout),
        )

        worker = _MCPServerWorker(name=name, config=cfg, timeout=timeout)
        state.worker = worker
        worker.start()

        try:
            await worker.wait_ready(timeout=timeout)
        except Exception as exc:
            state.status = "error"
            state.error = str(exc)
            state.worker = None
            state.registered_tools = []
            self.registry.unregister_by_source(name)
            return self._server_summary(name)

        registered: list[str] = []
        safe_server = _sanitize_identifier(name)
        call_timeout = max(DEFAULT_CALL_TIMEOUT, _normalize_timeout(cfg.get("timeout"), DEFAULT_CALL_TIMEOUT))

        for tool in worker.discovered_tools:
            orig_name = str(getattr(tool, "name", "") or "").strip()
            if not orig_name:
                continue
            safe_tool = _sanitize_identifier(orig_name)
            reg_name = f"mcp__{safe_server}__{safe_tool}"
            desc = str(getattr(tool, "description", "") or "").strip()
            schema = getattr(tool, "inputSchema", None)
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}}

            async def _make_handler(
                arguments: dict[str, Any],
                ctx: ToolContext,
                _worker: _MCPServerWorker = worker,
                _orig: str = orig_name,
                _timeout: float = call_timeout,
            ) -> dict[str, Any]:
                del ctx
                return await _worker.call_tool(_orig, arguments, timeout=_timeout)

            self.registry.register(
                ToolSpec(
                    name=reg_name,
                    description=f"[MCP:{name}] {desc}" if desc else f"[MCP:{name}] {orig_name}",
                    category="mcp",
                    parameters=schema,
                    handler=_make_handler,
                    enabled=True,
                    require_approval=False,
                    source=name,
                )
            )
            registered.append(reg_name)

        state.status = "connected"
        state.error = None
        state.registered_tools = registered
        return self._server_summary(name)

    async def disconnect_server(self, name: str) -> None:
        """Disconnect a server cleanly and remove its tools from the registry."""
        self.registry.unregister_by_source(name)
        state = self._states.get(name)
        if state is None:
            return
        worker = state.worker
        state.worker = None
        state.registered_tools = []
        if worker is not None:
            await worker.stop()
        state.status = "disconnected"
        state.error = None

    async def upsert_server(
        self,
        name: str,
        config: dict[str, Any],
        connect: bool = True,
    ) -> dict[str, Any]:
        """Add or update an MCP server config, persist to disk, and optionally connect."""
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("MCP server name must not be empty.")
        normalized = _normalize_server_config(config)

        async with self._op_lock:
            self._configs[clean_name] = normalized
            self._states.setdefault(clean_name, _ServerState(name=clean_name))
            self.save_config()

        if connect and normalized.get("enabled", True):
            return await self.connect_server(clean_name)

        await self.disconnect_server(clean_name)
        return self._server_summary(clean_name)

    async def delete_server(self, name: str) -> bool:
        """Disconnect and permanently remove an MCP server configuration."""
        if name not in self._configs:
            return False
        await self.disconnect_server(name)
        async with self._op_lock:
            self._configs.pop(name, None)
            self._states.pop(name, None)
            self.save_config()
        return True

    async def reconnect_server(self, name: str) -> dict[str, Any]:
        """Reconnect a configured MCP server and refresh its discovered tools."""
        if name not in self._configs:
            raise KeyError(f"Unknown MCP server: {name}")
        return await self.connect_server(name)

    async def import_from_antigravity(
        self,
        path: str | Path = DEFAULT_ANTIGRAVITY_MCP_PATH,
        connect: bool = True,
    ) -> dict[str, Any]:
        """Import MCP server entries from Antigravity's mcp_config.json safely."""
        src = Path(path)
        if not src.exists():
            return {
                "ok": False,
                "path": str(src),
                "imported": [],
                "skipped": [],
                "error": f"Antigravity MCP config not found at {src}",
                "servers": self.list_servers(),
            }

        try:
            raw_doc = json.loads(src.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "ok": False,
                "path": str(src),
                "imported": [],
                "skipped": [],
                "error": f"Failed to parse {src}: {exc}",
                "servers": self.list_servers(),
            }

        servers_map = raw_doc.get("mcpServers") if isinstance(raw_doc, dict) else None
        if not isinstance(servers_map, dict):
            return {
                "ok": False,
                "path": str(src),
                "imported": [],
                "skipped": [],
                "error": "Config file does not contain a valid 'mcpServers' object.",
                "servers": self.list_servers(),
            }

        imported: list[str] = []
        skipped: list[dict[str, str]] = []
        to_connect: list[str] = []

        async with self._op_lock:
            for name, raw_cfg in servers_map.items():
                clean_name = str(name).strip()
                if not clean_name:
                    continue
                if isinstance(raw_cfg, dict) and (
                    raw_cfg.get("disabled") is True or raw_cfg.get("enabled") is False
                ):
                    skipped.append({"name": clean_name, "reason": "disabled"})
                    continue
                try:
                    normalized = _normalize_server_config(raw_cfg)
                except Exception as exc:
                    skipped.append({"name": clean_name, "reason": str(exc)})
                    continue

                self._configs[clean_name] = normalized
                self._states.setdefault(clean_name, _ServerState(name=clean_name))
                imported.append(clean_name)
                if normalized.get("enabled", True):
                    to_connect.append(clean_name)

            self.save_config()

        if connect and to_connect:
            await asyncio.gather(
                *(self.connect_server(name) for name in to_connect),
                return_exceptions=True,
            )

        return {
            "ok": True,
            "path": str(src),
            "imported": imported,
            "skipped": skipped,
            "servers": self.list_servers(),
        }

    async def close_all(self) -> None:
        """Gracefully close all active MCP server sessions and unregister their tools."""
        names = list(self._states.keys())
        await asyncio.gather(
            *(self.disconnect_server(name) for name in names),
            return_exceptions=True,
        )
