"""Multi-step agentic tool-calling loop with SSE streaming, approvals, and memory injection."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import re
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.checkpoints import CheckpointManager
from backend.colab_client import ColabBridgeError, ColabClient
from backend.config import DATA_DIR, PROJECT_ROOT, ConfigManager
from backend.hooks import HookManager
from backend.memory import MemoryStore
from backend.skills import SkillManager
from backend.tools import BrowserManager, ToolContext, ToolRegistry
from backend.workspace import PathTraversalError, WorkspaceManager, raw_file_url

MAX_AGENT_STEPS = 100
MAX_LENGTH_CONTINUATIONS = 5
MAX_TOOL_RESULT_CHARS = 24000
MAX_ATTACHED_TEXT_BYTES = 32768
APPROVAL_TIMEOUT_SECONDS = 600
DEFAULT_LLM_CTX_SIZE = 32768
CTX_CACHE_TTL_SECONDS = 60.0
MAX_CTX_COMPACTION_RETRIES = 2

_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_CTX_EXCEEDED_RE = re.compile(
    r"exceeds the available context size\s*\((\d+)\s*tokens\)|maximum context length is\s*(\d+)\s*tokens",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"(?:https?://[^\s)\"'`<>]+|/preview/[^\s)\"'`<>]+)")
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\.?[A-Za-z0-9_-]+/)*[A-Za-z0-9_.-]+\."
    r"(?:py|ts|tsx|js|jsx|html|css|json|md|txt|png|jpg|jpeg|webp|sql|toml|yaml|yml|ps1|sh|ipynb)(?![A-Za-z0-9_])"
)
_COMPACTED_HEADER = "[Compacted earlier project context]"


def _parse_context_exceeded_limit(error_text: str) -> int | None:
    """Extract server context limit from llama.cpp / OpenAI context-exceeded error messages."""
    match = _CTX_EXCEEDED_RE.search(error_text or "")
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    try:
        val = int(raw)
        return val if val >= 512 else None
    except (TypeError, ValueError):
        return None


def estimate_request_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Fast token count estimate covering messages, tool calls/results, and JSON tool schemas."""
    total = 32
    for msg in messages:
        total += 6
        content = msg.get("content")
        if isinstance(content, str):
            total += math.ceil(len(content) / 3.5)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total += math.ceil(len(str(part.get("text") or "")) / 3.5)
                elif part.get("type") == "image_url":
                    total += 512
                else:
                    total += math.ceil(len(json.dumps(part, ensure_ascii=False, default=str)) / 3.5)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += math.ceil(len(json.dumps(tool_calls, ensure_ascii=False, default=str)) / 3.2)
        if msg.get("name"):
            total += 4
        if msg.get("tool_call_id"):
            total += 4

    if tools:
        tools_json = json.dumps(tools, ensure_ascii=False, default=str)
        total += math.ceil(len(tools_json) / 3.2) + 32

    return int(total)


def _trim_text(text: str, max_chars: int, marker: str = "\n...[trimmed]...\n") -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= len(marker) + 16:
        return text[:max_chars]
    head_len = int((max_chars - len(marker)) * 0.72)
    tail_len = max(0, max_chars - len(marker) - head_len)
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def _summarize_tool_output(content: str, max_chars: int = 340) -> str:
    """Compact verbose tool JSON/text output while keeping key fields (ok, path, url, error)."""
    if len(content) <= max_chars:
        return content
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            compact: dict[str, Any] = {}
            for key in ("ok", "error", "path", "url", "preview_url", "status_code", "exit_code", "count", "seed", "width", "height"):
                if key in parsed and parsed[key] is not None:
                    compact[key] = parsed[key]
            for text_key in ("stdout", "stderr", "content", "text", "diff", "message"):
                val = parsed.get(text_key)
                if isinstance(val, str) and val.strip():
                    compact[text_key] = _trim_text(val.strip(), max(80, max_chars // 2), " ... ")
                    break
            compact["_compacted"] = True
            serialized = json.dumps(compact, ensure_ascii=False, default=str)
            if len(serialized) <= max_chars:
                return serialized
            return _trim_text(serialized, max_chars, "...}")
    except Exception:
        pass
    return _trim_text(content, max_chars, "\n...[older tool output compacted]...\n")


def _extract_message_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return ""


def _build_compacted_summary(older_messages: list[dict[str, Any]], max_chars: int = 2400) -> str:
    """Fold older conversation & tool messages into a dense project-context summary."""
    file_paths: list[str] = []
    urls: list[str] = []
    tool_outcomes: list[str] = []
    turn_notes: list[str] = []

    seen_paths: set[str] = set()
    seen_urls: set[str] = set()

    for msg in older_messages:
        role = str(msg.get("role") or "")
        text = _extract_message_text(msg)

        for url in _URL_RE.findall(text):
            if url not in seen_urls and len(urls) < 12:
                seen_urls.add(url)
                urls.append(url)
        for fp in _FILE_PATH_RE.findall(text):
            if fp not in seen_paths and len(file_paths) < 20:
                seen_paths.add(fp)
                file_paths.append(fp)

        if role == "tool":
            tname = str(msg.get("name") or "tool")
            brief = _summarize_tool_output(text, max_chars=140).replace("\n", " ")
            tool_outcomes.append(f"- {tname}: {brief}")
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                names = ", ".join(
                    str((tc.get("function") or {}).get("name") or tc.get("name") or "tool")
                    for tc in tcs
                    if isinstance(tc, dict)
                )
                if names:
                    turn_notes.append(f"- Assistant called: {names}")
            if text.strip():
                snippet = " ".join(text.strip().split())
                turn_notes.append(f"- Assistant: {_trim_text(snippet, 180, ' ... ')}")
        elif role == "user":
            if text.strip().startswith(_COMPACTED_HEADER):
                prior_body = text.strip()[len(_COMPACTED_HEADER) :].strip()
                if prior_body:
                    turn_notes.append(_trim_text(prior_body, 600, "\n..."))
            elif text.strip():
                snippet = " ".join(text.strip().split())
                turn_notes.append(f"- User: {_trim_text(snippet, 180, ' ... ')}")

    lines: list[str] = [_COMPACTED_HEADER]
    if file_paths:
        lines.append("Referenced files: " + ", ".join(file_paths))
    if urls:
        lines.append("Referenced URLs: " + ", ".join(urls))
    if turn_notes:
        lines.append("Earlier turns & decisions:")
        lines.extend(turn_notes[-10:])
    if tool_outcomes:
        lines.append("Earlier tool outcomes:")
        lines.extend(tool_outcomes[-10:])

    summary = "\n".join(lines)
    return _trim_text(summary, max_chars, "\n...[earlier summary trimmed]\n")


def _safe_tail_start(messages: list[dict[str, Any]], keep_tail: int) -> int:
    """Compute a slice index that keeps the newest `keep_tail` messages without orphaning tool results."""
    start = max(1, len(messages) - keep_tail)
    while start > 1 and messages[start].get("role") == "tool":
        start -= 1
    return start


def compact_messages_to_budget(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    input_budget: int,
    *,
    aggressive: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """Compact `messages` in-place copy to stay under `input_budget` estimated tokens."""
    if estimate_request_tokens(messages, tools) <= input_budget:
        return messages, False

    msgs: list[dict[str, Any]] = [dict(m) for m in messages]
    if len(msgs) <= 1:
        return msgs, False

    # Pass 1: Aggressively trim older verbose tool outputs while keeping the newest 4-6 messages intact.
    keep_tail = 4 if aggressive else 6
    tail_start = _safe_tail_start(msgs, keep_tail)
    tool_cap = 220 if aggressive else 360
    for idx in range(1, tail_start):
        if msgs[idx].get("role") == "tool" and isinstance(msgs[idx].get("content"), str):
            msgs[idx]["content"] = _summarize_tool_output(msgs[idx]["content"], max_chars=tool_cap)

    if estimate_request_tokens(msgs, tools) <= input_budget:
        return msgs, True

    # Pass 2: Fold older turns into a single [Compacted earlier project context] message.
    for candidate_tail in ((4, 2) if aggressive else (6, 4, 2)):
        t_start = _safe_tail_start(msgs, candidate_tail)
        if t_start > 1:
            older = msgs[1:t_start]
            summary_cap = 1200 if aggressive else 2400
            summary_text = _build_compacted_summary(older, max_chars=summary_cap)
            msgs = [msgs[0], {"role": "user", "content": summary_text}, *msgs[t_start:]]
        if estimate_request_tokens(msgs, tools) <= input_budget:
            return msgs, True

    # Pass 3: Trim remaining large tool results / compacted summary / oversized user payloads.
    for idx in range(1, len(msgs)):
        role = msgs[idx].get("role")
        content = msgs[idx].get("content")
        if role == "tool" and isinstance(content, str):
            msgs[idx]["content"] = _summarize_tool_output(content, max_chars=240 if aggressive else 600)
        elif isinstance(content, str) and content.startswith(_COMPACTED_HEADER):
            msgs[idx]["content"] = _trim_text(content, 500 if aggressive else 900, "\n...\n")

    if estimate_request_tokens(msgs, tools) <= input_budget:
        return msgs, True

    # Pass 3b: Under tight budgets (e.g. large tool schema + 8K ctx), fold down to [system, summary, latest_user].
    if len(msgs) > 3 and msgs[-1].get("role") == "user":
        summary_text = _build_compacted_summary(msgs[1:-1], max_chars=400 if aggressive else 650)
        msgs = [msgs[0], {"role": "user", "content": summary_text}, msgs[-1]]
        if estimate_request_tokens(msgs, tools) <= input_budget:
            return msgs, True

    # Trim oversized non-system text messages if still over budget.
    for idx in range(1, len(msgs)):
        content = msgs[idx].get("content")
        if isinstance(content, str) and len(content) > 1200:
            msgs[idx]["content"] = _trim_text(content, 1200 if idx == len(msgs) - 1 else 500)
        elif isinstance(content, list):
            new_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    p = dict(part)
                    p["text"] = _trim_text(str(p.get("text") or ""), 1200)
                    new_parts.append(p)
                else:
                    new_parts.append(part)
            msgs[idx]["content"] = new_parts

    if estimate_request_tokens(msgs, tools) <= input_budget:
        return msgs, True

    # Final safety trim on system prompt (preserving base instructions) if server ctx is very small.
    if isinstance(msgs[0].get("content"), str) and len(msgs[0]["content"]) > 1200:
        msgs[0]["content"] = _trim_text(msgs[0]["content"], 1200, "\n...[workspace/memory summary trimmed]...\n")

    return msgs, True


def _safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return {}
    text = raw.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        # Attempt to recover a JSON object inside noisy text.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        return {"_raw": text}


def _parse_qwen_tool_call_body(body: str) -> dict[str, Any] | None:
    """Parse inner contents of a Qwen <tool_call>...</tool_call> block."""
    text = body.strip()
    if not text:
        return None
    # Standard Qwen JSON format: {"name": "...", "arguments": {...}}
    parsed = _safe_json_loads(text)
    if isinstance(parsed, dict) and parsed.get("name"):
        args = parsed.get("arguments", {})
        if isinstance(args, str):
            args = _safe_json_loads(args)
        elif not isinstance(args, dict):
            args = {"value": args}
        return {
            "id": f"call_{uuid.uuid4().hex[:10]}",
            "name": str(parsed["name"]).strip(),
            "arguments": args,
        }

    # Fallback Qwen3.5/Qwen4 XML parameter format: <function=name><parameter=k>v</parameter></function>
    fn_match = re.search(r"<function=([^>\s]+)>", text)
    if fn_match:
        name = fn_match.group(1).strip()
        args: dict[str, Any] = {}
        for p_match in re.finditer(r"<parameter=([^>\s]+)>(.*?)</parameter>", text, re.DOTALL):
            key = p_match.group(1).strip()
            val_raw = p_match.group(2).strip()
            try:
                args[key] = json.loads(val_raw)
            except Exception:
                args[key] = val_raw
        return {
            "id": f"call_{uuid.uuid4().hex[:10]}",
            "name": name,
            "arguments": args,
        }
    return None


class _QwenStreamTagSplitter:
    """Streaming splitter separating normal tokens, <think> blocks, and <tool_call> blocks."""

    _OPEN_THINK = "<think>"
    _CLOSE_THINK = "</think>"
    _OPEN_TOOL = "<tool_call>"
    _CLOSE_TOOL = "</tool_call>"

    def __init__(self) -> None:
        self._mode = "normal"  # normal | think | tool_call
        self._buf = ""
        self._tool_buf = ""
        self.parsed_tool_calls: list[dict[str, Any]] = []

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Consume a delta chunk and return list of (event_type, delta) pairs."""
        if not text:
            return []
        self._buf += text
        out: list[tuple[str, str]] = []

        while self._buf:
            if self._mode == "normal":
                idx_think = self._buf.find(self._OPEN_THINK)
                idx_tool = self._buf.find(self._OPEN_TOOL)
                candidates = [(idx, kind) for idx, kind in ((idx_think, "think"), (idx_tool, "tool")) if idx != -1]
                if candidates:
                    idx, kind = min(candidates, key=lambda x: x[0])
                    if idx > 0:
                        out.append(("token", self._buf[:idx]))
                    tag = self._OPEN_THINK if kind == "think" else self._OPEN_TOOL
                    self._buf = self._buf[idx + len(tag) :]
                    if kind == "think":
                        self._mode = "think"
                    else:
                        self._mode = "tool_call"
                        self._tool_buf = ""
                    continue

                # Keep any suffix that could be the start of <think> or <tool_call>.
                keep = self._partial_suffix_len(self._buf, (self._OPEN_THINK, self._OPEN_TOOL))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("token", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            elif self._mode == "think":
                idx_close = self._buf.find(self._CLOSE_THINK)
                if idx_close != -1:
                    if idx_close > 0:
                        out.append(("thinking", self._buf[:idx_close]))
                    self._buf = self._buf[idx_close + len(self._CLOSE_THINK) :]
                    self._mode = "normal"
                    continue
                keep = self._partial_suffix_len(self._buf, (self._CLOSE_THINK,))
                emit_len = len(self._buf) - keep
                if emit_len > 0:
                    out.append(("thinking", self._buf[:emit_len]))
                    self._buf = self._buf[emit_len:]
                break

            else:  # tool_call
                idx_close = self._buf.find(self._CLOSE_TOOL)
                if idx_close != -1:
                    self._tool_buf += self._buf[:idx_close]
                    parsed = _parse_qwen_tool_call_body(self._tool_buf)
                    if parsed is not None:
                        self.parsed_tool_calls.append(parsed)
                    self._tool_buf = ""
                    self._buf = self._buf[idx_close + len(self._CLOSE_TOOL) :]
                    self._mode = "normal"
                    continue
                keep = self._partial_suffix_len(self._buf, (self._CLOSE_TOOL,))
                take_len = len(self._buf) - keep
                if take_len > 0:
                    self._tool_buf += self._buf[:take_len]
                    self._buf = self._buf[take_len:]
                break

        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if self._mode == "normal" and self._buf:
            out.append(("token", self._buf))
        elif self._mode == "think" and self._buf:
            out.append(("thinking", self._buf))
        elif self._mode == "tool_call":
            rem = (self._tool_buf + self._buf).strip()
            parsed = _parse_qwen_tool_call_body(rem)
            if parsed is not None:
                self.parsed_tool_calls.append(parsed)
            elif rem:
                out.append(("token", f"<tool_call>{rem}"))
        self._buf = ""
        self._tool_buf = ""
        self._mode = "normal"
        return out

    @staticmethod
    def _partial_suffix_len(text: str, tags: tuple[str, ...]) -> int:
        max_keep = 0
        for tag in tags:
            limit = min(len(text), len(tag) - 1)
            for k in range(limit, 0, -1):
                if text.endswith(tag[:k]):
                    if k > max_keep:
                        max_keep = k
                    break
        return max_keep


@dataclass
class _PendingApproval:
    approval_id: str
    event: asyncio.Event = field(default_factory=asyncio.Event)
    approved: bool = False


@dataclass
class _SessionRunState:
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[Any] | None = None
    approvals: dict[str, _PendingApproval] = field(default_factory=dict)
    pending_tool_names: dict[str, str] = field(default_factory=dict)
    current_approval_id: str | None = None


class AgentOrchestrator:
    """Runs multi-step agent turns with tool calling, approvals, memory, and SSE output."""

    def __init__(
        self,
        config_manager: ConfigManager,
        memory_store: MemoryStore,
        workspace_manager: WorkspaceManager,
        colab_client: ColabClient,
        tool_registry: ToolRegistry,
        browser_manager: BrowserManager,
        checkpoint_manager: CheckpointManager | None = None,
        skill_manager: SkillManager | None = None,
        hook_manager: HookManager | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.memory_store = memory_store
        self.workspace_manager = workspace_manager
        self.colab_client = colab_client
        self.tool_registry = tool_registry
        self.browser_manager = browser_manager
        self.checkpoint_manager = checkpoint_manager or CheckpointManager(
            workspace_manager, memory_store
        )
        self.skill_manager = skill_manager or SkillManager(
            PROJECT_ROOT / "skills", workspace_manager
        )
        self.hook_manager = hook_manager or HookManager(DATA_DIR, workspace_manager)
        self._active_runs: dict[str, _SessionRunState] = {}
        self._session_approved_tools: dict[str, set[str]] = {}
        self._cached_ctx_size: int | None = None
        self._cached_ctx_base_url: str = ""
        self._cached_ctx_ts: float = 0.0

    def _update_cached_ctx_size(self, ctx_size: int) -> None:
        if ctx_size >= 512:
            self._cached_ctx_size = int(ctx_size)
            self._cached_ctx_base_url = self.colab_client.base_url
            self._cached_ctx_ts = time.monotonic()

    async def _get_active_ctx_size(self) -> int:
        now = time.monotonic()
        current_url = self.colab_client.base_url
        if (
            self._cached_ctx_size is not None
            and self._cached_ctx_base_url == current_url
            and (now - self._cached_ctx_ts) < CTX_CACHE_TTL_SECONDS
        ):
            return self._cached_ctx_size

        ctx_size = DEFAULT_LLM_CTX_SIZE
        got_live_ctx = False
        try:
            status = await self.colab_client.get_gpu_status()
            raw_ctx = status.get("llm_ctx_size") if isinstance(status, dict) else None
            if raw_ctx is not None and int(raw_ctx) >= 512:
                ctx_size = int(raw_ctx)
                got_live_ctx = True
        except Exception:
            pass

        if got_live_ctx:
            self._update_cached_ctx_size(ctx_size)
        return ctx_size

    def resolve_approval(
        self,
        session_id: str,
        approved: bool,
        approval_id: str | None = None,
        approve_for_session: bool = False,
    ) -> bool:
        run = self._active_runs.get(session_id)
        if run is None:
            return False
        target_id = approval_id or run.current_approval_id
        if not target_id or target_id not in run.approvals:
            return False
        pending = run.approvals[target_id]
        pending.approved = bool(approved)
        if approved and approve_for_session:
            tool_name = run.pending_tool_names.get(target_id)
            if tool_name:
                self._session_approved_tools.setdefault(session_id, set()).add(tool_name)
        pending.event.set()
        return True

    def stop_session(self, session_id: str) -> bool:
        run = self._active_runs.get(session_id)
        if run is None:
            return False
        run.cancel_event.set()
        for pending in list(run.approvals.values()):
            pending.approved = False
            pending.event.set()
        if run.task is not None and not run.task.done():
            run.task.cancel()
        return True

    def _build_system_prompt(
        self,
        user_message: str,
        use_memory: bool,
        *,
        harness_mode: str = "agent",
        active_skills: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        cfg = self.config_manager.get()
        sections = [cfg.default_system_prompt.strip()]

        if harness_mode == "plan":
            sections.append(
                "## Execution Mode: PLAN (Read-Only)\n"
                "- You are in PLAN mode. Explore the workspace using read-only tools (`list_dir`, `read_file`, "
                "`glob_files`, `search_files`, `git_status`, `git_diff`, `web_search`, `read_skill`).\n"
                "- Do NOT modify files, run mutating commands, or generate/write artifacts.\n"
                "- Call `update_plan` to create a concrete, ordered step-by-step plan for the user to approve."
            )
        elif harness_mode == "ask":
            sections.append(
                "## Execution Mode: ASK (Read-Only Q&A)\n"
                "- You are in ASK mode. Answer directly or inspect with read-only tools without modifying workspace files."
            )

        sections.append("## Active Workspace\n" + self.workspace_manager.get_workspace_summary())

        rules = self.skill_manager.load_workspace_rules()
        if rules:
            rule_lines = ["## Workspace Instructions"]
            for r in rules:
                rule_lines.append(f"### {r['path']}\n{r['content']}")
            sections.append("\n\n".join(rule_lines))

        skills_list = self.skill_manager.list_skills()
        if skills_list:
            sk_lines = [
                "## Available Skills (call `read_skill(name)` when relevant)"
            ]
            for sk in skills_list[:20]:
                sk_lines.append(f"- `{sk['name']}` ({sk['source']}): {sk['description']}")
            sections.append("\n".join(sk_lines))

        for sk_name in active_skills or []:
            sk_data = self.skill_manager.get_skill(sk_name)
            if sk_data and sk_data.get("content"):
                sections.append(f"## Active Skill: {sk_data['name']}\n{sk_data['content'][:8000]}")

        recalled: list[dict[str, Any]] = []
        if use_memory:
            recalled = self.memory_store.get_pinned_and_relevant(user_message, limit=8)
            if recalled:
                mem_lines = ["## Long-Term Memory Vault (Pinned & Relevant)"]
                for item in recalled:
                    pin_tag = "[PINNED] " if item.get("pinned") else ""
                    cat = item.get("category", "general")
                    tags = ", ".join(item.get("tags") or [])
                    tag_suffix = f" (tags: {tags})" if tags else ""
                    mem_lines.append(f"- {pin_tag}[{cat}] {item['content']}{tag_suffix}")
                sections.append("\n".join(mem_lines))

        return "\n\n".join(sections), recalled

    def _prepare_user_turn(
        self,
        user_message: str,
        attachments: list[dict[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], str, list[dict[str, Any]]]:
        """Build persisted attachments metadata, plain text fallback, and multimodal parts."""
        persisted_attachments: list[dict[str, Any]] = []
        text_blocks: list[str] = [user_message.strip()] if user_message.strip() else []
        image_parts: list[dict[str, Any]] = []

        for item in attachments or []:
            rel = str(item.get("path") or "").strip()
            if not rel:
                continue
            try:
                resolved = self.workspace_manager.resolve_path(rel)
                if not resolved.exists() or resolved.is_dir():
                    continue
                rel_posix = self.workspace_manager.to_rel_posix(resolved)
                raw_bytes, mime, _ = self.workspace_manager.read_bytes(rel_posix)
                is_image = mime.startswith("image/")
                meta = {
                    "path": rel_posix,
                    "name": item.get("name") or resolved.name,
                    "mime_type": mime,
                    "size": len(raw_bytes),
                    "is_image": is_image,
                    "url": raw_file_url(rel_posix),
                }
                persisted_attachments.append(meta)

                if is_image:
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    data_url = f"data:{mime};base64,{b64}"
                    image_parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    text_blocks.append(
                        f"[Attached image: workspace path `{rel_posix}` ({mime}, {len(raw_bytes)} bytes). "
                        f"If editing this image, pass image_path=\"{rel_posix}\" to edit_image.]"
                    )
                else:
                    snippet = raw_bytes[:MAX_ATTACHED_TEXT_BYTES]
                    if b"\x00" in snippet[:4096]:
                        text_blocks.append(
                            f"[Attached binary file: workspace path `{rel_posix}` ({mime}, {len(raw_bytes)} bytes)]"
                        )
                    else:
                        decoded = snippet.decode("utf-8", errors="replace")
                        trunc = "\n... [truncated]" if len(raw_bytes) > MAX_ATTACHED_TEXT_BYTES else ""
                        ext = resolved.suffix.lstrip(".")
                        text_blocks.append(
                            f"[Attached file: `{rel_posix}`]\n```{ext}\n{decoded}{trunc}\n```"
                        )
            except (PathTraversalError, OSError):
                continue

        plain_text = "\n\n".join(text_blocks) if text_blocks else user_message
        multimodal_parts: list[dict[str, Any]] = []
        if image_parts:
            multimodal_parts.append({"type": "text", "text": plain_text})
            multimodal_parts.extend(image_parts)
        return persisted_attachments, plain_text, multimodal_parts

    def _build_conversation_messages(
        self,
        session_id: str,
        system_prompt: str,
        current_user_plain: str,
        current_user_multimodal: list[dict[str, Any]],
        *,
        use_multimodal: bool = True,
    ) -> list[dict[str, Any]]:
        history = self.memory_store.get_messages(session_id, limit=40)
        # Exclude the just-saved current user message (last item) so we format it cleanly with attachments.
        prior = history[:-1] if history and history[-1]["role"] == "user" else history

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for msg in prior:
            role = msg["role"]
            if role not in ("user", "assistant"):
                continue
            content = msg.get("content") or ""
            if role == "assistant" and not content and msg.get("tool_calls"):
                names = ", ".join(tc.get("name", "tool") for tc in msg["tool_calls"])
                content = f"[Used tools: {names}]"
            if content:
                messages.append({"role": role, "content": content})

        if use_multimodal and current_user_multimodal:
            messages.append({"role": "user", "content": current_user_multimodal})
        else:
            messages.append({"role": "user", "content": current_user_plain})
        return messages

    async def stream_turn(
        self,
        session_id: str,
        message: str,
        *,
        attachments: list[dict[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        use_tools: bool = True,
        use_memory: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_agent_steps: int | None = None,
        harness_mode: str | None = None,
        active_skills: list[str] | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Execute an agent turn and yield `(event_name, payload)` tuples for SSE streaming."""
        session = self.memory_store.get_session(session_id, include_messages=False)
        if session is None:
            yield ("error", {"message": f"Session '{session_id}' not found."})
            return

        # Stop any prior lingering run on the same session.
        if session_id in self._active_runs:
            self.stop_session(session_id)

        cfg = self.config_manager.get()
        eff_thinking = cfg.enable_thinking if enable_thinking is None else bool(enable_thinking)
        eff_temp = cfg.temperature if temperature is None else float(temperature)
        eff_max_tokens = cfg.max_tokens if max_tokens is None else int(max_tokens)
        eff_max_steps = (
            getattr(cfg, "max_agent_steps", MAX_AGENT_STEPS)
            if max_agent_steps is None
            else max(1, min(500, int(max_agent_steps)))
        )
        eff_mode = (harness_mode or getattr(cfg, "harness_mode", "agent") or "agent").strip().lower()
        if eff_mode not in ("agent", "plan", "ask"):
            eff_mode = "agent"
        turn_start_ts = time.monotonic()

        persisted_attachments, plain_user_text, multimodal_parts = self._prepare_user_turn(message, attachments)

        # Save user message immediately.
        self.memory_store.add_message(
            session_id,
            "user",
            message,
            attachments=persisted_attachments,
        )

        # Auto-title new session from the first prompt.
        if session.get("title") in ("New Session", "New thread", "Untitled thread", "", None) and message.strip():
            first_line = message.strip().splitlines()[0]
            first_clause = re.split(r"[.!?]\s+", first_line, maxsplit=1)[0].strip()
            auto_title = (first_clause or first_line)[:48].strip()
            if auto_title:
                self.memory_store.update_session(session_id, title=auto_title)

        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        run_state = _SessionRunState()
        self._active_runs[session_id] = run_state

        turn_images: list[dict[str, Any]] = []
        turn_tool_records: list[dict[str, Any]] = []
        full_content_parts: list[str] = []
        full_thinking_parts: list[str] = []
        current_tool_call_id: str = ""

        async def emit(event_type: str, data: dict[str, Any]) -> None:
            if event_type == "image" and isinstance(data, dict):
                enriched = dict(data)
                enriched.setdefault("id", uuid.uuid4().hex[:10])
                enriched.setdefault("mode", enriched.get("action", "generate"))
                if enriched.get("path"):
                    self.workspace_manager.record_image_metadata(str(enriched["path"]), enriched)
                turn_images.append(enriched)
                await queue.put((event_type, enriched))
                return
            await queue.put((event_type, data))

        async def request_approval(
            tool_name: str,
            arguments: dict[str, Any],
            reason: str = "",
        ) -> bool:
            if run_state.cancel_event.is_set():
                return False
            if tool_name in self._session_approved_tools.get(session_id, set()):
                return True
            approval_id = uuid.uuid4().hex[:10]
            pending = _PendingApproval(approval_id=approval_id)
            run_state.approvals[approval_id] = pending
            run_state.pending_tool_names[approval_id] = tool_name
            run_state.current_approval_id = approval_id
            await emit(
                "approval_required",
                {
                    "approval_id": approval_id,
                    "tool_call_id": current_tool_call_id,
                    "name": tool_name,
                    "arguments": arguments,
                    "reason": reason or f"Approve execution of '{tool_name}'?",
                },
            )
            wait_approval = asyncio.create_task(pending.event.wait())
            wait_cancel = asyncio.create_task(run_state.cancel_event.wait())
            try:
                done, pending_tasks = await asyncio.wait(
                    {wait_approval, wait_cancel},
                    timeout=APPROVAL_TIMEOUT_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending_tasks:
                    t.cancel()
                if not done or run_state.cancel_event.is_set():
                    return False
                return pending.approved
            finally:
                run_state.approvals.pop(approval_id, None)
                run_state.pending_tool_names.pop(approval_id, None)
                if run_state.current_approval_id == approval_id:
                    run_state.current_approval_id = None

        async def _run_loop() -> None:
            nonlocal current_tool_call_id
            stopped = False
            try:
                system_prompt, recalled = self._build_system_prompt(
                    message,
                    use_memory,
                    harness_mode=eff_mode,
                    active_skills=active_skills,
                )
                if recalled:
                    await emit("memory", {"action": "recalled", "count": len(recalled), "memories": recalled})

                llm_messages = self._build_conversation_messages(
                    session_id,
                    system_prompt,
                    plain_user_text,
                    multimodal_parts,
                    use_multimodal=bool(multimodal_parts),
                )
                if not use_tools:
                    openai_tools = None
                elif eff_mode == "plan":
                    openai_tools = self.tool_registry.openai_tools(read_only_only=True)
                elif eff_mode == "ask":
                    openai_tools = self.tool_registry.openai_tools(
                        read_only_only=True,
                        exclude_names={"update_plan"},
                    )
                else:
                    openai_tools = self.tool_registry.openai_tools()
                if openai_tools is not None and len(openai_tools) == 0:
                    openai_tools = None

                checkpoint_collector: list[dict[str, Any]] = []
                ctx = ToolContext(
                    workspace_root=self.workspace_manager.root,
                    memory_store=self.memory_store,
                    colab_client=self.colab_client,
                    browser_manager=self.browser_manager,
                    session_id=session_id,
                    emit=emit,
                    request_approval=request_approval,
                    config=cfg,
                    checkpoint_collector=checkpoint_collector,
                    skill_manager=self.skill_manager,
                    subagent_runner=self.run_read_only_subagent,
                    harness_mode=eff_mode,
                )

                hit_step_limit = False
                length_continuations = 0
                for step in range(eff_max_steps):
                    if run_state.cancel_event.is_set():
                        stopped = True
                        break

                    # Proactive long-horizon context budgeting & compaction
                    active_ctx_size = await self._get_active_ctx_size()
                    step_max_tokens = (
                        min(eff_max_tokens, max(512, int(active_ctx_size * 0.5)))
                        if eff_max_tokens >= active_ctx_size
                        else eff_max_tokens
                    )
                    input_budget = max(2048, int(active_ctx_size * 0.80) - step_max_tokens)
                    step_tools = openai_tools
                    est_before = estimate_request_tokens(llm_messages, step_tools)
                    await emit(
                        "context_usage",
                        {
                            "estimated_tokens": est_before,
                            "ctx_size": active_ctx_size,
                            "percent": round(min(100.0, (est_before / max(1, active_ctx_size)) * 100.0), 1),
                        },
                    )
                    if est_before > input_budget:
                        llm_messages, did_compact = compact_messages_to_budget(
                            llm_messages,
                            step_tools,
                            input_budget,
                        )
                        if did_compact:
                            est_after = estimate_request_tokens(llm_messages, step_tools)
                            await emit(
                                "status",
                                {
                                    "stage": "compacting",
                                    "step": step + 1,
                                    "message": "Compacting context for long project horizon...",
                                    "estimated_tokens": est_before,
                                    "compacted_tokens": est_after,
                                    "ctx_size": active_ctx_size,
                                },
                            )

                    await emit(
                        "status",
                        {
                            "stage": "streaming",
                            "step": step + 1,
                            "message": "Thinking and streaming response..." if step == 0 else f"Continuing step {step + 1}...",
                        },
                    )

                    splitter = _QwenStreamTagSplitter()
                    step_text_parts: list[str] = []
                    step_thinking_parts: list[str] = []
                    openai_tc_acc: dict[int, dict[str, str]] = {}
                    step_finish_reason: str | None = None

                    # Stream completion (with reactive context-limit compaction retry + multimodal plain-text fallback).
                    tried_plain_fallback = False
                    ctx_retries = 0
                    while True:
                        try:
                            async for chunk in self.colab_client.stream_chat_completions(
                                llm_messages,
                                tools=step_tools,
                                temperature=eff_temp,
                                max_tokens=step_max_tokens,
                                enable_thinking=eff_thinking,
                            ):
                                if run_state.cancel_event.is_set():
                                    stopped = True
                                    break

                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                fr = choices[0].get("finish_reason")
                                if fr:
                                    step_finish_reason = str(fr)
                                delta = choices[0].get("delta") or {}

                                # Dedicated reasoning_content field (llama.cpp / Qwen)
                                reasoning = delta.get("reasoning_content") or delta.get("thinking")
                                if reasoning:
                                    step_thinking_parts.append(reasoning)
                                    full_thinking_parts.append(reasoning)
                                    await emit("thinking", {"delta": reasoning})

                                # Content tokens (also split inline <think> & <tool_call> tags)
                                content_delta = delta.get("content")
                                if content_delta:
                                    for ev_kind, ev_text in splitter.feed(content_delta):
                                        if ev_kind == "thinking":
                                            step_thinking_parts.append(ev_text)
                                            full_thinking_parts.append(ev_text)
                                            await emit("thinking", {"delta": ev_text})
                                        elif ev_kind == "token":
                                            step_text_parts.append(ev_text)
                                            full_content_parts.append(ev_text)
                                            await emit("token", {"delta": ev_text})

                                # OpenAI streaming tool_calls deltas
                                tc_deltas = delta.get("tool_calls")
                                if isinstance(tc_deltas, list):
                                    for item in tc_deltas:
                                        if not isinstance(item, dict):
                                            continue
                                        idx = int(item.get("index", 0))
                                        slot = openai_tc_acc.setdefault(
                                            idx,
                                            {"id": "", "name": "", "arguments": ""},
                                        )
                                        if item.get("id"):
                                            slot["id"] = str(item["id"])
                                        fn = item.get("function") or {}
                                        if isinstance(fn, dict):
                                            if fn.get("name"):
                                                slot["name"] += str(fn["name"])
                                            if fn.get("arguments") is not None:
                                                slot["arguments"] += str(fn["arguments"])
                            break
                        except ColabBridgeError as exc:
                            # Reactive safety net: parse exact server context limit, compact aggressively, and retry.
                            server_ctx = _parse_context_exceeded_limit(str(exc))
                            if server_ctx is not None and ctx_retries < MAX_CTX_COMPACTION_RETRIES:
                                ctx_retries += 1
                                self._update_cached_ctx_size(server_ctx)
                                active_ctx_size = server_ctx
                                step_max_tokens = min(step_max_tokens, max(512, server_ctx // 4))
                                ratio = 0.72 if ctx_retries == 1 else 0.55
                                retry_budget = max(1024, int(server_ctx * ratio) - step_max_tokens)
                                if (
                                    ctx_retries == MAX_CTX_COMPACTION_RETRIES
                                    and step_tools is not None
                                    and estimate_request_tokens([], step_tools) > int(server_ctx * 0.65)
                                ):
                                    step_tools = None
                                est_prev = estimate_request_tokens(llm_messages, step_tools)
                                llm_messages, _ = compact_messages_to_budget(
                                    llm_messages,
                                    step_tools,
                                    retry_budget,
                                    aggressive=True,
                                )
                                est_now = estimate_request_tokens(llm_messages, step_tools)
                                splitter = _QwenStreamTagSplitter()
                                step_text_parts.clear()
                                step_thinking_parts.clear()
                                openai_tc_acc.clear()
                                await emit(
                                    "status",
                                    {
                                        "stage": "compacting",
                                        "step": step + 1,
                                        "message": f"Compacting context for long project horizon (limit {server_ctx} tokens, retry {ctx_retries})...",
                                        "estimated_tokens": est_prev,
                                        "compacted_tokens": est_now,
                                        "ctx_size": server_ctx,
                                        "retry": ctx_retries,
                                    },
                                )
                                continue

                            # If first step failed with 400/422/500 while multimodal image_url was attached, retry once with plain text.
                            if (
                                step == 0
                                and multimodal_parts
                                and not tried_plain_fallback
                                and not step_text_parts
                                and exc.status_code in (400, 422, 500)
                            ):
                                tried_plain_fallback = True
                                llm_messages = self._build_conversation_messages(
                                    session_id,
                                    system_prompt,
                                    plain_user_text,
                                    [],
                                    use_multimodal=False,
                                )
                                continue
                            raise

                    # Flush any remaining buffered text/tags from the stream parser.
                    for ev_kind, ev_text in splitter.flush():
                        if ev_kind == "thinking":
                            step_thinking_parts.append(ev_text)
                            full_thinking_parts.append(ev_text)
                            await emit("thinking", {"delta": ev_text})
                        elif ev_kind == "token":
                            step_text_parts.append(ev_text)
                            full_content_parts.append(ev_text)
                            await emit("token", {"delta": ev_text})

                    if stopped:
                        break

                    step_text = "".join(step_text_parts)

                    # Gather tool calls: prefer OpenAI structured tool_calls, fallback to Qwen XML <tool_call> blocks.
                    parsed_calls: list[dict[str, Any]] = []
                    if openai_tc_acc:
                        for idx in sorted(openai_tc_acc.keys()):
                            slot = openai_tc_acc[idx]
                            if not slot["name"].strip():
                                continue
                            parsed_calls.append(
                                {
                                    "id": slot["id"] or f"call_{uuid.uuid4().hex[:10]}",
                                    "name": slot["name"].strip(),
                                    "arguments": _safe_json_loads(slot["arguments"]),
                                }
                            )
                    elif splitter.parsed_tool_calls:
                        parsed_calls = list(splitter.parsed_tool_calls)
                    elif "<tool_call>" in step_text:
                        for match in _XML_TOOL_CALL_RE.finditer(step_text):
                            parsed = _parse_qwen_tool_call_body(match.group(1))
                            if parsed is not None:
                                parsed_calls.append(parsed)

                    if not parsed_calls or not use_tools:
                        if (
                            step_finish_reason == "length"
                            and length_continuations < MAX_LENGTH_CONTINUATIONS
                            and step_text.strip()
                            and step + 1 < eff_max_steps
                        ):
                            length_continuations += 1
                            llm_messages.append({"role": "assistant", "content": step_text})
                            llm_messages.append(
                                {
                                    "role": "user",
                                    "content": "Continue seamlessly from where you left off without repeating.",
                                }
                            )
                            await emit(
                                "status",
                                {
                                    "stage": "continuing",
                                    "step": step + 1,
                                    "message": f"Output hit max_tokens ({step_max_tokens}); continuing automatically ({length_continuations}/{MAX_LENGTH_CONTINUATIONS})...",
                                },
                            )
                            continue
                        # Final assistant answer reached!
                        break

                    # Record assistant message with tool_calls into the working LLM context.
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": step_text if step_text.strip() else None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                                },
                            }
                            for tc in parsed_calls
                        ],
                    }
                    llm_messages.append(assistant_msg)

                    # Helper to execute a single tool with PreToolUse / PostToolUse hooks and latency timing.
                    async def _execute_one_tool(tc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool, int]:
                        tc_name = tc["name"]
                        tc_args = tc["arguments"]
                        t0 = time.perf_counter()
                        pre = await self.hook_manager.run_hooks(
                            "PreToolUse",
                            tool_name=tc_name,
                            arguments=tc_args if isinstance(tc_args, dict) else {"raw": tc_args},
                            session_id=session_id,
                        )
                        if pre.get("blocked"):
                            dur = int((time.perf_counter() - t0) * 1000)
                            return (
                                tc,
                                {
                                    "ok": False,
                                    "blocked_by_hook": True,
                                    "hook": pre.get("hook_name", pre.get("hook_id", "")),
                                    "error": pre.get("reason") or "Blocked by PreToolUse hook",
                                },
                                False,
                                dur,
                            )

                        res = await self.tool_registry.execute(tc_name, tc_args, ctx)
                        dur = int((time.perf_counter() - t0) * 1000)
                        ok_val = bool(res.get("ok", True)) if isinstance(res, dict) else True

                        post = await self.hook_manager.run_hooks(
                            "PostToolUse",
                            tool_name=tc_name,
                            arguments=tc_args if isinstance(tc_args, dict) else {"raw": tc_args},
                            result=res,
                            session_id=session_id,
                        )
                        for out_item in post.get("outputs") or []:
                            msg_txt = out_item.get("stdout") or out_item.get("stderr")
                            if msg_txt:
                                await emit(
                                    "status",
                                    {
                                        "stage": "hook",
                                        "message": f"Hook [{out_item.get('name', 'PostToolUse')}]: {msg_txt[:160]}",
                                    },
                                )
                        return tc, res, ok_val, dur

                    def _is_parallel_safe(tc: dict[str, Any]) -> bool:
                        spec_item = self.tool_registry.get(tc["name"])
                        if spec_item is None or not spec_item.enabled or not spec_item.read_only:
                            return False
                        if self.tool_registry.needs_approval(tc["name"], ctx):
                            return False
                        return True

                    # Partition parsed_calls into contiguous parallel-safe batches vs sequential calls.
                    batches: list[tuple[bool, list[dict[str, Any]]]] = []
                    for tc in parsed_calls:
                        p_safe = _is_parallel_safe(tc)
                        if p_safe and batches and batches[-1][0]:
                            batches[-1][1].append(tc)
                        else:
                            batches.append((p_safe, [tc]))

                    for is_par_batch, batch in batches:
                        if run_state.cancel_event.is_set():
                            stopped = True
                            break

                        if is_par_batch and len(batch) >= 2:
                            await emit(
                                "status",
                                {
                                    "stage": "tool",
                                    "message": f"Running {len(batch)} read-only tools in parallel...",
                                },
                            )
                            for tc in batch:
                                spec = self.tool_registry.get(tc["name"])
                                await emit(
                                    "tool_call",
                                    {
                                        "id": tc["id"],
                                        "name": tc["name"],
                                        "arguments": tc["arguments"],
                                        "category": spec.category if spec else "unknown",
                                        "source": spec.source if spec else "unknown",
                                    },
                                )
                            outcomes = await asyncio.gather(*(_execute_one_tool(tc) for tc in batch))
                        else:
                            outcomes = []
                            for tc in batch:
                                if run_state.cancel_event.is_set():
                                    stopped = True
                                    break
                                current_tool_call_id = tc["id"]
                                spec = self.tool_registry.get(tc["name"])
                                await emit(
                                    "status",
                                    {"stage": "tool", "message": f"Running tool: {tc['name']}"},
                                )
                                await emit(
                                    "tool_call",
                                    {
                                        "id": tc["id"],
                                        "name": tc["name"],
                                        "arguments": tc["arguments"],
                                        "category": spec.category if spec else "unknown",
                                        "source": spec.source if spec else "unknown",
                                    },
                                )
                                outcomes.append(await _execute_one_tool(tc))

                        for tc, result, ok, duration_ms in outcomes:
                            tc_id = tc["id"]
                            tc_name = tc["name"]
                            tc_args = tc["arguments"]
                            spec = self.tool_registry.get(tc_name)
                            tc_category = spec.category if spec else "unknown"
                            tc_source = spec.source if spec else "unknown"

                            if (
                                isinstance(result, dict)
                                and ok
                                and tc_name in ("generate_image", "edit_image")
                                and result.get("path")
                                and not any(img.get("path") == result.get("path") for img in turn_images)
                            ):
                                img_record = {
                                    "id": uuid.uuid4().hex[:10],
                                    "path": result.get("path"),
                                    "url": result.get("url") or raw_file_url(str(result.get("path"))),
                                    "prompt": tc_args.get("prompt", ""),
                                    "width": result.get("width", 1024),
                                    "height": result.get("height", 1024),
                                    "seed": result.get("seed"),
                                    "mode": "edit" if tc_name == "edit_image" else "generate",
                                }
                                turn_images.append(img_record)
                                await emit("image", img_record)

                            record = {
                                "id": tc_id,
                                "name": tc_name,
                                "arguments": tc_args,
                                "category": tc_category,
                                "source": tc_source,
                                "result": result,
                                "ok": ok,
                                "duration_ms": duration_ms,
                            }
                            turn_tool_records.append(record)

                            await emit(
                                "tool_result",
                                {
                                    "id": tc_id,
                                    "name": tc_name,
                                    "result": result,
                                    "ok": ok,
                                    "duration_ms": duration_ms,
                                },
                            )

                            serialized = json.dumps(result, ensure_ascii=False, default=str)
                            if len(serialized) > MAX_TOOL_RESULT_CHARS:
                                serialized = serialized[:MAX_TOOL_RESULT_CHARS] + "... [truncated]"
                            llm_messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc_id,
                                    "name": tc_name,
                                    "content": serialized,
                                }
                            )

                    if stopped:
                        break
                    if step + 1 == eff_max_steps:
                        hit_step_limit = True
                        await emit(
                            "status",
                            {
                                "stage": "step_limit",
                                "step": eff_max_steps,
                                "message": f"Reached max agent steps ({eff_max_steps}). Send 'continue' to keep going or raise Max agent steps.",
                            },
                        )

                final_content = "".join(full_content_parts).strip()
                final_thinking = "".join(full_thinking_parts).strip()
                elapsed_s = round(max(0.01, time.monotonic() - turn_start_ts), 2)
                approx_out_tokens = max(1, len(final_content) // 4) if final_content else 0
                reason = "step_limit" if hit_step_limit else ("stopped" if stopped else "complete")
                final_est_tokens = estimate_request_tokens(llm_messages, openai_tools)
                turn_meta = {
                    "elapsed_s": elapsed_s,
                    "tokens_per_sec": round(approx_out_tokens / elapsed_s, 1) if approx_out_tokens else 0.0,
                    "estimated_tokens": final_est_tokens,
                    "ctx_size": await self._get_active_ctx_size(),
                    "reason": reason,
                    "harness_mode": eff_mode,
                }

                cp_summary = None
                if checkpoint_collector:
                    cp_summary = self.checkpoint_manager.commit_turn_checkpoint(
                        session_id=session_id,
                        message_id="",
                        label=message.strip().splitlines()[0][:80] or "Agent turn",
                        raw_changes=checkpoint_collector,
                    )
                cp_id = cp_summary["id"] if cp_summary else ""

                saved_msg = self.memory_store.add_message(
                    session_id,
                    "assistant",
                    final_content,
                    thinking=final_thinking,
                    tool_calls=turn_tool_records,
                    images=turn_images,
                    checkpoint_id=cp_id,
                    meta=turn_meta,
                )

                if cp_summary:
                    cp_summary["message_id"] = saved_msg["id"]
                    await emit("checkpoint", cp_summary)

                try:
                    await self.hook_manager.run_hooks(
                        "Stop",
                        result={"reason": reason, "message_id": saved_msg["id"]},
                        session_id=session_id,
                    )
                except Exception:
                    pass

                await emit(
                    "done",
                    {
                        "session_id": session_id,
                        "message_id": saved_msg["id"],
                        "content": final_content,
                        "thinking": final_thinking,
                        "tool_calls": turn_tool_records,
                        "images": turn_images,
                        "stopped": stopped,
                        "reason": reason,
                        "checkpoint_id": cp_id,
                        "meta": turn_meta,
                    },
                )
            except asyncio.CancelledError:
                partial = "".join(full_content_parts).strip()
                partial_think = "".join(full_thinking_parts).strip()
                saved_msg = self.memory_store.add_message(
                    session_id,
                    "assistant",
                    partial,
                    thinking=partial_think,
                    tool_calls=turn_tool_records,
                    images=turn_images,
                )
                await emit(
                    "done",
                    {
                        "session_id": session_id,
                        "message_id": saved_msg["id"],
                        "content": partial,
                        "thinking": partial_think,
                        "tool_calls": turn_tool_records,
                        "images": turn_images,
                        "stopped": True,
                    },
                )
            except ColabBridgeError as exc:
                await emit("error", {"message": str(exc), "status_code": exc.status_code})
            except Exception as exc:
                await emit("error", {"message": f"Agent error: {exc}"})
            finally:
                if self._active_runs.get(session_id) is run_state:
                    self._active_runs.pop(session_id, None)
                await queue.put(None)

        run_state.task = asyncio.create_task(_run_loop())

        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            if run_state.task is not None and not run_state.task.done():
                run_state.cancel_event.set()
                run_state.task.cancel()
                try:
                    await run_state.task
                except BaseException:
                    pass
            if self._active_runs.get(session_id) is run_state:
                self._active_runs.pop(session_id, None)

    async def run_read_only_subagent(
        self,
        role: str,
        task: str,
        workspace_root: Any = None,
    ) -> dict[str, Any]:
        """Run a lightweight, isolated read-only subagent loop with fresh context."""
        ws_root = workspace_root or self.workspace_manager.root
        read_tools = self.tool_registry.openai_tools(
            read_only_only=True,
            exclude_names={"delegate_subagent", "update_plan"},
        )
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    f"You are an isolated read-only subagent ({role}). "
                    "Investigate the task thoroughly using your read-only tools and return a concise, "
                    "factual summary with exact file paths and findings."
                ),
            },
            {"role": "user", "content": task},
        ]
        ctx = ToolContext(
            workspace_root=ws_root,
            memory_store=self.memory_store,
            colab_client=self.colab_client,
            browser_manager=self.browser_manager,
            skill_manager=self.skill_manager,
            harness_mode="ask",
        )
        used_tools: list[str] = []
        final_text = ""
        steps_used = 0

        for step in range(10):
            steps_used = step + 1
            step_parts: list[str] = []
            tc_acc: dict[int, dict[str, str]] = {}
            splitter = _QwenStreamTagSplitter()
            async for chunk in self.colab_client.stream_chat_completions(
                messages,
                tools=read_tools or None,
                temperature=0.3,
                max_tokens=2048,
                enable_thinking=False,
            ):
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                if c:
                    for ev_kind, ev_text in splitter.feed(c):
                        if ev_kind == "token":
                            step_parts.append(ev_text)
                for item in delta.get("tool_calls") or []:
                    if not isinstance(item, dict):
                        continue
                    idx = int(item.get("index", 0))
                    slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if item.get("id"):
                        slot["id"] = str(item["id"])
                    fn = item.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments") is not None:
                        slot["arguments"] += str(fn["arguments"])
            for ev_kind, ev_text in splitter.flush():
                if ev_kind == "token":
                    step_parts.append(ev_text)

            step_text = "".join(step_parts)
            calls: list[dict[str, Any]] = []
            if tc_acc:
                for idx in sorted(tc_acc):
                    slot = tc_acc[idx]
                    if slot["name"].strip():
                        calls.append(
                            {
                                "id": slot["id"] or f"sub_{uuid.uuid4().hex[:8]}",
                                "name": slot["name"].strip(),
                                "arguments": _safe_json_loads(slot["arguments"]),
                            }
                        )
            elif splitter.parsed_tool_calls:
                calls = list(splitter.parsed_tool_calls)

            if not calls:
                final_text = step_text.strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": step_text or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                            },
                        }
                        for tc in calls
                    ],
                }
            )
            for tc in calls:
                used_tools.append(tc["name"])
                res = await self.tool_registry.execute(tc["name"], tc["arguments"], ctx, skip_approval=True)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["name"],
                        "content": json.dumps(res, ensure_ascii=False, default=str)[:8000],
                    }
                )
        return {
            "ok": True,
            "role": role,
            "summary": final_text or "Subagent completed without final text.",
            "steps_used": steps_used,
            "tool_calls": used_tools,
        }

    def compact_session_now(self, session_id: str) -> dict[str, Any]:
        """Compact older messages in `session_id` into a single summary message."""
        msgs = self.memory_store.get_messages(session_id)
        if len(msgs) <= 4:
            return {"ok": True, "compacted": False, "message_count": len(msgs)}

        keep_tail = msgs[-4:]
        older = msgs[:-4]
        summary_body = _build_compacted_summary(
            [{"role": m["role"], "content": m.get("content", "")} for m in older],
            max_chars=3600,
        )
        first_keep_id = keep_tail[0]["id"]
        # Rebuild session messages: replace older messages with compact summary + tail
        self.memory_store.truncate_messages_from(session_id, msgs[0]["id"], inclusive=True)
        self.memory_store.add_message(
            session_id,
            "assistant",
            summary_body,
            meta={"compacted": True, "replaced_count": len(older)},
        )
        for m in keep_tail:
            self.memory_store.add_message(
                session_id,
                m["role"],
                m.get("content", ""),
                thinking=m.get("thinking", ""),
                tool_calls=m.get("tool_calls", []),
                tool_results=m.get("tool_results", []),
                attachments=m.get("attachments", []),
                images=m.get("images", []),
                checkpoint_id=m.get("checkpoint_id", ""),
                meta=m.get("meta", {}),
            )
        return {
            "ok": True,
            "compacted": True,
            "replaced_count": len(older),
            "kept_count": len(keep_tail) + 1,
            "first_kept_id": first_keep_id,
        }

    async def extract_memories_from_session(self, session_id: str) -> dict[str, Any]:
        """Use Qwen4 to extract durable facts/preferences from a session into Memory Vault."""
        msgs = self.memory_store.get_messages(session_id, limit=30)
        if not msgs:
            return {"ok": True, "added": 0, "memories": []}
        transcript = "\n".join(
            f"{m['role'].upper()}: {(m.get('content') or '')[:600]}"
            for m in msgs
            if (m.get("content") or "").strip()
        )[-8000:]
        prompt_msgs = [
            {
                "role": "system",
                "content": (
                    "Extract up to 5 durable user preferences, project facts, or architectural decisions "
                    "from the conversation transcript. Reply ONLY with a JSON array of objects: "
                    '[{"content": "...", "category": "preference|project|fact", "tags": ["..."]}].'
                ),
            },
            {"role": "user", "content": transcript},
        ]
        raw_parts: list[str] = []
        async for chunk in self.colab_client.stream_chat_completions(
            prompt_msgs,
            tools=None,
            temperature=0.2,
            max_tokens=1024,
            enable_thinking=False,
        ):
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    raw_parts.append(delta["content"])
        raw = "".join(raw_parts).strip()
        match = re.search(r"\[[\s\S]*\]", raw)
        items = json.loads(match.group(0)) if match else []
        created: list[dict[str, Any]] = []
        if isinstance(items, list):
            for item in items[:6]:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content", "") or "").strip()
                if not content:
                    continue
                mem = self.memory_store.add_memory(
                    content=content,
                    category=str(item.get("category", "project") or "project"),
                    tags=item.get("tags") if isinstance(item.get("tags"), list) else [],
                    pinned=False,
                    source="auto_extract",
                )
                created.append(mem)
        return {"ok": True, "added": len(created), "memories": created}
