"""Isolated RPG Story Chat Engine (menu: "???").

Features:
- Pure uncensored storytelling chat with zero Harness coding/shell/file/MCP tools (`tools=None`).
- Completely isolated RPG Codex memory (characters, inventory, location, quest, lore)
  stored separately from the main Harness Memory Vault.
- Optional hidden `<rpg_state>...</rpg_state>` auto-tracking parsed & stripped during streaming.
- 3-layer character-consistent per-bubble illustration:
  1. Verbatim visual appearance DNA per character.
  2. Qwen-Image-2.1 Omni multi-reference portrait conditioning (`images_b64`).
  3. Optional Qwen4-35B Visual Scene Director + campaign master art style lock.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any

from backend.agent import DEFAULT_LLM_CTX_SIZE, estimate_request_tokens
from backend.colab_client import ColabBridgeError, ColabClient
from backend.config import ConfigManager
from backend.memory import MemoryStore
from backend.workspace import PathTraversalError, WorkspaceManager

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1152, 640),
    "3:4": (768, 1024),
    "4:3": (1024, 768),
}

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_STATE_OPEN = "<rpg_state>"
_STATE_CLOSE = "</rpg_state>"
_STATE_BLOCK_RE = re.compile(r"<rpg_state>\s*(.*?)\s*</rpg_state>", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL | re.IGNORECASE)


def _strip_hidden_blocks(text: str) -> str:
    cleaned = _STATE_BLOCK_RE.sub("", text or "")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    return cleaned.strip()


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    candidate = (raw or "").strip()
    if not candidate:
        return None
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate).strip()
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(candidate[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _partial_tag_suffix_len(buffer: str, tag: str) -> int:
    """Return length of longest suffix of `buffer` matching a prefix of `tag`."""
    lower_buf = buffer.lower()
    lower_tag = tag.lower()
    max_check = min(len(lower_buf), len(lower_tag) - 1)
    for length in range(max_check, 0, -1):
        if lower_buf.endswith(lower_tag[:length]):
            return length
    return 0


class RpgEngine:
    """Pure story chat, isolated RPG Codex tracker, and consistent bubble illustrator."""

    def __init__(
        self,
        config_manager: ConfigManager,
        memory_store: MemoryStore,
        workspace_manager: WorkspaceManager,
        colab_client: ColabClient,
    ) -> None:
        self._config_manager = config_manager
        self._memory = memory_store
        self._workspace = workspace_manager
        self._colab = colab_client
        self._stop_events: dict[str, asyncio.Event] = {}

    def stop_session(self, session_id: str) -> bool:
        ev = self._stop_events.get(session_id)
        if ev is not None:
            ev.set()
            return True
        return False

    # ------------------------------------------------------------------
    # Codex Formatting & Auto-Tracking
    # ------------------------------------------------------------------

    def _build_codex_prompt_block(self, entries: list[dict[str, Any]]) -> str:
        if not entries:
            return ""
        grouped: dict[str, list[dict[str, Any]]] = {
            "character": [],
            "inventory": [],
            "location": [],
            "quest": [],
            "lore": [],
        }
        for e in entries:
            cat = str(e.get("category") or "lore").lower()
            grouped.setdefault(cat, []).append(e)

        labels = [
            ("character", "CHARACTERS"),
            ("inventory", "INVENTORY"),
            ("location", "LOCATIONS"),
            ("quest", "QUESTS"),
            ("lore", "LORE"),
        ]
        sections: list[str] = []
        for cat, heading in labels:
            items = grouped.get(cat) or []
            if not items:
                continue
            lines = [f"[{heading}]"]
            for it in items:
                parts = [f"- {it['name']}"]
                if it.get("summary"):
                    parts.append(f": {it['summary']}")
                if it.get("appearance"):
                    parts.append(f" | Visual: {it['appearance']}")
                attrs = it.get("attributes") or {}
                if isinstance(attrs, dict) and attrs:
                    attr_bits = [f"{k}={v}" for k, v in attrs.items() if v is not None and v != ""]
                    if attr_bits:
                        parts.append(f" | ({', '.join(attr_bits)})")
                lines.append("".join(parts))
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def _build_rpg_system_prompt(self, session_id: str) -> str:
        settings = self._memory.get_rpg_settings(session_id)
        entries = self._memory.list_rpg_codex(session_id=session_id, include_global=True)
        parts = [
            "You are the Game Master and storyteller for an interactive RPG chronicle.",
            "Write vivid, grounded, atmospheric narrative prose with sharp sensory details, natural dialogue, and strong continuity.",
            "Respect player agency—never hijack the player's own decisions or skip past meaningful choices.",
            "This is pure creative fiction & conversation mode. Do NOT invoke tools, code blocks for execution, shell commands, or mention software harnesses.",
        ]
        premise = str(settings.get("premise") or "").strip()
        if premise:
            parts.append(f"\n=== CAMPAIGN PREMISE ===\n{premise}")

        codex_block = self._build_codex_prompt_block(entries)
        if codex_block:
            parts.append(f"\n=== STORY CODEX (CANON MEMORY) ===\n{codex_block}")

        if settings.get("auto_track_memory", True):
            parts.append(
                "\n=== HIDDEN STATE TRACKER ===\n"
                "At the VERY END of your reply, ONLY when a character, inventory item, location, quest, or lore fact "
                "is newly introduced or meaningfully changed, append a single hidden block like:\n"
                '<rpg_state>{"upsert":[{"category":"character","name":"Name","summary":"role/status",'
                '"appearance":"concise visual traits for portrait consistency","attributes":{"hp":"10/10"}}],'
                '"remove":[{"category":"inventory","name":"Consumed Item"}]}</rpg_state>\n'
                "Valid categories: character, inventory, location, quest, lore. "
                "For inventory items, include attributes like qty and equipped when relevant. "
                "For characters, keep appearance concrete (hair, eyes, face, scars, clothing, build). "
                "Never mention `<rpg_state>` in the story prose itself."
            )
        return "\n".join(parts)

    def _apply_state_payload(self, session_id: str, payload: dict[str, Any]) -> int:
        changed = 0
        upserts = payload.get("upsert")
        if isinstance(upserts, list):
            for item in upserts:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name:
                    continue
                category = str(item.get("category") or "character").strip().lower()
                if category not in MemoryStore.RPG_CODEX_CATEGORIES:
                    category = "lore"
                summary = item.get("summary")
                appearance = item.get("appearance")
                attrs = item.get("attributes") if isinstance(item.get("attributes"), dict) else None
                try:
                    self._memory.upsert_rpg_codex_by_name(
                        session_id=session_id,
                        category=category,
                        name=name,
                        summary=str(summary) if summary is not None else None,
                        appearance=str(appearance) if appearance is not None else None,
                        attributes=attrs,
                    )
                    changed += 1
                except ValueError:
                    continue

        removes = payload.get("remove")
        if isinstance(removes, list):
            for item in removes:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                category = str(item.get("category") or "inventory").strip().lower()
                if name and self._memory.delete_rpg_codex_by_name(session_id, category, name):
                    changed += 1
        return changed

    # ------------------------------------------------------------------
    # Pure Streaming RPG Story Turn (tools=None)
    # ------------------------------------------------------------------

    async def stream_rpg_turn(
        self,
        session_id: str,
        user_message: str,
        *,
        enable_thinking: bool | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        session = self._memory.get_session(session_id, include_messages=False)
        if session is None:
            yield ("error", {"message": f"Session '{session_id}' not found."})
            return

        stop_event = asyncio.Event()
        self._stop_events[session_id] = stop_event
        t0 = time.perf_counter()

        try:
            clean_user = (user_message or "").strip()
            user_msg = self._memory.add_message(session_id, "user", clean_user)
            yield ("message_saved", {"user_message_id": user_msg["id"]})

            # Auto-title new story chronicles from the opening turn.
            if session.get("title") in ("New story", "New Session", "New thread", "???", ""):
                short_title = re.sub(r"\s+", " ", clean_user)[:48].strip()
                if short_title:
                    self._memory.update_session(session_id, title=short_title)

            cfg = self._config_manager.get()
            eff_temp = float(temperature if temperature is not None else max(cfg.temperature, 0.78))
            eff_max_tokens = int(max_tokens if max_tokens is not None else min(max(cfg.max_tokens, 512), 4096))
            eff_thinking = bool(enable_thinking if enable_thinking is not None else cfg.enable_thinking)

            sys_prompt = self._build_rpg_system_prompt(session_id)
            history = self._memory.get_messages(session_id)

            # Fit history inside context budget while keeping the RPG Codex intact.
            ctx_budget = DEFAULT_LLM_CTX_SIZE
            try:
                status = await self._colab.get_gpu_status()
                raw_ctx = status.get("llm_ctx_size") if isinstance(status, dict) else None
                if isinstance(raw_ctx, int) and raw_ctx >= 2048:
                    ctx_budget = raw_ctx
            except Exception:
                pass

            llm_history: list[dict[str, Any]] = []
            for m in history:
                role = m.get("role")
                if role not in ("user", "assistant"):
                    continue
                content = str(m.get("content") or "")
                if not content.strip():
                    continue
                llm_history.append({"role": role, "content": content})

            max_prompt_tokens = max(2048, ctx_budget - eff_max_tokens - 256)
            while len(llm_history) > 2:
                est = estimate_request_tokens([{"role": "system", "content": sys_prompt}, *llm_history], tools=None)
                if est <= max_prompt_tokens:
                    break
                llm_history.pop(0)

            llm_messages = [{"role": "system", "content": sys_prompt}, *llm_history]
            est_tokens = estimate_request_tokens(llm_messages, tools=None)
            yield (
                "context_usage",
                {
                    "estimated_tokens": est_tokens,
                    "ctx_size": ctx_budget,
                    "percent": round(min(100.0, (est_tokens / max(1, ctx_budget)) * 100.0), 1),
                },
            )
            yield ("status", {"message": "Weaving scene..."})

            raw_buffer = ""
            visible_parts: list[str] = []
            thinking_parts: list[str] = []
            state_blocks: list[str] = []
            mode = "normal"  # "normal" | "think" | "state"
            stopped = False

            def _drain(force: bool = False) -> list[tuple[str, dict[str, Any]]]:
                nonlocal raw_buffer, mode
                events: list[tuple[str, dict[str, Any]]] = []
                while raw_buffer:
                    if mode == "normal":
                        lower = raw_buffer.lower()
                        idx_think = lower.find(_THINK_OPEN)
                        idx_state = lower.find(_STATE_OPEN)
                        candidates = [(i, kind) for i, kind in ((idx_think, "think"), (idx_state, "state")) if i >= 0]
                        if candidates:
                            cut, target_mode = min(candidates, key=lambda pair: pair[0])
                            if cut > 0:
                                chunk_text = raw_buffer[:cut]
                                visible_parts.append(chunk_text)
                                events.append(("token", {"delta": chunk_text}))
                            tag_len = len(_THINK_OPEN) if target_mode == "think" else len(_STATE_OPEN)
                            raw_buffer = raw_buffer[cut + tag_len :]
                            mode = target_mode
                            continue
                        hold = 0
                        if not force:
                            hold = max(
                                _partial_tag_suffix_len(raw_buffer, _THINK_OPEN),
                                _partial_tag_suffix_len(raw_buffer, _STATE_OPEN),
                            )
                        emit_len = len(raw_buffer) - hold
                        if emit_len > 0:
                            chunk_text = raw_buffer[:emit_len]
                            visible_parts.append(chunk_text)
                            events.append(("token", {"delta": chunk_text}))
                            raw_buffer = raw_buffer[emit_len:]
                        break

                    if mode == "think":
                        lower = raw_buffer.lower()
                        close_idx = lower.find(_THINK_CLOSE)
                        if close_idx >= 0:
                            piece = raw_buffer[:close_idx]
                            if piece:
                                thinking_parts.append(piece)
                                events.append(("thinking", {"delta": piece}))
                            raw_buffer = raw_buffer[close_idx + len(_THINK_CLOSE) :]
                            mode = "normal"
                            continue
                        hold = 0 if force else _partial_tag_suffix_len(raw_buffer, _THINK_CLOSE)
                        emit_len = len(raw_buffer) - hold
                        if emit_len > 0:
                            piece = raw_buffer[:emit_len]
                            thinking_parts.append(piece)
                            events.append(("thinking", {"delta": piece}))
                            raw_buffer = raw_buffer[emit_len:]
                        break

                    if mode == "state":
                        lower = raw_buffer.lower()
                        close_idx = lower.find(_STATE_CLOSE)
                        if close_idx >= 0:
                            state_blocks.append(raw_buffer[:close_idx])
                            raw_buffer = raw_buffer[close_idx + len(_STATE_CLOSE) :]
                            mode = "normal"
                            continue
                        if force:
                            state_blocks.append(raw_buffer)
                            raw_buffer = ""
                        break
                return events

            async for chunk in self._colab.stream_chat_completions(
                llm_messages,
                tools=None,
                temperature=eff_temp,
                max_tokens=eff_max_tokens,
                enable_thinking=eff_thinking,
            ):
                if stop_event.is_set():
                    stopped = True
                    break
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                reasoning = delta.get("reasoning_content")
                if reasoning:
                    thinking_parts.append(str(reasoning))
                    yield ("thinking", {"delta": str(reasoning)})
                content_delta = delta.get("content")
                if content_delta:
                    raw_buffer += str(content_delta)
                    for ev in _drain(force=False):
                        yield ev

            for ev in _drain(force=True):
                yield ev

            visible_content = "".join(visible_parts).strip()
            thinking_text = "".join(thinking_parts).strip()
            elapsed_s = round(time.perf_counter() - t0, 2)

            # Parse & apply any hidden <rpg_state> updates into isolated rpg_codex.
            changed_count = 0
            for raw_state in state_blocks:
                parsed_state = _parse_json_object(raw_state)
                if parsed_state:
                    changed_count += self._apply_state_payload(session_id, parsed_state)

            if changed_count > 0:
                updated_entries = self._memory.list_rpg_codex(session_id=session_id, include_global=True)
                yield ("rpg_memory_update", {"entries": updated_entries, "changed": changed_count})

            meta = {
                "elapsed_s": elapsed_s,
                "estimated_tokens": est_tokens,
                "ctx_size": ctx_budget,
                "reason": "stopped" if stopped else "stop",
                "mode": "rpg",
                "codex_updates": changed_count,
            }
            saved_asst = self._memory.add_message(
                session_id,
                "assistant",
                visible_content,
                thinking=thinking_text,
                meta=meta,
            )
            yield (
                "done",
                {
                    "message_id": saved_asst["id"],
                    "user_message_id": user_msg["id"],
                    "content": visible_content,
                    "thinking": thinking_text,
                    "meta": meta,
                },
            )
        except ColabBridgeError as exc:
            yield ("error", {"message": str(exc)})
        except Exception as exc:
            yield ("error", {"message": f"RPG chat failed: {exc}"})
        finally:
            self._stop_events.pop(session_id, None)

    # ------------------------------------------------------------------
    # Manual Codex Extraction
    # ------------------------------------------------------------------

    async def extract_codex_from_session(self, session_id: str) -> dict[str, Any]:
        session = self._memory.get_session(session_id, include_messages=True)
        if session is None:
            raise ValueError(f"Session '{session_id}' not found")
        messages = [m for m in session.get("messages", []) if m.get("role") in ("user", "assistant")][-16:]
        if not messages:
            return {
                "ok": True,
                "added_or_updated": 0,
                "entries": self._memory.list_rpg_codex(session_id=session_id, include_global=True),
            }

        existing = self._memory.list_rpg_codex(session_id=session_id, include_global=True)
        transcript = "\n\n".join(
            f"{'PLAYER' if m['role'] == 'user' else 'GM'}: {m.get('content', '')[:1200]}"
            for m in messages
        )
        existing_block = self._build_codex_prompt_block(existing) or "(empty)"
        sys_msg = (
            "You extract structured RPG story memory into JSON ONLY (no markdown, no prose).\n"
            'Return: {"upsert":[{"category":"character|inventory|location|quest|lore",'
            '"name":"...","summary":"...","appearance":"concrete visual traits (hair, eyes, face, scars, clothing)",'
            '"attributes":{}}],"remove":[]}\n'
            "Focus on enduring characters (with vivid visual appearance for image consistency), "
            "inventory items (include qty and equipped), locations, active quests, and lore."
        )
        user_msg = f"Existing Codex:\n{existing_block}\n\nRecent Chronicle:\n{transcript}"
        parts: list[str] = []
        async for chunk in self._colab.stream_chat_completions(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            tools=None,
            temperature=0.25,
            max_tokens=900,
            enable_thinking=False,
        ):
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    parts.append(str(delta["content"]))

        parsed = _parse_json_object("".join(parts))
        changed = self._apply_state_payload(session_id, parsed) if parsed else 0
        return {
            "ok": True,
            "added_or_updated": changed,
            "entries": self._memory.list_rpg_codex(session_id=session_id, include_global=True),
        }

    # ------------------------------------------------------------------
    # Character-Consistent Per-Bubble Illustration
    # ------------------------------------------------------------------

    @staticmethod
    def _select_characters_for_scene(
        all_chars: list[dict[str, Any]],
        context_text: str,
        explicit_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if explicit_ids:
            id_set = set(explicit_ids)
            return [c for c in all_chars if c["id"] in id_set][:3]
        lower_ctx = context_text.lower()
        matched: list[dict[str, Any]] = []
        for ch in all_chars:
            full_name = str(ch.get("name") or "").strip().lower()
            if not full_name:
                continue
            first_word = full_name.split()[0]
            if full_name in lower_ctx or (len(first_word) >= 3 and re.search(rf"\b{re.escape(first_word)}\b", lower_ctx)):
                matched.append(ch)
        if not matched:
            matched = [c for c in all_chars if c.get("pinned")][:2]
        return matched[:3]

    def _build_fallback_scene_prompt(
        self,
        *,
        bubble_text: str,
        characters: list[dict[str, Any]],
        location: dict[str, Any] | None,
        inventory: list[dict[str, Any]],
        art_style: str,
        custom_prompt: str,
        has_refs: bool,
    ) -> str:
        bits: list[str] = []
        if art_style:
            bits.append(art_style.strip())
        if has_refs:
            ref_labels = [f"Reference image {i + 1} is {c['name']}" for i, c in enumerate(characters[:2]) if c.get("reference_image_path")]
            if ref_labels:
                bits.append("Maintain exact character face, hair, and outfit likeness: " + "; ".join(ref_labels))
        for ch in characters:
            vis = str(ch.get("appearance") or ch.get("summary") or "").strip()
            if vis:
                bits.append(f"{ch['name']} ({vis})")
        if location:
            loc_desc = str(location.get("appearance") or location.get("summary") or "").strip()
            bits.append(f"Setting: {location['name']}" + (f", {loc_desc}" if loc_desc else ""))
        if inventory:
            item_names = [str(it.get("name") or "").strip() for it in inventory if it.get("name")]
            if item_names:
                bits.append("Notable items: " + ", ".join(item_names[:4]))
        if custom_prompt:
            bits.append(custom_prompt.strip())
        scene_excerpt = re.sub(r"\s+", " ", _strip_hidden_blocks(bubble_text))[:280].strip()
        if scene_excerpt:
            bits.append(f"Scene moment: {scene_excerpt}")
        return ". ".join(b.rstrip(".") for b in bits if b.strip())

    async def illustrate_bubble(
        self,
        session_id: str,
        message_id: str,
        *,
        custom_prompt: str = "",
        character_ids: list[str] | None = None,
        use_reference_images: bool = True,
        aspect_ratio: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int = 4,
        turbo: bool = True,
        seed: int | None = None,
        art_style_override: str | None = None,
        use_llm_director: str = "auto",
    ) -> dict[str, Any]:
        target_msg = self._memory.get_message(session_id, message_id)
        if target_msg is None:
            raise ValueError(f"Message '{message_id}' not found in session '{session_id}'")

        all_msgs = self._memory.get_messages(session_id)
        target_idx = next((i for i, m in enumerate(all_msgs) if m["id"] == message_id), -1)
        prior_msgs = all_msgs[max(0, target_idx - 3) : target_idx] if target_idx > 0 else []
        bubble_text = str(target_msg.get("content") or "")
        recent_context = "\n".join(str(m.get("content") or "") for m in prior_msgs[-1:]) + "\n" + bubble_text

        settings = self._memory.get_rpg_settings(session_id)
        codex = self._memory.list_rpg_codex(session_id=session_id, include_global=True)
        all_chars = [e for e in codex if e.get("category") == "character"]
        all_locs = [e for e in codex if e.get("category") == "location"]
        all_items = [e for e in codex if e.get("category") == "inventory"]

        selected_chars = self._select_characters_for_scene(all_chars, recent_context, character_ids)
        active_loc = next((l for l in all_locs if l.get("pinned")), all_locs[0] if all_locs else None)
        equipped_or_mentioned = [
            it
            for it in all_items
            if (it.get("attributes") or {}).get("equipped")
            or str(it.get("name") or "").lower() in recent_context.lower()
        ][:4]

        art_style = (art_style_override or settings.get("art_style") or MemoryStore.DEFAULT_RPG_ART_STYLE).strip()
        neg_prompt = str(settings.get("negative_prompt") or MemoryStore.DEFAULT_RPG_NEGATIVE_PROMPT).strip()
        ratio_key = aspect_ratio or str(settings.get("aspect_ratio") or "1:1")
        default_w, default_h = ASPECT_RATIOS.get(ratio_key, (1024, 1024))
        eff_w = int(width or default_w)
        eff_h = int(height or default_h)
        eff_seed = seed if seed is not None else settings.get("seed_base")

        # Load up to 2 canonical reference portraits for Omni multi-reference consistency.
        ref_images_b64: list[str] = []
        ref_paths: list[str] = []
        ref_char_names: list[str] = []
        if use_reference_images and settings.get("image_consistency_mode", "omni") != "prompt":
            for ch in selected_chars:
                ref_path = str(ch.get("reference_image_path") or "").strip()
                if not ref_path:
                    continue
                try:
                    raw_bytes, _, _ = self._workspace.read_bytes(ref_path)
                    ref_images_b64.append(base64.b64encode(raw_bytes).decode("ascii"))
                    ref_paths.append(ref_path)
                    ref_char_names.append(str(ch.get("name") or ""))
                except (PathTraversalError, FileNotFoundError, IsADirectoryError, OSError):
                    continue
                if len(ref_images_b64) >= 2:
                    break

        clean_custom = (custom_prompt or "").strip()
        if clean_custom.lower().startswith("raw:"):
            final_prompt = clean_custom[4:].strip()
        else:
            final_prompt = ""
            should_run_director = False
            if use_llm_director == "always":
                should_run_director = True
            elif use_llm_director == "auto":
                try:
                    st = await self._colab.get_gpu_status()
                    # Avoid swapping VRAM to LLM just for prompting when GPU is already locked in image-only mode.
                    should_run_director = bool(st.get("connected") and (st.get("llm_ready") or st.get("active_mode") != "image"))
                except Exception:
                    should_run_director = False

            if should_run_director:
                char_dna_lines = [
                    f"- {c['name']}: {c.get('appearance') or c.get('summary') or 'distinct recurring character'}"
                    for c in selected_chars
                ]
                ref_note = ""
                if ref_char_names:
                    mapping = ", ".join(f"Reference image {i + 1} = {name}" for i, name in enumerate(ref_char_names))
                    ref_note = f"\nReference portraits attached: {mapping}. Preserve exact facial likeness, hairstyle, and clothing."
                loc_line = f"{active_loc['name']} — {active_loc.get('appearance') or active_loc.get('summary') or ''}" if active_loc else "Infer from the scene"
                inv_line = ", ".join(f"{it['name']}" for it in equipped_or_mentioned) or "None specified"

                director_sys = (
                    "You are a Visual Scene Director writing a single rich image prompt for Qwen-Image-2.1. "
                    "Focus on composition, framing, camera angle, lighting, atmosphere, and action directly depicting the target story beat. "
                    "Keep every character's exact visual appearance unchanged (hair, eyes, face, scars, clothing). "
                    "Keep it under 110 words. Return ONLY the final image prompt, nothing else."
                )
                director_user = (
                    f"Target story beat:\n{_strip_hidden_blocks(bubble_text)[:1200]}\n\n"
                    f"Characters in scene (keep visual DNA verbatim):\n{chr(10).join(char_dna_lines) or 'None specified'}"
                    f"{ref_note}\n"
                    f"Active setting: {loc_line}\n"
                    f"Props / inventory: {inv_line}\n"
                    f"Art style lock: {art_style}\n"
                    + (f"Extra direction: {clean_custom}\n" if clean_custom else "")
                )
                try:
                    parts: list[str] = []
                    async for chunk in self._colab.stream_chat_completions(
                        [{"role": "system", "content": director_sys}, {"role": "user", "content": director_user}],
                        tools=None,
                        temperature=0.45,
                        max_tokens=220,
                        enable_thinking=False,
                    ):
                        choices = chunk.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            if delta.get("content"):
                                parts.append(str(delta["content"]))
                    final_prompt = "".join(parts).strip()
                except Exception:
                    final_prompt = ""

            if not final_prompt:
                final_prompt = self._build_fallback_scene_prompt(
                    bubble_text=bubble_text,
                    characters=selected_chars,
                    location=active_loc,
                    inventory=equipped_or_mentioned,
                    art_style=art_style,
                    custom_prompt=clean_custom,
                    has_refs=bool(ref_images_b64),
                )
            else:
                if art_style and art_style.lower()[:24] not in final_prompt.lower():
                    final_prompt = f"{final_prompt}. {art_style}"
                if ref_char_names and "reference image" not in final_prompt.lower():
                    mapping = ", ".join(f"Reference image {i + 1} is {name}" for i, name in enumerate(ref_char_names))
                    final_prompt = f"{mapping}, maintain exact facial likeness and outfit. {final_prompt}"

        if ref_images_b64:
            res = await self._colab.edit_image(
                prompt=final_prompt,
                images_b64=ref_images_b64,
                negative_prompt=neg_prompt,
                width=eff_w,
                height=eff_h,
                steps=int(steps),
                turbo=bool(turbo),
                seed=int(eff_seed) if eff_seed is not None else None,
            )
            consistency_mode = "omni"
        else:
            res = await self._colab.generate_image(
                prompt=final_prompt,
                negative_prompt=neg_prompt,
                width=eff_w,
                height=eff_h,
                steps=int(steps),
                turbo=bool(turbo),
                seed=int(eff_seed) if eff_seed is not None else None,
            )
            consistency_mode = "prompt"

        img_bytes = base64.b64decode(res["b64_json"])
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short = uuid.uuid4().hex[:6]
        record = self._workspace.save_generated_image(
            img_bytes,
            prompt=final_prompt,
            negative_prompt=neg_prompt,
            mode="rpg_scene",
            source_path=ref_paths[0] if ref_paths else None,
            width=res.get("width", eff_w),
            height=res.get("height", eff_h),
            steps=int(steps),
            turbo=bool(turbo),
            seed=res.get("seed", eff_seed),
            elapsed_s=res.get("elapsed_s"),
            filename=f"rpg_{session_id[:6]}_{message_id[:6]}_{stamp}_{short}.png",
        )
        record.update(
            {
                "session_id": session_id,
                "message_id": message_id,
                "character_ids": [c["id"] for c in selected_chars],
                "character_names": [c["name"] for c in selected_chars],
                "reference_images": ref_paths,
                "consistency_mode": consistency_mode,
            }
        )
        updated_msg = self._memory.append_message_image(session_id, message_id, record)
        return {"image": record, "message": updated_msg}

    async def generate_character_portrait(
        self,
        entry_id: str,
        *,
        custom_prompt: str = "",
        seed: int | None = None,
        steps: int = 4,
        turbo: bool = True,
    ) -> dict[str, Any]:
        entry = self._memory.get_rpg_codex_entry(entry_id)
        if entry is None:
            raise ValueError(f"Codex entry '{entry_id}' not found")
        session_id = str(entry.get("session_id") or "")
        settings = (
            self._memory.get_rpg_settings(session_id)
            if session_id
            else {
                "art_style": MemoryStore.DEFAULT_RPG_ART_STYLE,
                "negative_prompt": MemoryStore.DEFAULT_RPG_NEGATIVE_PROMPT,
            }
        )
        art_style = str(settings.get("art_style") or MemoryStore.DEFAULT_RPG_ART_STYLE).strip()
        neg_prompt = str(settings.get("negative_prompt") or MemoryStore.DEFAULT_RPG_NEGATIVE_PROMPT).strip()
        visual_dna = str(entry.get("appearance") or entry.get("summary") or entry["name"]).strip()
        prompt_parts = [
            f"Canonical character portrait of {entry['name']}",
            visual_dna,
            "head and shoulders three-quarter portrait, neutral dark matte studio backdrop, even rim light, clear facial features, looking slightly off-camera",
            art_style,
        ]
        if custom_prompt.strip():
            prompt_parts.append(custom_prompt.strip())
        prompt = ". ".join(p.rstrip(".") for p in prompt_parts if p)

        res = await self._colab.generate_image(
            prompt=prompt,
            negative_prompt=neg_prompt,
            width=768,
            height=1024,
            steps=int(steps),
            turbo=bool(turbo),
            seed=int(seed) if seed is not None else None,
        )
        img_bytes = base64.b64decode(res["b64_json"])
        short = uuid.uuid4().hex[:6]
        record = self._workspace.save_generated_image(
            img_bytes,
            prompt=prompt,
            negative_prompt=neg_prompt,
            mode="rpg_portrait",
            width=res.get("width", 768),
            height=res.get("height", 1024),
            steps=int(steps),
            turbo=bool(turbo),
            seed=res.get("seed", seed),
            elapsed_s=res.get("elapsed_s"),
            filename=f"rpg_char_{entry_id[:8]}_{short}.png",
        )
        updated_entry = self._memory.update_rpg_codex_entry(
            entry_id,
            reference_image_path=record["path"],
        )
        return {"entry": updated_entry, "image": record}
