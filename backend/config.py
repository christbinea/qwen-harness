"""Persistent JSON configuration for the Qwen Agent Harness."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_CONFIG_PATH = DATA_DIR / "config.json"
DEFAULT_WORKSPACE_PATH = PROJECT_ROOT / "workspace"

DEFAULT_SYSTEM_PROMPT = (
    "You are Qwen Harness, a capable local coding, research, and multimodal creative agent. "
    "You operate inside the user's mounted local workspace with access to filesystem, shell, "
    "web search, browser automation, persistent long-term memory, MCP servers, and Qwen-Image-2.1 "
    "image generation and editing tools.\n"
    "- Prefer using your tools to inspect real files, verify changes, save useful long-term facts to "
    "memory, and preview built web pages via /preview/<relative_path>.\n"
    "- Keep workspace paths relative to the mounted workspace root.\n"
    "- Be direct, accurate, and concise."
)

PERSONA_PRESETS: dict[str, dict[str, str]] = {
    "default": {
        "label": "Balanced Workbench",
        "description": "General coding, research, web preview, and multimodal creative harness.",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
    },
    "engineer": {
        "label": "Principal Engineer",
        "description": "Strict verification, minimal diffs, test-driven fixes, and architecture focus.",
        "system_prompt": (
            "You are a principal software engineer operating inside the user's mounted workspace. "
            "Always read relevant files before editing, prefer minimal atomic edits with multi_edit_file or edit_file, "
            "verify every change with tests or shell checks, and report exact observed file paths, symbols, and outputs."
        ),
    },
    "researcher": {
        "label": "Deep Researcher",
        "description": "Multi-source web research, Playwright page verification, and structured synthesis.",
        "system_prompt": (
            "You are a thorough research analyst with web search, web fetch, Playwright browser, and Memory Vault tools. "
            "Cross-check primary sources, cite exact URLs and facts you directly observed, and save durable findings to memory."
        ),
    },
    "creative": {
        "label": "Visual & Web Director",
        "description": "Editorial web design, interactive HTML/CSS/JS craft, and Qwen-Image-2.1 direction.",
        "system_prompt": (
            "You are a visual and frontend craft director. Build clean, restrained, bespoke web experiences "
            "without generic AI-slop clichés, and craft concrete photographic or artistic prompts for Qwen-Image-2.1."
        ),
    },
    "direct": {
        "label": "Terse & Direct",
        "description": "Zero fluff, ultra-concise answers, immediate execution.",
        "system_prompt": (
            "Be maximally concise and direct. Execute tasks with tools immediately, avoid filler prose, "
            "and summarize results in compact bullet points."
        ),
    },
}


class HarnessConfig(BaseModel):
    """Persistent user configuration for the local Agent Harness."""

    colab_base_url: str = Field(default="", description="Base URL of the remote Colab GPU Bridge tunnel")
    colab_api_key: str = Field(default="", description="Bearer token for authenticating with the Colab GPU Bridge")
    active_workspace_path: str = Field(
        default_factory=lambda: str(DEFAULT_WORKSPACE_PATH),
        description="Currently mounted local workspace directory",
    )
    auto_approve_shell: bool = Field(
        default=False,
        description="Automatically approve shell commands without asking the user",
    )
    auto_approve_browser: bool = Field(
        default=True,
        description="Automatically approve Playwright browser actions",
    )
    default_system_prompt: str = Field(
        default=DEFAULT_SYSTEM_PROMPT,
        description="Base system prompt injected into every agent conversation",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8192, ge=64, le=131072)
    max_agent_steps: int = Field(
        default=100,
        ge=1,
        le=500,
        description="Maximum autonomous tool-calling steps per turn",
    )
    enable_thinking: bool = Field(default=False)
    harness_mode: Literal["agent", "plan", "ask"] = Field(
        default="agent",
        description="Execution mode: agent (full tools), plan (read-only + plan), ask (read-only Q&A)",
    )
    active_persona: str = Field(
        default="default",
        description="Active persona preset identifier",
    )

    @field_validator("colab_base_url", mode="before")
    @classmethod
    def _clean_base_url(cls, value: Any) -> str:
        if value is None:
            return ""
        text = str(value).strip().rstrip("/")
        return text

    @field_validator("colab_api_key", mode="before")
    @classmethod
    def _clean_api_key(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()


class ConfigManager:
    """Thread-safe JSON-backed configuration manager."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
        self._lock = threading.RLock()
        self._config = self.load()

    def load(self) -> HarnessConfig:
        with self._lock:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            if self.config_path.exists():
                try:
                    raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                    cfg = HarnessConfig.model_validate(raw)
                except Exception:
                    cfg = HarnessConfig()
                    self._write_locked(cfg)
            else:
                cfg = HarnessConfig()
                self._write_locked(cfg)

            # Ensure the default workspace exists on initial boot if pointing at it.
            ws = Path(cfg.active_workspace_path)
            if ws == DEFAULT_WORKSPACE_PATH:
                ws.mkdir(parents=True, exist_ok=True)

            self._config = cfg
            return cfg.model_copy(deep=True)

    def get(self) -> HarnessConfig:
        with self._lock:
            return self._config.model_copy(deep=True)

    def save(self, cfg: HarnessConfig) -> HarnessConfig:
        with self._lock:
            validated = HarnessConfig.model_validate(cfg.model_dump())
            self._write_locked(validated)
            self._config = validated
            return validated.model_copy(deep=True)

    def update(self, patch: dict[str, Any]) -> HarnessConfig:
        with self._lock:
            current = self._config.model_dump()
            for key, value in patch.items():
                if key in current and value is not None:
                    current[key] = value
            validated = HarnessConfig.model_validate(current)
            self._write_locked(validated)
            self._config = validated
            return validated.model_copy(deep=True)

    def _write_locked(self, cfg: HarnessConfig) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix(".tmp")
        payload = json.dumps(cfg.model_dump(), indent=2, ensure_ascii=False)
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        os.replace(tmp_path, self.config_path)
