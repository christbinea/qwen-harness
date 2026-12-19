"""Saved prompt templates / slash workflows discovered from workspace and built-ins."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from backend.workspace import WorkspaceManager

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")

BUILTIN_WORKFLOWS: list[dict[str, Any]] = [
    {
        "name": "review",
        "description": "Review recent changes or target file for bugs, edge cases, and test coverage.",
        "mode": "plan",
        "content": (
            "Review the current workspace changes (run `git_status` and `git_diff` first, or read `{{arg}}` if specified). "
            "Identify correctness bugs, edge cases, security risks, and missing tests. Report exact file paths and line numbers."
        ),
    },
    {
        "name": "test",
        "description": "Run the project test suite and diagnose or fix any failures.",
        "mode": "agent",
        "content": (
            "Discover the project's test runner (`pytest`, `npm test`, `vitest`, etc.), run tests for `{{arg}}` (or the full suite), "
            "and diagnose any failures with exact outputs."
        ),
    },
    {
        "name": "refactor",
        "description": "Refactor target code cleanly while keeping all tests green.",
        "mode": "agent",
        "content": (
            "Inspect `{{arg}}` thoroughly, plan minimal clean refactors that remove duplication and improve readability, "
            "apply atomic edits, and verify with tests."
        ),
    },
    {
        "name": "explain",
        "description": "Explain how a module, symbol, or flow works from real code.",
        "mode": "ask",
        "content": (
            "Read the relevant files for `{{arg}}` and explain how it works concisely, citing only observed file paths, symbols, and behavior."
        ),
    },
    {
        "name": "build-site",
        "description": "Design and scaffold a bespoke, responsive multi-file site and preview it.",
        "mode": "agent",
        "content": (
            "Build a clean, bespoke web page or app for: {{arg}}. "
            "Avoid generic clichés, verify layout and interactions, and open `/preview/...` when ready."
        ),
    },
    {
        "name": "research",
        "description": "Research a topic across web sources and save durable findings to memory.",
        "mode": "agent",
        "content": (
            "Research `{{arg}}` using `web_search` and `web_fetch` (or Playwright browser if interactive). "
            "Cross-check primary sources, summarize key findings with URLs, and save durable facts to memory."
        ),
    },
]


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, raw.strip()
    lines = text.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw.strip()
    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


class WorkflowManager:
    """Manages built-in and workspace `.harness/workflows/*.md` prompt workflows."""

    def __init__(self, workspace_manager: WorkspaceManager) -> None:
        self.workspace_manager = workspace_manager

    def _workflows_dir(self) -> Path:
        return self.workspace_manager.root / ".harness" / "workflows"

    def list_workflows(self) -> list[dict[str, Any]]:
        by_name: dict[str, dict[str, Any]] = {}
        for item in BUILTIN_WORKFLOWS:
            by_name[item["name"]] = {
                "name": item["name"],
                "description": item["description"],
                "mode": item["mode"],
                "content": item["content"],
                "source": "builtin",
                "editable": False,
            }

        wf_dir = self._workflows_dir()
        if wf_dir.exists() and wf_dir.is_dir():
            for fp in sorted(wf_dir.glob("*.md")):
                try:
                    raw = fp.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                meta, body = _parse_frontmatter(raw)
                slug = (meta.get("name") or fp.stem).strip().lower()
                if not _SLUG_RE.match(slug):
                    continue
                mode = meta.get("mode", "agent").lower()
                if mode not in ("agent", "plan", "ask"):
                    mode = "agent"
                by_name[slug] = {
                    "name": slug,
                    "description": meta.get("description") or (body.splitlines()[0][:80] if body else ""),
                    "mode": mode,
                    "content": body,
                    "source": "workspace",
                    "editable": True,
                }
        return sorted(by_name.values(), key=lambda w: (w["source"] != "workspace", w["name"]))

    def get_workflow(self, name: str) -> dict[str, Any] | None:
        slug = (name or "").strip().lower()
        for wf in self.list_workflows():
            if wf["name"] == slug:
                return wf
        return None

    def create_workflow(
        self,
        name: str,
        description: str,
        content: str,
        mode: str = "agent",
    ) -> dict[str, Any]:
        slug = (name or "").strip().lower()
        if not _SLUG_RE.match(slug):
            raise ValueError("Workflow name must match ^[a-z0-9][a-z0-9_-]{0,47}$")
        eff_mode = (mode or "agent").strip().lower()
        if eff_mode not in ("agent", "plan", "ask"):
            eff_mode = "agent"
        body = (content or "").strip()
        if not body:
            raise ValueError("Workflow prompt content cannot be empty")
        wf_dir = self._workflows_dir()
        wf_dir.mkdir(parents=True, exist_ok=True)
        fp = wf_dir / f"{slug}.md"
        safe_desc = (description or "").replace("\n", " ").strip()
        md = f"---\nname: {slug}\ndescription: {safe_desc}\nmode: {eff_mode}\n---\n\n{body}\n"
        fp.write_text(md, encoding="utf-8")
        return {
            "name": slug,
            "description": safe_desc,
            "mode": eff_mode,
            "content": body,
            "source": "workspace",
            "editable": True,
        }

    def delete_workflow(self, name: str) -> bool:
        slug = (name or "").strip().lower()
        fp = self._workflows_dir() / f"{slug}.md"
        if fp.exists() and fp.is_file():
            fp.unlink()
            return True
        return False

    def render_workflow(self, name: str, arg: str = "") -> tuple[str, str] | None:
        wf = self.get_workflow(name)
        if wf is None:
            return None
        template = str(wf["content"])
        clean_arg = (arg or "").strip()
        if "{{arg}}" in template:
            rendered = template.replace("{{arg}}", clean_arg or "the current workspace")
        elif clean_arg:
            rendered = f"{template}\n\nTarget / Context: {clean_arg}"
        else:
            rendered = template
        return rendered, str(wf.get("mode") or "agent")
