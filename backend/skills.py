"""Workspace rules (AGENTS.md / QWEN.md) and reusable SKILL.md skill loader."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.workspace import WorkspaceManager

MAX_RULES_CHARS = 16000
EXTERNAL_TASTE_SKILL = Path(
    r"C:\Users\cbpas\.gemini\antigravity\scratch\taste-skill\skills\taste-skill\SKILL.md"
)


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    text = raw.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}, raw
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta_block = parts[1]
    body = parts[2].lstrip("\r\n")
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, body


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-")
    return cleaned or "custom-skill"


class SkillManager:
    """Discovers and manages SKILL.md skills and workspace instruction files."""

    def __init__(self, project_skills_dir: Path, workspace_manager: WorkspaceManager) -> None:
        self.project_skills_dir = Path(project_skills_dir)
        self.project_skills_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_manager = workspace_manager

    def _skill_roots(self) -> list[tuple[str, Path, bool]]:
        ws_skills = self.workspace_manager.root / ".harness" / "skills"
        roots: list[tuple[str, Path, bool]] = [
            ("workspace", ws_skills, True),
            ("builtin", self.project_skills_dir, True),
        ]
        return roots

    def list_skills(self) -> list[dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}

        for source, root, editable in self._skill_roots():
            if not root.exists() or not root.is_dir():
                continue
            for skill_md in sorted(root.rglob("SKILL.md")):
                try:
                    raw = skill_md.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                meta, body = _parse_frontmatter(raw)
                name = meta.get("name") or skill_md.parent.name
                desc = meta.get("description") or (
                    body.splitlines()[0].lstrip("# ").strip() if body.strip() else "Reusable skill"
                )
                key = name.lower()
                if key not in found:
                    found[key] = {
                        "name": name,
                        "description": desc[:260],
                        "path": str(skill_md),
                        "source": source,
                        "editable": editable,
                    }

        if EXTERNAL_TASTE_SKILL.exists():
            try:
                raw = EXTERNAL_TASTE_SKILL.read_text(encoding="utf-8", errors="replace")
                meta, body = _parse_frontmatter(raw)
                name = meta.get("name") or "taste-skill"
                desc = meta.get("description") or "Taste-Skill frontend visual quality rules"
                key = name.lower()
                if key not in found:
                    found[key] = {
                        "name": name,
                        "description": desc[:260],
                        "path": str(EXTERNAL_TASTE_SKILL),
                        "source": "external",
                        "editable": False,
                    }
            except OSError:
                pass

        return sorted(found.values(), key=lambda s: s["name"].lower())

    def get_skill(self, name: str) -> dict[str, Any] | None:
        target = (name or "").strip().lower()
        if not target:
            return None
        for item in self.list_skills():
            if item["name"].lower() == target:
                content = Path(item["path"]).read_text(encoding="utf-8", errors="replace")
                return {**item, "content": content}
        return None

    def create_skill(self, name: str, description: str, content: str) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValueError("Skill name is required")
        slug = _slugify(clean_name)
        skill_dir = self.workspace_manager.root / ".harness" / "skills" / slug
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_file = skill_dir / "SKILL.md"
        body = content.strip()
        if not body.lstrip().startswith("---"):
            full_text = (
                f"---\n"
                f"name: {slug}\n"
                f"description: {(description or clean_name).strip()}\n"
                f"---\n\n{body}\n"
            )
        else:
            full_text = body + "\n"
        skill_file.write_text(full_text, encoding="utf-8")
        return {
            "name": slug,
            "description": (description or clean_name).strip(),
            "path": str(skill_file),
            "source": "workspace",
            "editable": True,
        }

    def delete_skill(self, name: str) -> bool:
        item = self.get_skill(name)
        if not item or not item.get("editable"):
            return False
        skill_file = Path(item["path"])
        if skill_file.exists():
            skill_file.unlink()
            try:
                if skill_file.parent.is_dir() and not any(skill_file.parent.iterdir()):
                    skill_file.parent.rmdir()
            except OSError:
                pass
            return True
        return False

    def install_from_git(self, repo_url: str) -> dict[str, Any]:
        url = (repo_url or "").strip()
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("Only https:// git repository URLs are supported.")
        repo_name = _slugify(Path(parsed.path).stem or "skill-pack")
        dest = self.project_skills_dir / repo_name
        if dest.exists():
            proc = subprocess.run(
                ["git", "-C", str(dest), "pull", "--ff-only"],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
        else:
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", url, str(dest)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or "git clone failed").strip()[:400])
        return {
            "ok": True,
            "repo": repo_name,
            "path": str(dest),
            "skills": self.list_skills(),
        }

    # ------------------------------------------------------------------
    # Workspace Rules (AGENTS.md / QWEN.md / CLAUDE.md / .harness/rules)
    # ------------------------------------------------------------------

    def load_workspace_rules(self) -> list[dict[str, str]]:
        root = self.workspace_manager.root
        candidates: list[Path] = [
            root / "AGENTS.md",
            root / "QWEN.md",
            root / "CLAUDE.md",
        ]
        rules_dir = root / ".harness" / "rules"
        if rules_dir.exists() and rules_dir.is_dir():
            candidates.extend(sorted(rules_dir.glob("*.md")))

        loaded: list[dict[str, str]] = []
        total_chars = 0
        for p in candidates:
            if not p.exists() or not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not text:
                continue
            remaining = MAX_RULES_CHARS - total_chars
            if remaining <= 0:
                break
            if len(text) > remaining:
                text = text[:remaining] + "\n...[truncated]"
            rel = p.relative_to(root).as_posix()
            loaded.append({"path": rel, "content": text})
            total_chars += len(text)
        return loaded

    def get_primary_rules_file(self) -> dict[str, Any]:
        path = self.workspace_manager.root / "AGENTS.md"
        exists = path.exists() and path.is_file()
        content = path.read_text(encoding="utf-8", errors="replace") if exists else ""
        return {
            "path": "AGENTS.md",
            "exists": exists,
            "content": content,
            "loaded_rules": self.load_workspace_rules(),
        }

    def save_primary_rules_file(self, content: str) -> dict[str, Any]:
        path = self.workspace_manager.root / "AGENTS.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content or "", encoding="utf-8")
        return self.get_primary_rules_file()
