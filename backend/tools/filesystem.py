"""Workspace-confined filesystem tools and static website scaffolding."""

from __future__ import annotations

import asyncio
import difflib
import html
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .registry import ToolContext, ToolRegistry, ToolSpec

MAX_READ_LINES = 1000
MAX_READ_CHARS = 48_000
MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
SKIP_SEARCH_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)


def resolve_workspace_path(
    workspace_root: Path,
    rel_path: str = ".",
    *,
    allow_root: bool = True,
) -> Path:
    """Resolve `rel_path` strictly inside `workspace_root`, rejecting traversal/escapes."""
    root = Path(workspace_root).resolve()
    raw = "." if rel_path is None else str(rel_path).strip()
    if "\x00" in raw:
        raise ValueError("Path contains illegal null byte.")
    if not raw or raw == ".":
        target = root
    else:
        # Reject UNC network paths and drive-relative Windows paths like "C:foo"
        if raw.startswith("\\\\") or raw.startswith("//"):
            raise ValueError("UNC/network paths are not allowed outside workspace.")
        if len(raw) >= 2 and raw[1] == ":" and not Path(raw).is_absolute():
            raise ValueError("Drive-relative paths are not allowed.")

        candidate_path = Path(raw)
        if candidate_path.is_absolute():
            target = candidate_path.resolve()
        else:
            target = (root / candidate_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError(
            f"Path traversal rejected: {rel_path!r} resolves outside workspace root."
        )
    if not allow_root and target == root:
        raise ValueError("Operation cannot target the workspace root directory itself.")
    return target


def to_rel_posix(workspace_root: Path, target: Path) -> str:
    """Return a clean POSIX path relative to `workspace_root` ('.' for root)."""
    root = Path(workspace_root).resolve()
    rel = target.resolve().relative_to(root)
    return "." if str(rel) == "." else rel.as_posix()


def _is_binary_bytes(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    # Check high ratio of non-text control bytes
    text_chars = bytearray({7, 8, 9, 10, 12, 13, 27} | set(range(0x20, 0x100)))
    non_text = sample.translate(None, text_chars)
    return (len(non_text) / len(sample)) > 0.30


def _iso_mtime(stat_result: os.stat_result) -> str:
    return datetime.fromtimestamp(stat_result.st_mtime, tz=timezone.utc).isoformat()


def _record_change(
    ctx: ToolContext,
    rel_path: str,
    action: str,
    existed: bool,
    before_bytes: bytes | None,
    after_bytes: bytes | None,
    diff: str = "",
) -> None:
    if ctx.checkpoint_collector is None:
        return
    ctx.checkpoint_collector.append(
        {
            "path": rel_path,
            "action": action,
            "existed": existed,
            "before_bytes": before_bytes,
            "after_bytes": after_bytes,
            "diff": diff,
        }
    )


async def _handle_list_dir(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", ".") or ".")
    max_entries = max(1, min(int(args.get("max_entries", 200)), 1000))

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=True)
        if not target.exists():
            return {"ok": False, "error": f"Directory not found: {path_arg}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {path_arg}"}

        entries: list[dict[str, Any]] = []
        for child in target.iterdir():
            try:
                st = child.stat()
                is_dir = child.is_dir()
                entries.append(
                    {
                        "name": child.name,
                        "path": to_rel_posix(ctx.workspace_root, child),
                        "type": "dir" if is_dir else "file",
                        "size": 0 if is_dir else st.st_size,
                        "modified": _iso_mtime(st),
                    }
                )
            except OSError:
                continue

        entries.sort(key=lambda item: (0 if item["type"] == "dir" else 1, item["name"].lower()))
        truncated = len(entries) > max_entries
        entries = entries[:max_entries]
        return {
            "ok": True,
            "path": to_rel_posix(ctx.workspace_root, target),
            "entries": entries,
            "count": len(entries),
            "truncated": truncated,
        }

    return await asyncio.to_thread(_run)


async def _handle_read_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", "") or "").strip()
    if not path_arg:
        return {"ok": False, "error": "Missing required argument: path"}
    start_line = max(1, int(args.get("start_line", 1) or 1))
    end_line = int(args.get("end_line", start_line + 249) or (start_line + 249))
    if end_line < start_line:
        end_line = start_line
    end_line = min(end_line, start_line + MAX_READ_LINES - 1)

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=False)
        if not target.exists():
            return {"ok": False, "error": f"File not found: {path_arg}"}
        if not target.is_file():
            return {"ok": False, "error": f"Path is not a file: {path_arg}"}

        with target.open("rb") as fh:
            sample = fh.read(4096)
        if _is_binary_bytes(sample):
            return {
                "ok": False,
                "error": f"File '{path_arg}' appears to be binary and cannot be read as text.",
            }

        raw_text = target.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()
        total_lines = len(lines)

        if total_lines == 0:
            return {
                "ok": True,
                "path": to_rel_posix(ctx.workspace_root, target),
                "start_line": 1,
                "end_line": 0,
                "total_lines": 0,
                "truncated": False,
                "content": "",
            }

        actual_start = min(start_line, total_lines)
        actual_end = min(end_line, total_lines)
        selected = lines[actual_start - 1 : actual_end]
        content = "\n".join(selected)
        truncated = actual_end < total_lines

        if len(content) > MAX_READ_CHARS:
            content = content[:MAX_READ_CHARS] + "\n...[truncated at 48KB]"
            truncated = True

        return {
            "ok": True,
            "path": to_rel_posix(ctx.workspace_root, target),
            "start_line": actual_start,
            "end_line": actual_end,
            "total_lines": total_lines,
            "truncated": truncated,
            "content": content,
        }

    return await asyncio.to_thread(_run)


async def _handle_write_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", "") or "").strip()
    if not path_arg:
        return {"ok": False, "error": "Missing required argument: path"}
    if "content" not in args:
        return {"ok": False, "error": "Missing required argument: content"}
    content = str(args["content"])

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=False)
        if target.exists() and target.is_dir():
            return {"ok": False, "error": f"Cannot overwrite directory with a file: {path_arg}"}
        existed = target.exists() and target.is_file()
        before_bytes = target.read_bytes() if existed else None
        target.parent.mkdir(parents=True, exist_ok=True)
        encoded = content.encode("utf-8")
        target.write_bytes(encoded)
        rel = to_rel_posix(ctx.workspace_root, target)
        _record_change(
            ctx,
            rel,
            "modified" if existed else "created",
            existed,
            before_bytes,
            encoded,
        )
        return {
            "ok": True,
            "path": rel,
            "bytes_written": len(encoded),
            "preview_url": f"/preview/{rel}",
        }

    return await asyncio.to_thread(_run)


async def _handle_edit_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", "") or "").strip()
    target_text = args.get("target")
    replacement = args.get("replacement")
    replace_all = bool(args.get("replace_all", False))

    if not path_arg:
        return {"ok": False, "error": "Missing required argument: path"}
    if not isinstance(target_text, str) or not target_text:
        return {"ok": False, "error": "Argument 'target' must be a non-empty string."}
    if not isinstance(replacement, str):
        return {"ok": False, "error": "Argument 'replacement' must be a string."}

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=False)
        if not target.exists():
            return {"ok": False, "error": f"File not found: {path_arg}"}
        if not target.is_file():
            return {"ok": False, "error": f"Path is not a file: {path_arg}"}

        with target.open("rb") as fh:
            sample = fh.read(4096)
        if _is_binary_bytes(sample):
            return {"ok": False, "error": f"Cannot edit binary file: {path_arg}"}

        original_bytes = target.read_bytes()
        original = original_bytes.decode("utf-8", errors="replace")
        count = original.count(target_text)
        if count == 0:
            return {
                "ok": False,
                "error": "Target text was not found in file. Verify exact text and whitespace.",
            }
        if count > 1 and not replace_all:
            return {
                "ok": False,
                "error": (
                    f"Target text matched {count} occurrences. Provide more surrounding "
                    "context or pass replace_all=true."
                ),
            }

        updated = (
            original.replace(target_text, replacement)
            if replace_all
            else original.replace(target_text, replacement, 1)
        )
        updated_bytes = updated.encode("utf-8")
        target.write_bytes(updated_bytes)

        rel = to_rel_posix(ctx.workspace_root, target)
        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        diff_str = "\n".join(diff_lines)
        if len(diff_str) > 4000:
            diff_str = diff_str[:4000] + "\n...[diff truncated]"

        _record_change(ctx, rel, "modified", True, original_bytes, updated_bytes, diff_str)

        return {
            "ok": True,
            "path": rel,
            "replacements": count if replace_all else 1,
            "diff": diff_str,
        }

    return await asyncio.to_thread(_run)


async def _handle_search_files(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    query = str(args.get("query", "") or "")
    if not query:
        return {"ok": False, "error": "Missing required argument: query"}
    path_arg = str(args.get("path", ".") or ".")
    case_sensitive = bool(args.get("case_sensitive", False))
    is_regex = bool(args.get("is_regex", False))
    max_results = max(1, min(int(args.get("max_results", 50) or 50), 200))

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=True)
        if not target.exists():
            return {"ok": False, "error": f"Path not found: {path_arg}"}

        flags = 0 if case_sensitive else re.IGNORECASE
        pattern: re.Pattern[str] | None = None
        if is_regex:
            try:
                pattern = re.compile(query, flags)
            except re.error as exc:
                return {"ok": False, "error": f"Invalid regex pattern: {exc}"}
        needle = query if case_sensitive else query.lower()

        matches: list[dict[str, Any]] = []
        truncated = False

        def _scan_file(file_path: Path) -> None:
            nonlocal truncated
            if truncated:
                return
            try:
                if file_path.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    return
                with file_path.open("rb") as fh:
                    sample = fh.read(2048)
                if _is_binary_bytes(sample):
                    return
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return

            rel_file = to_rel_posix(ctx.workspace_root, file_path)
            for idx, line in enumerate(text.splitlines(), start=1):
                matched = (
                    bool(pattern.search(line))
                    if pattern is not None
                    else (needle in (line if case_sensitive else line.lower()))
                )
                if matched:
                    matches.append(
                        {
                            "path": rel_file,
                            "line": idx,
                            "text": line[:300],
                        }
                    )
                    if len(matches) >= max_results:
                        truncated = True
                        return

        if target.is_file():
            _scan_file(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d not in SKIP_SEARCH_DIRS
                    and not (Path(dirpath).name == ".harness" and d in {"browser", "images"})
                )
                for fname in sorted(filenames):
                    _scan_file(Path(dirpath) / fname)
                    if truncated:
                        break
                if truncated:
                    break

        return {
            "ok": True,
            "query": query,
            "path": to_rel_posix(ctx.workspace_root, target),
            "matches": matches,
            "total_matches": len(matches),
            "truncated": truncated,
        }

    return await asyncio.to_thread(_run)


async def _handle_delete_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", "") or "").strip()
    if not path_arg:
        return {"ok": False, "error": "Missing required argument: path"}
    recursive = bool(args.get("recursive", False))

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=False)
        if not target.exists() and not target.is_symlink():
            return {"ok": False, "error": f"Path not found: {path_arg}"}

        rel = to_rel_posix(ctx.workspace_root, target)
        if target.is_dir() and not target.is_symlink():
            has_children = any(target.iterdir())
            if has_children and not recursive:
                return {
                    "ok": False,
                    "error": f"Directory '{rel}' is not empty. Pass recursive=true to delete it.",
                }
            if has_children:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            before_bytes = target.read_bytes() if target.is_file() else None
            target.unlink()
            _record_change(ctx, rel, "deleted", True, before_bytes, None)

        return {"ok": True, "path": rel, "deleted": True}

    return await asyncio.to_thread(_run)


async def _handle_create_website_scaffold(
    args: dict[str, Any], ctx: ToolContext
) -> dict[str, Any]:
    folder = str(args.get("folder", "site") or "site").strip()
    title = str(args.get("title", "My Site") or "My Site").strip()
    description = str(args.get("description", "") or "").strip()

    safe_title = html.escape(title)
    safe_desc = html.escape(
        description or "A focused, craft-built static site ready to customize and preview live."
    )

    index_html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>{safe_title}</title>
    <link rel="stylesheet" href="./styles.css" />
  </head>
  <body>
    <header class="site-header">
      <div class="container header-inner">
        <a class="brand" href="#top">{safe_title}</a>
        <nav class="nav" aria-label="Primary">
          <a href="#overview">Overview</a>
          <a href="#details">Details</a>
          <a href="#notes">Notes</a>
        </nav>
      </div>
    </header>

    <main id="top" class="container">
      <section id="overview" class="hero">
        <p class="eyebrow">Workspace Preview</p>
        <h1>{safe_title}</h1>
        <p class="lead">{safe_desc}</p>
        <div class="actions">
          <button id="accent-btn" class="btn-primary" type="button">Inspect state</button>
          <span id="status-readout" class="status-note" role="status" aria-live="polite">
            Ready
          </span>
        </div>
      </section>

      <section id="details" class="grid" aria-label="Highlights">
        <article class="panel">
          <h2>Structured markup</h2>
          <p>Semantic HTML5 layout wired directly to local CSS and JavaScript modules.</p>
        </article>
        <article class="panel">
          <h2>Live iteration</h2>
          <p>Edit any file in this folder and refresh the preview drawer to see updates immediately.</p>
        </article>
        <article class="panel">
          <h2>Zero build step</h2>
          <p>Served straight from the workspace with no bundler overhead required.</p>
        </article>
      </section>

      <section id="notes" class="notes-block">
        <h2>Project files</h2>
        <ul>
          <li><code>index.html</code> — Document structure and semantic sections</li>
          <li><code>styles.css</code> — Typography scale, palette tokens, and responsive grid</li>
          <li><code>app.js</code> — Lightweight interactive behavior</li>
        </ul>
      </section>
    </main>

    <footer class="site-footer">
      <div class="container footer-inner">
        <span>{safe_title}</span>
        <span id="clock"></span>
      </div>
    </footer>

    <script src="./app.js" defer></script>
  </body>
</html>
"""

    styles_css = """:root {
  --bg: #f8f7f4;
  --surface: #ffffff;
  --ink: #18181b;
  --muted: #52525b;
  --border: #e4e2dc;
  --accent: #1d4ed8;
  --accent-hover: #1e40af;
  --radius: 6px;
}

* {
  box-sizing: border-box;
}

html,
body {
  margin: 0;
  padding: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  line-height: 1.6;
  -webkit-font-smoothing: antialiased;
}

.container {
  width: min(960px, 100% - 2.5rem);
  margin: 0 auto;
}

.site-header {
  border-bottom: 1px solid var(--border);
  background: var(--surface);
}

.header-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  min-height: 56px;
  gap: 1rem;
}

.brand {
  color: var(--ink);
  text-decoration: none;
  font-weight: 600;
  letter-spacing: -0.02em;
}

.nav {
  display: flex;
  gap: 1.25rem;
}

.nav a {
  color: var(--muted);
  text-decoration: none;
  font-size: 0.92rem;
}

.nav a:hover {
  color: var(--ink);
}

.hero {
  padding: 4rem 0 2.5rem;
  border-bottom: 1px solid var(--border);
}

.eyebrow {
  margin: 0 0 0.75rem;
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
}

.hero h1 {
  margin: 0 0 1rem;
  font-size: clamp(2rem, 4vw, 3rem);
  line-height: 1.12;
  letter-spacing: -0.03em;
}

.lead {
  margin: 0 0 1.75rem;
  max-width: 60ch;
  color: var(--muted);
  font-size: 1.05rem;
}

.actions {
  display: flex;
  align-items: center;
  gap: 1rem;
  flex-wrap: wrap;
}

.btn-primary {
  appearance: none;
  border: 1px solid var(--accent);
  background: var(--accent);
  color: #ffffff;
  font: inherit;
  font-size: 0.92rem;
  font-weight: 500;
  padding: 0.55rem 1.05rem;
  border-radius: var(--radius);
  cursor: pointer;
}

.btn-primary:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}

.status-note {
  font-size: 0.88rem;
  color: var(--muted);
}

.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 1rem;
  padding: 2.25rem 0;
}

.panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.25rem;
}

.panel h2 {
  margin: 0 0 0.5rem;
  font-size: 1rem;
  letter-spacing: -0.01em;
}

.panel p {
  margin: 0;
  color: var(--muted);
  font-size: 0.92rem;
}

.notes-block {
  padding: 0.5rem 0 3rem;
}

.notes-block h2 {
  margin: 0 0 0.75rem;
  font-size: 1.05rem;
}

.notes-block ul {
  margin: 0;
  padding-left: 1.25rem;
  color: var(--muted);
}

.notes-block li {
  margin-bottom: 0.35rem;
}

code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.88em;
  color: var(--ink);
}

.site-footer {
  border-top: 1px solid var(--border);
  padding: 1.25rem 0;
  color: var(--muted);
  font-size: 0.85rem;
}

.footer-inner {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
}
"""

    app_js = """document.addEventListener("DOMContentLoaded", () => {
  const button = document.getElementById("accent-btn");
  const readout = document.getElementById("status-readout");
  const clock = document.getElementById("clock");

  let checks = 0;
  if (button && readout) {
    button.addEventListener("click", () => {
      checks += 1;
      readout.textContent = `Interactive check #${checks} at ${new Date().toLocaleTimeString()}`;
    });
  }

  if (clock) {
    clock.textContent = `Loaded ${new Date().toLocaleDateString()}`;
  }
});
"""

    def _run() -> dict[str, Any]:
        target_dir = resolve_workspace_path(ctx.workspace_root, folder, allow_root=True)
        if target_dir.exists() and not target_dir.is_dir():
            return {"ok": False, "error": f"Target folder path is an existing file: {folder}"}

        target_dir.mkdir(parents=True, exist_ok=True)
        files_to_write = {
            "index.html": index_html,
            "styles.css": styles_css,
            "app.js": app_js,
        }
        created: list[str] = []
        for filename, body in files_to_write.items():
            file_path = target_dir / filename
            existed = file_path.exists() and file_path.is_file()
            before_bytes = file_path.read_bytes() if existed else None
            encoded = body.encode("utf-8")
            file_path.write_bytes(encoded)
            rel_file = to_rel_posix(ctx.workspace_root, file_path)
            _record_change(
                ctx,
                rel_file,
                "modified" if existed else "created",
                existed,
                before_bytes,
                encoded,
            )
            created.append(rel_file)

        rel_folder = to_rel_posix(ctx.workspace_root, target_dir)
        entry_file = "index.html" if rel_folder == "." else f"{rel_folder}/index.html"
        return {
            "ok": True,
            "folder": rel_folder,
            "files": created,
            "entry_file": entry_file,
            "preview_url": f"/preview/{entry_file}",
        }

    return await asyncio.to_thread(_run)


async def _handle_glob_files(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    pattern = str(args.get("pattern", "") or "").strip()
    if not pattern:
        return {"ok": False, "error": "Missing required argument: pattern"}
    path_arg = str(args.get("path", ".") or ".")
    max_results = max(1, min(int(args.get("max_results", 200) or 200), 1000))

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=True)
        if not target.exists() or not target.is_dir():
            return {"ok": False, "error": f"Directory not found: {path_arg}"}

        matches: list[str] = []
        truncated = False
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d not in SKIP_SEARCH_DIRS
                and not (Path(dirpath).name == ".harness" and d in {"browser", "images"})
            )
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                rel = to_rel_posix(ctx.workspace_root, fp)
                rel_from_base = fp.relative_to(target).as_posix()
                if fp.match(pattern) or Path(rel_from_base).match(pattern):
                    matches.append(rel)
                    if len(matches) >= max_results:
                        truncated = True
                        break
            if truncated:
                break

        return {
            "ok": True,
            "pattern": pattern,
            "path": to_rel_posix(ctx.workspace_root, target),
            "matches": matches,
            "count": len(matches),
            "truncated": truncated,
        }

    return await asyncio.to_thread(_run)


async def _handle_multi_edit_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    path_arg = str(args.get("path", "") or "").strip()
    edits = args.get("edits")
    if not path_arg:
        return {"ok": False, "error": "Missing required argument: path"}
    if not isinstance(edits, list) or not edits:
        return {"ok": False, "error": "Argument 'edits' must be a non-empty list of {target, replacement}."}

    def _run() -> dict[str, Any]:
        target = resolve_workspace_path(ctx.workspace_root, path_arg, allow_root=False)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {path_arg}"}

        with target.open("rb") as fh:
            if _is_binary_bytes(fh.read(4096)):
                return {"ok": False, "error": f"Cannot edit binary file: {path_arg}"}

        original_bytes = target.read_bytes()
        original = original_bytes.decode("utf-8", errors="replace")

        located: list[tuple[int, int, str]] = []
        for idx, item in enumerate(edits):
            if not isinstance(item, dict):
                return {"ok": False, "error": f"Edit #{idx + 1} must be an object."}
            t_str = item.get("target")
            r_str = item.get("replacement")
            if not isinstance(t_str, str) or not t_str:
                return {"ok": False, "error": f"Edit #{idx + 1} 'target' must be a non-empty string."}
            if not isinstance(r_str, str):
                return {"ok": False, "error": f"Edit #{idx + 1} 'replacement' must be a string."}
            count = original.count(t_str)
            if count == 0:
                return {"ok": False, "error": f"Edit #{idx + 1} target not found in file."}
            if count > 1:
                return {"ok": False, "error": f"Edit #{idx + 1} target matched {count} times; provide more context."}
            start = original.index(t_str)
            located.append((start, start + len(t_str), r_str))

        located.sort(key=lambda x: x[0])
        for i in range(len(located) - 1):
            if located[i][1] > located[i + 1][0]:
                return {"ok": False, "error": "Edits overlap; combine neighboring changes into one edit."}

        parts: list[str] = []
        cursor = 0
        for start, end, repl in located:
            parts.append(original[cursor:start])
            parts.append(repl)
            cursor = end
        parts.append(original[cursor:])
        updated = "".join(parts)

        updated_bytes = updated.encode("utf-8")
        target.write_bytes(updated_bytes)
        rel = to_rel_posix(ctx.workspace_root, target)
        diff_str = "\n".join(
            difflib.unified_diff(
                original.splitlines(),
                updated.splitlines(),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                lineterm="",
                n=2,
            )
        )
        if len(diff_str) > 4000:
            diff_str = diff_str[:4000] + "\n...[diff truncated]"
        _record_change(ctx, rel, "modified", True, original_bytes, updated_bytes, diff_str)
        return {"ok": True, "path": rel, "replacements": len(located), "diff": diff_str}

    return await asyncio.to_thread(_run)


async def _handle_move_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    src_arg = str(args.get("source", "") or "").strip()
    dst_arg = str(args.get("destination", "") or "").strip()
    if not src_arg or not dst_arg:
        return {"ok": False, "error": "Both 'source' and 'destination' are required."}

    def _run() -> dict[str, Any]:
        src = resolve_workspace_path(ctx.workspace_root, src_arg, allow_root=False)
        dst = resolve_workspace_path(ctx.workspace_root, dst_arg, allow_root=False)
        if not src.exists():
            return {"ok": False, "error": f"Source not found: {src_arg}"}
        if dst.exists():
            return {"ok": False, "error": f"Destination already exists: {dst_arg}"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_rel = to_rel_posix(ctx.workspace_root, src)
        dst_rel = to_rel_posix(ctx.workspace_root, dst)
        if src.is_file():
            data = src.read_bytes()
            shutil.move(str(src), str(dst))
            _record_change(ctx, src_rel, "deleted", True, data, None)
            _record_change(ctx, dst_rel, "created", False, None, data)
        else:
            shutil.move(str(src), str(dst))
        return {"ok": True, "source": src_rel, "destination": dst_rel}

    return await asyncio.to_thread(_run)


def register_filesystem_tools(registry: ToolRegistry) -> None:
    """Register all workspace-scoped filesystem tools on `registry`."""
    specs = [
        ToolSpec(
            name="list_dir",
            description="List files and subdirectories inside a directory within the active workspace.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path within workspace (default '.').",
                        "default": ".",
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "Maximum entries to return (default 200).",
                        "default": 200,
                    },
                },
            },
            handler=_handle_list_dir,
            read_only=True,
        ),
        ToolSpec(
            name="read_file",
            description="Read a range of lines from a text file in the active workspace.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within workspace.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based start line (inclusive, default 1).",
                        "default": 1,
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based end line (inclusive, default 250).",
                        "default": 250,
                    },
                },
                "required": ["path"],
            },
            handler=_handle_read_file,
            read_only=True,
        ),
        ToolSpec(
            name="write_file",
            description="Create or overwrite a UTF-8 text file inside the active workspace (creates parent directories).",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within workspace.",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write.",
                    },
                },
                "required": ["path", "content"],
            },
            handler=_handle_write_file,
        ),
        ToolSpec(
            name="edit_file",
            description="Replace an exact substring in an existing workspace text file and return a unified diff.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within workspace.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Exact existing text to locate and replace.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace all occurrences instead of requiring a single unique match.",
                        "default": False,
                    },
                },
                "required": ["path", "target", "replacement"],
            },
            handler=_handle_edit_file,
        ),
        ToolSpec(
            name="search_files",
            description="Search for text or regex matches across files inside the active workspace.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Substring or regex pattern to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative folder or file path to search (default '.').",
                        "default": ".",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive search (default false).",
                        "default": False,
                    },
                    "is_regex": {
                        "type": "boolean",
                        "description": "Treat query as a regular expression (default false).",
                        "default": False,
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum match lines to return (default 50).",
                        "default": 50,
                    },
                },
                "required": ["query"],
            },
            handler=_handle_search_files,
            read_only=True,
        ),
        ToolSpec(
            name="delete_file",
            description="Delete a file (or directory) inside the active workspace.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path of file or directory to delete.",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Allow deleting non-empty directories (default false).",
                        "default": False,
                    },
                },
                "required": ["path"],
            },
            handler=_handle_delete_file,
        ),
        ToolSpec(
            name="create_website_scaffold",
            description=(
                "Bootstrap a clean multi-file static website (index.html, styles.css, app.js) "
                "inside the active workspace and return its /preview/<folder>/index.html URL."
            ),
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "folder": {
                        "type": "string",
                        "description": "Workspace folder to scaffold into (default 'site').",
                        "default": "site",
                    },
                    "title": {
                        "type": "string",
                        "description": "Website title (default 'My Site').",
                        "default": "My Site",
                    },
                    "description": {
                        "type": "string",
                        "description": "Short subtitle/description for the landing page.",
                        "default": "",
                    },
                },
            },
            handler=_handle_create_website_scaffold,
        ),
        ToolSpec(
            name="glob_files",
            description="Find workspace files matching a glob pattern (e.g. '**/*.py', '*.html').",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern to match."},
                    "path": {"type": "string", "description": "Base directory (default '.').", "default": "."},
                    "max_results": {"type": "integer", "description": "Max files to return.", "default": 200},
                },
                "required": ["pattern"],
            },
            handler=_handle_glob_files,
            read_only=True,
        ),
        ToolSpec(
            name="multi_edit_file",
            description="Apply multiple non-overlapping exact edits atomically to a single workspace file.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path within workspace."},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "target": {"type": "string"},
                                "replacement": {"type": "string"},
                            },
                            "required": ["target", "replacement"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
            handler=_handle_multi_edit_file,
        ),
        ToolSpec(
            name="move_file",
            description="Rename or move a file or directory inside the active workspace.",
            category="filesystem",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "Existing relative path."},
                    "destination": {"type": "string", "description": "New relative path."},
                },
                "required": ["source", "destination"],
            },
            handler=_handle_move_file,
        ),
    ]
    for spec in specs:
        registry.register(spec)
