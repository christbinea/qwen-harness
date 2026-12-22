"""Local workspace mounting, path-safe file operations, uploads, and image gallery."""

from __future__ import annotations

import io
import json
import mimetypes
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image

# Ensure common web/code MIME types are registered consistently on Windows.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("text/html", ".html")
mimetypes.add_type("text/markdown", ".md")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("image/svg+xml", ".svg")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/gltf+json", ".gltf")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
SKIP_DIR_NAMES = {".git", "node_modules", "__pycache__", ".venv", ".mypy_cache", ".pytest_cache"}


class PathTraversalError(ValueError):
    """Raised when a requested path attempts to escape the active workspace root."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        return mime
    if path.suffix.lower() in {".ts", ".tsx", ".jsx", ".py", ".ps1", ".toml", ".yaml", ".yml", ".env", ".txt", ".sh"}:
        return "text/plain"
    return "application/octet-stream"


def _is_image_path(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def raw_file_url(rel_path: str) -> str:
    clean = rel_path.replace("\\", "/").lstrip("/")
    return f"/api/files/raw?path={quote(clean, safe='/')}"


class WorkspaceManager:
    """Manages the currently mounted local workspace directory safely."""

    def __init__(self, root_path: Path | str) -> None:
        self._lock = threading.RLock()
        p = Path(os.path.expandvars(os.path.expanduser(str(root_path)))).resolve()
        p.mkdir(parents=True, exist_ok=True)
        self._root = p

    @property
    def root(self) -> Path:
        with self._lock:
            return self._root

    @property
    def images_dir(self) -> Path:
        return self.root / ".harness" / "images"

    @property
    def models3d_dir(self) -> Path:
        return self.root / ".harness" / "models3d"

    @property
    def browser_dir(self) -> Path:
        return self.root / ".harness" / "browser"

    def select_workspace(self, path: str | Path, *, create_if_missing: bool = False) -> dict[str, Any]:
        raw = str(path).strip()
        if not raw:
            raise ValueError("Workspace path cannot be empty")
        candidate = Path(os.path.expandvars(os.path.expanduser(raw))).resolve()
        if not candidate.exists():
            if create_if_missing:
                candidate.mkdir(parents=True, exist_ok=True)
            else:
                raise FileNotFoundError(f"Directory does not exist: {candidate}")
        if not candidate.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {candidate}")
        with self._lock:
            self._root = candidate
        return self.get_info()

    def get_info(self) -> dict[str, Any]:
        root = self.root
        file_count = 0
        if root.exists():
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_NAMES and not d.startswith(".")]
                file_count += len(filenames)
                if file_count >= 5000:
                    break
        return {
            "path": str(root),
            "name": root.name or str(root),
            "exists": root.exists(),
            "file_count": file_count,
        }

    def resolve_path(self, rel_path: str | Path, *, allow_root: bool = False) -> Path:
        """Resolve a relative path strictly inside the active workspace root."""
        raw = str(rel_path) if rel_path is not None else ""
        if "\x00" in raw:
            raise PathTraversalError("Invalid null byte in path")

        normalized = raw.replace("\\", "/").strip()
        if normalized in ("", "."):
            if allow_root:
                return self.root
            raise PathTraversalError("Relative file path is required")

        # Reject absolute paths, drive prefixes, and UNC paths.
        if normalized.startswith("/") or normalized.startswith("//") or (len(normalized) >= 2 and normalized[1] == ":"):
            raise PathTraversalError(f"Absolute paths are not allowed: {raw}")

        parts = [p for p in normalized.split("/") if p not in ("", ".")]
        if any(p == ".." for p in parts):
            raise PathTraversalError(f"Path traversal rejected: {raw}")

        root = self.root
        candidate = (root.joinpath(*parts)).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise PathTraversalError(f"Path escapes workspace root: {raw}") from exc

        return candidate

    def to_rel_posix(self, abs_path: Path) -> str:
        rel = abs_path.resolve().relative_to(self.root)
        return rel.as_posix()

    # ------------------------------------------------------------------
    # Tree & Summary
    # ------------------------------------------------------------------

    def get_tree(
        self,
        rel_path: str = "",
        *,
        include_hidden: bool = False,
        max_depth: int = 8,
    ) -> dict[str, Any]:
        target = self.resolve_path(rel_path, allow_root=True)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {rel_path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {rel_path}")

        def _walk(directory: Path, depth: int) -> list[dict[str, Any]]:
            if depth > max_depth:
                return []
            entries: list[dict[str, Any]] = []
            try:
                children = list(directory.iterdir())
            except PermissionError:
                return []

            children.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
            for child in children:
                name = child.name
                if not include_hidden and (name.startswith(".") or name in SKIP_DIR_NAMES):
                    continue
                try:
                    st = child.stat()
                except OSError:
                    continue
                rel = self.to_rel_posix(child)
                modified = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
                if child.is_dir():
                    entries.append(
                        {
                            "name": name,
                            "path": rel,
                            "type": "dir",
                            "size": 0,
                            "mime_type": "inode/directory",
                            "modified_at": modified,
                            "children": _walk(child, depth + 1),
                        }
                    )
                else:
                    entries.append(
                        {
                            "name": name,
                            "path": rel,
                            "type": "file",
                            "size": st.st_size,
                            "mime_type": _guess_mime(child),
                            "is_image": _is_image_path(child),
                            "modified_at": modified,
                        }
                    )
            return entries

        return {
            "root": str(self.root),
            "path": "" if target == self.root else self.to_rel_posix(target),
            "items": _walk(target, 0),
        }

    def get_workspace_summary(self, max_entries: int = 40) -> str:
        """Compact workspace overview for injecting into the agent system prompt."""
        root = self.root
        lines = [f"Mounted workspace: {root}"]
        collected: list[str] = []

        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".") and d not in SKIP_DIR_NAMES
            )
            rel_dir = Path(dirpath).relative_to(root)
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                rel_file = (rel_dir / fname).as_posix() if str(rel_dir) != "." else fname
                collected.append(rel_file)
                if len(collected) >= max_entries:
                    break
            if len(collected) >= max_entries:
                break

        if collected:
            lines.append("Files in workspace:")
            lines.extend(f"  - {item}" for item in collected)
            if len(collected) >= max_entries:
                lines.append("  ... (additional files omitted; use list_dir or search_files to inspect)")
        else:
            lines.append("Workspace is currently empty.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Read / Write / Edit / Delete / Upload
    # ------------------------------------------------------------------

    def read_text(self, rel_path: str, max_bytes: int = 2_000_000) -> dict[str, Any]:
        target = self.resolve_path(rel_path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory: {rel_path}")

        size = target.stat().st_size
        mime = _guess_mime(target)
        raw = target.read_bytes()[:max_bytes]

        is_binary = b"\x00" in raw[:8192] or _is_image_path(target)
        content = ""
        encoding = "binary"
        if not is_binary:
            try:
                content = raw.decode("utf-8")
                encoding = "utf-8"
            except UnicodeDecodeError:
                try:
                    content = raw.decode("latin-1")
                    encoding = "latin-1"
                except Exception:
                    is_binary = True
                    encoding = "binary"

        return {
            "path": self.to_rel_posix(target),
            "name": target.name,
            "content": content,
            "size": size,
            "truncated": size > max_bytes,
            "mime_type": mime,
            "is_binary": is_binary,
            "is_image": _is_image_path(target),
            "encoding": encoding,
            "url": raw_file_url(self.to_rel_posix(target)),
        }

    def read_bytes(self, rel_path: str) -> tuple[bytes, str, Path]:
        target = self.resolve_path(rel_path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {rel_path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory: {rel_path}")
        return target.read_bytes(), _guess_mime(target), target

    def write_text(self, rel_path: str, content: str) -> dict[str, Any]:
        target = self.resolve_path(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {
            "ok": True,
            "path": self.to_rel_posix(target),
            "size": target.stat().st_size,
        }

    def edit_text(self, rel_path: str, target_text: str, replacement: str) -> dict[str, Any]:
        path = self.resolve_path(rel_path)
        if not path.exists() or path.is_dir():
            raise FileNotFoundError(f"File not found: {rel_path}")
        current = path.read_text(encoding="utf-8")
        if target_text not in current:
            raise ValueError(f"Target text not found in {rel_path}")
        count = current.count(target_text)
        updated = current.replace(target_text, replacement)
        path.write_text(updated, encoding="utf-8")
        return {
            "ok": True,
            "path": self.to_rel_posix(path),
            "replacements": count,
            "size": path.stat().st_size,
        }

    def delete_path(self, rel_path: str) -> dict[str, Any]:
        target = self.resolve_path(rel_path, allow_root=False)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {rel_path}")
        rel = self.to_rel_posix(target)
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        return {"ok": True, "path": rel}

    def save_upload(
        self,
        filename: str,
        content: bytes,
        *,
        relative_path: str | None = None,
        target_dir: str = "",
    ) -> dict[str, Any]:
        chosen = (relative_path or filename or "").replace("\\", "/").lstrip("/")
        if not chosen:
            raise ValueError("Uploaded file must have a filename")
        clean_target = (target_dir or "").replace("\\", "/").strip("/")
        combined = f"{clean_target}/{chosen}" if clean_target else chosen

        dest = self.resolve_path(combined)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

        rel = self.to_rel_posix(dest)
        return {
            "path": rel,
            "name": dest.name,
            "size": len(content),
            "mime_type": _guess_mime(dest),
            "is_image": _is_image_path(dest),
            "url": raw_file_url(rel),
        }

    # ------------------------------------------------------------------
    # Image Gallery (<workspace>/.harness/images/)
    # ------------------------------------------------------------------

    def _gallery_meta_path(self) -> Path:
        return self.images_dir / "gallery.json"

    def _load_gallery_meta(self) -> dict[str, dict[str, Any]]:
        meta_path = self._gallery_meta_path()
        if not meta_path.exists():
            return {}
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {item["filename"]: item for item in raw if isinstance(item, dict) and "filename" in item}
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
        return {}

    def _save_gallery_meta(self, meta: dict[str, dict[str, Any]]) -> None:
        self.images_dir.mkdir(parents=True, exist_ok=True)
        meta_path = self._gallery_meta_path()
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, meta_path)

    def save_generated_image(
        self,
        image_bytes: bytes,
        *,
        prompt: str = "",
        negative_prompt: str = "",
        mode: str = "generate",
        source_path: str | None = None,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        turbo: bool = True,
        seed: int | None = None,
        elapsed_s: float | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            img_id = uuid.uuid4().hex[:12]
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            fname = filename or f"{mode}_{stamp}_{img_id[:6]}.png"
            dest = self.resolve_path(f".harness/images/{fname}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(image_bytes)

            if width is None or height is None:
                try:
                    with Image.open(io.BytesIO(image_bytes)) as im:
                        width = width or im.width
                        height = height or im.height
                except Exception:
                    width = width or 1024
                    height = height or 1024

            rel = self.to_rel_posix(dest)
            record = {
                "id": img_id,
                "filename": dest.name,
                "path": rel,
                "url": raw_file_url(rel),
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "mode": mode,
                "source_path": source_path,
                "width": int(width),
                "height": int(height),
                "steps": steps,
                "guidance_scale": guidance_scale,
                "turbo": bool(turbo),
                "seed": seed,
                "elapsed_s": elapsed_s,
                "created_at": _utc_now(),
            }
            meta = self._load_gallery_meta()
            meta[dest.name] = record
            self._save_gallery_meta(meta)
            return record

    def record_image_metadata(self, rel_path: str, metadata: dict[str, Any]) -> None:
        """Persist metadata (prompt, seed, mode) for an image already saved into .harness/images/."""
        with self._lock:
            try:
                target = self.resolve_path(rel_path)
            except PathTraversalError:
                return
            if not target.exists() or target.parent != self.images_dir.resolve():
                return
            meta = self._load_gallery_meta()
            existing = dict(meta.get(target.name, {}))
            rel = self.to_rel_posix(target)
            existing.update(
                {
                    "id": metadata.get("id") or existing.get("id") or target.stem,
                    "filename": target.name,
                    "path": rel,
                    "url": raw_file_url(rel),
                    "prompt": metadata.get("prompt", existing.get("prompt", "")),
                    "negative_prompt": metadata.get("negative_prompt", existing.get("negative_prompt", "")),
                    "mode": metadata.get("mode") or metadata.get("action") or existing.get("mode", "generate"),
                    "source_path": metadata.get("source_path", existing.get("source_path")),
                    "width": metadata.get("width", existing.get("width", 1024)),
                    "height": metadata.get("height", existing.get("height", 1024)),
                    "seed": metadata.get("seed", existing.get("seed")),
                    "elapsed_s": metadata.get("elapsed_s", existing.get("elapsed_s")),
                    "turbo": metadata.get("turbo", existing.get("turbo", True)),
                    "created_at": existing.get("created_at") or _utc_now(),
                }
            )
            meta[target.name] = existing
            self._save_gallery_meta(meta)

    def list_images(self) -> list[dict[str, Any]]:
        """List all images in <workspace>/.harness/images/ (including tool-saved images)."""
        with self._lock:
            if not self.images_dir.exists():
                return []
            meta = self._load_gallery_meta()
            records: list[dict[str, Any]] = []

            for child in self.images_dir.iterdir():
                if not child.is_file() or not _is_image_path(child):
                    continue
                rel = self.to_rel_posix(child)
                entry = dict(meta.get(child.name, {}))
                if not entry:
                    st = child.stat()
                    w, h = 0, 0
                    try:
                        with Image.open(child) as im:
                            w, h = im.width, im.height
                    except Exception:
                        pass
                    entry = {
                        "id": child.stem,
                        "filename": child.name,
                        "path": rel,
                        "url": raw_file_url(rel),
                        "prompt": "",
                        "negative_prompt": "",
                        "mode": "edit" if child.name.startswith("edit_") else "generate",
                        "source_path": None,
                        "width": w,
                        "height": h,
                        "steps": None,
                        "guidance_scale": None,
                        "turbo": True,
                        "seed": None,
                        "elapsed_s": None,
                        "created_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    }
                else:
                    entry["path"] = rel
                    entry["url"] = raw_file_url(rel)
                records.append(entry)

            records.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return records

    # ------------------------------------------------------------------
    # 3D Studio Asset Gallery (.harness/models3d/)
    # ------------------------------------------------------------------

    def _models3d_meta_path(self) -> Path:
        return self.models3d_dir / "models3d_meta.json"

    def _load_models3d_meta(self) -> dict[str, dict[str, Any]]:
        p = self._models3d_meta_path()
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_models3d_meta(self, meta: dict[str, dict[str, Any]]) -> None:
        self.models3d_dir.mkdir(parents=True, exist_ok=True)
        self._models3d_meta_path().write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def save_generated_3d_model(
        self,
        glb_bytes: bytes,
        *,
        source_path: str | None = None,
        source_image_bytes: bytes | None = None,
        pipeline_type: str = "1024_cascade",
        texture_size: int = 2048,
        decimation_target: int = 300000,
        remesh: bool = True,
        seed: int | None = None,
        vertices: int = 0,
        faces: int = 0,
        elapsed_s: float | None = None,
        model: str = "microsoft/TRELLIS.2-4B",
        note: str | None = None,
        filename: str | None = None,
    ) -> dict[str, Any]:
        """Persist a generated .glb mesh (and optional source thumbnail) inside .harness/models3d/."""
        with self._lock:
            self.models3d_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            short_id = uuid.uuid4().hex[:8]
            out_name = filename or f"mesh_{stamp}_{short_id}.glb"
            if not out_name.lower().endswith(".glb"):
                out_name = f"{out_name}.glb"
            target = self.models3d_dir / out_name
            target.write_bytes(glb_bytes)

            eff_source_path = source_path
            if not eff_source_path and source_image_bytes:
                src_name = f"src_{stamp}_{short_id}.png"
                src_target = self.models3d_dir / src_name
                src_target.write_bytes(source_image_bytes)
                eff_source_path = self.to_rel_posix(src_target)

            rel = self.to_rel_posix(target)
            record: dict[str, Any] = {
                "id": target.stem,
                "filename": target.name,
                "path": rel,
                "url": raw_file_url(rel),
                "source_path": eff_source_path,
                "source_url": raw_file_url(eff_source_path) if eff_source_path else None,
                "model": model,
                "pipeline_type": pipeline_type,
                "texture_size": int(texture_size),
                "decimation_target": int(decimation_target),
                "remesh": bool(remesh),
                "seed": seed,
                "vertices": int(vertices or 0),
                "faces": int(faces or 0),
                "size_bytes": len(glb_bytes),
                "elapsed_s": elapsed_s,
                "note": note,
                "created_at": _utc_now(),
            }
            meta = self._load_models3d_meta()
            meta[target.name] = record
            self._save_models3d_meta(meta)
            return record

    def list_3d_models(self) -> list[dict[str, Any]]:
        """List all generated .glb assets in <workspace>/.harness/models3d/."""
        with self._lock:
            if not self.models3d_dir.exists():
                return []
            meta = self._load_models3d_meta()
            records: list[dict[str, Any]] = []
            for child in self.models3d_dir.iterdir():
                if not child.is_file() or child.suffix.lower() != ".glb":
                    continue
                rel = self.to_rel_posix(child)
                st = child.stat()
                entry = dict(meta.get(child.name, {}))
                if not entry:
                    entry = {
                        "id": child.stem,
                        "filename": child.name,
                        "path": rel,
                        "url": raw_file_url(rel),
                        "source_path": None,
                        "source_url": None,
                        "model": "microsoft/TRELLIS.2-4B",
                        "pipeline_type": "1024_cascade",
                        "texture_size": 2048,
                        "decimation_target": 300000,
                        "remesh": True,
                        "seed": None,
                        "vertices": 0,
                        "faces": 0,
                        "size_bytes": st.st_size,
                        "elapsed_s": None,
                        "note": None,
                        "created_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    }
                else:
                    entry["path"] = rel
                    entry["url"] = raw_file_url(rel)
                    entry["size_bytes"] = st.st_size
                    if entry.get("source_path"):
                        entry["source_url"] = raw_file_url(str(entry["source_path"]))
                records.append(entry)
            records.sort(key=lambda r: r.get("created_at") or "", reverse=True)
            return records

    def delete_3d_model(self, model_id: str) -> bool:
        """Delete a generated .glb asset (and its stored source thumbnail if owned)."""
        clean_id = (model_id or "").strip()
        if not clean_id:
            return False
        with self._lock:
            if not self.models3d_dir.exists():
                return False
            meta = self._load_models3d_meta()
            target: Path | None = None
            for child in self.models3d_dir.iterdir():
                if child.is_file() and child.suffix.lower() == ".glb" and (
                    child.stem == clean_id or child.name == clean_id
                ):
                    target = child
                    break
            if target is None:
                return False
            entry = meta.pop(target.name, None)
            target.unlink(missing_ok=True)
            if isinstance(entry, dict) and entry.get("source_path"):
                src_rel = str(entry["source_path"]).replace("\\", "/")
                if src_rel.startswith(".harness/models3d/src_"):
                    try:
                        self.resolve_path(src_rel).unlink(missing_ok=True)
                    except Exception:
                        pass
            self._save_models3d_meta(meta)
            return True

    def create_folder(self, rel_path: str) -> dict[str, Any]:
        """Create a folder inside the active workspace."""
        with self._lock:
            target = self.resolve_path(rel_path)
            if target == self.root:
                raise ValueError("Cannot create workspace root")
            if target.exists() and not target.is_dir():
                raise ValueError(f"A file already exists at '{rel_path}'")
            target.mkdir(parents=True, exist_ok=True)
            return {"ok": True, "path": self.to_rel_posix(target)}

    def search_text(self, query: str, limit: int = 60) -> list[dict[str, Any]]:
        """Search workspace text files for a case-insensitive substring match."""
        q = (query or "").strip()
        if not q:
            return []
        q_lower = q.lower()
        matches: list[dict[str, Any]] = []
        with self._lock:
            for dirpath, dirnames, filenames in os.walk(self.root):
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d not in SKIP_DIR_NAMES and not d.startswith(".harness")
                )
                for fname in sorted(filenames):
                    fp = Path(dirpath) / fname
                    try:
                        if fp.stat().st_size > 1_000_000:
                            continue
                        raw = fp.read_bytes()
                        if b"\x00" in raw[:4096]:
                            continue
                        text = raw.decode("utf-8", errors="replace")
                    except OSError:
                        continue
                    rel = self.to_rel_posix(fp)
                    for idx, line in enumerate(text.splitlines(), start=1):
                        if q_lower in line.lower():
                            matches.append(
                                {
                                    "path": rel,
                                    "line": idx,
                                    "text": line.strip()[:220],
                                }
                            )
                            if len(matches) >= limit:
                                return matches
        return matches

    def get_git_summary(self) -> dict[str, Any]:
        """Return lightweight git branch and dirty-file count for the active workspace."""
        import subprocess

        try:
            chk = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if chk.returncode != 0 or chk.stdout.strip() != "true":
                return {"is_git": False, "branch": "", "dirty_count": 0}
            branch = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout.strip()
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(self.root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            ).stdout
            dirty = [line for line in status.splitlines() if line.strip()]
            return {"is_git": True, "branch": branch or "HEAD", "dirty_count": len(dirty)}
        except Exception:
            return {"is_git": False, "branch": "", "dirty_count": 0}
