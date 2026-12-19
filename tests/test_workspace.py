"""Tests for workspace mounting, tree listing, file read/write/edit, path-traversal
rejection, multipart file & folder uploads, image gallery, and /preview/ website serving.
"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.workspace import PathTraversalError, WorkspaceManager


def _make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    img = Image.new("RGB", (width, height), (210, 110, 60))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_workspace_manager_mount_tree_crud_and_traversal(tmp_path: Path) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_a.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("TOP SECRET", encoding="utf-8")

    mgr = WorkspaceManager(ws_a)
    assert mgr.root == ws_a.resolve()

    # Write, read, edit, tree, summary
    w = mgr.write_text("site/index.html", "<h1>Hello World</h1>")
    assert w["ok"] is True
    assert w["path"] == "site/index.html"

    r = mgr.read_text("site/index.html")
    assert r["content"] == "<h1>Hello World</h1>"
    assert r["mime_type"] == "text/html"
    assert r["is_binary"] is False

    e = mgr.edit_text("site/index.html", "Hello World", "Qwen Harness")
    assert e["ok"] is True
    assert e["replacements"] == 1
    assert mgr.read_text("site/index.html")["content"] == "<h1>Qwen Harness</h1>"

    tree = mgr.get_tree()
    assert tree["root"] == str(ws_a.resolve())
    assert len(tree["items"]) == 1
    assert tree["items"][0]["name"] == "site"
    assert tree["items"][0]["children"][0]["path"] == "site/index.html"

    summary = mgr.get_workspace_summary()
    assert "site/index.html" in summary

    # Path traversal and absolute/null paths MUST be rejected
    bad_paths = [
        "../secret.txt",
        "site/../../secret.txt",
        "..\\secret.txt",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "//server/share/file.txt",
        "foo\x00bar.txt",
        "",
        ".",
    ]
    for bad in bad_paths:
        with pytest.raises(PathTraversalError):
            mgr.resolve_path(bad, allow_root=False)

    # Save upload (file and nested folder relative path)
    up1 = mgr.save_upload("photo.png", _make_png_bytes(40, 30), target_dir="assets")
    assert up1["path"] == "assets/photo.png"
    assert up1["is_image"] is True
    assert up1["mime_type"] == "image/png"

    up2 = mgr.save_upload(
        "app.js",
        b"console.log('ok');",
        relative_path="bundle/src/app.js",
    )
    assert up2["path"] == "bundle/src/app.js"
    assert (ws_a / "bundle/src/app.js").read_bytes() == b"console.log('ok');"

    # Image gallery save + list
    rec = mgr.save_generated_image(
        _make_png_bytes(64, 48),
        prompt="Warm limestone studio",
        mode="generate",
        seed=99,
    )
    assert rec["width"] == 64
    assert rec["height"] == 48
    assert (ws_a / rec["path"]).is_file()
    gallery = mgr.list_images()
    assert len(gallery) == 1
    assert gallery[0]["prompt"] == "Warm limestone studio"

    # Delete file and folder
    assert mgr.delete_path("bundle")["ok"] is True
    assert not (ws_a / "bundle").exists()

    # Mount another local folder (create_if_missing=False fails, True creates and switches)
    with pytest.raises(FileNotFoundError):
        mgr.select_workspace(ws_b, create_if_missing=False)

    info = mgr.select_workspace(ws_b, create_if_missing=True)
    assert Path(info["path"]).resolve() == ws_b.resolve()
    assert mgr.root == ws_b.resolve()


def test_workspace_http_endpoints_uploads_and_live_preview(tmp_path: Path) -> None:
    """Exercise FastAPI /api/workspace, /api/files/*, multipart folder upload, and /preview/."""
    from backend.server import create_app

    app = create_app(
        config_path=tmp_path / "config.json",
        db_path=tmp_path / "harness.db",
        mcp_config_path=tmp_path / "mcp.json",
        workspace_root=tmp_path / "ws_http",
        connect_mcp_on_startup=False,
    )
    with TestClient(app) as client:
        # 1. GET /api/workspace
        ws_resp = client.get("/api/workspace")
        assert ws_resp.status_code == 200
        assert Path(ws_resp.json()["path"]).resolve() == (tmp_path / "ws_http").resolve()

        # 2. Switch workspace via POST /api/workspace/select
        alt_ws = tmp_path / "mounted_site"
        sel_resp = client.post(
            "/api/workspace/select",
            json={"path": str(alt_ws), "create_if_missing": True},
        )
        assert sel_resp.status_code == 200
        assert Path(sel_resp.json()["path"]).resolve() == alt_ws.resolve()

        # 3. PUT /api/files/content + GET /api/files/content + tree
        put_resp = client.put(
            "/api/files/content",
            json={
                "path": "web/index.html",
                "content": "<!doctype html><html><body><h1>Live Site</h1><script src='./app.js'></script></body></html>",
            },
        )
        assert put_resp.status_code == 200

        get_resp = client.get("/api/files/content", params={"path": "web/index.html"})
        assert get_resp.status_code == 200
        assert "Live Site" in get_resp.json()["content"]

        # 4. Path traversal via HTTP MUST return 400/403
        trav_get = client.get("/api/files/content", params={"path": "../../etc/passwd"})
        assert trav_get.status_code in (400, 403)
        trav_put = client.put("/api/files/content", json={"path": "../escape.txt", "content": "nope"})
        assert trav_put.status_code in (400, 403)
        trav_preview = client.get("/preview/..%2F..%2Fsecret.txt")
        assert trav_preview.status_code in (400, 403, 404)

        # 5. Multipart file + nested folder upload via POST /api/files/upload
        png_bytes = _make_png_bytes(48, 48)
        upload_resp = client.post(
            "/api/files/upload",
            files=[
                ("files", ("app.js", b"window.__previewReady = true;", "text/javascript")),
                ("files", ("hero.png", png_bytes, "image/png")),
            ],
            data={
                "relative_paths": ["web/app.js", "web/assets/hero.png"],
            },
        )
        assert upload_resp.status_code == 200, upload_resp.text
        up_data = upload_resp.json()
        uploaded_paths = [item["path"] for item in up_data.get("uploaded", up_data.get("files", []))]
        assert "web/app.js" in uploaded_paths
        assert "web/assets/hero.png" in uploaded_paths

        # 6. GET /api/files/tree shows nested folder structure
        tree_resp = client.get("/api/files/tree")
        assert tree_resp.status_code == 200
        assert any(node["name"] == "web" for node in tree_resp.json()["items"])

        # 7. GET /api/files/raw serves uploaded PNG bytes
        raw_resp = client.get("/api/files/raw", params={"path": "web/assets/hero.png"})
        assert raw_resp.status_code == 200
        assert raw_resp.headers["content-type"].startswith("image/png")
        assert raw_resp.content == png_bytes

        # 8. GET /preview/{rel_path} serves HTML & JS with proper MIME + no-cache headers
        prev_html = client.get("/preview/web/index.html")
        assert prev_html.status_code == 200
        assert "text/html" in prev_html.headers["content-type"]
        assert "no-store" in prev_html.headers.get("cache-control", "").lower() or "no-cache" in prev_html.headers.get("cache-control", "").lower()
        assert "Live Site" in prev_html.text

        prev_js = client.get("/preview/web/app.js")
        assert prev_js.status_code == 200
        assert "javascript" in prev_js.headers["content-type"]
        assert "__previewReady" in prev_js.text

        # 9. DELETE /api/files removes file cleanly
        del_resp = client.delete("/api/files", params={"path": "web/app.js"})
        assert del_resp.status_code == 200
        assert client.get("/preview/web/app.js").status_code == 404
