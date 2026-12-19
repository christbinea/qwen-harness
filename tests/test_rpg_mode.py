"""Tests for the isolated "???" RPG story mode: session isolation, codex CRUD,
pure chat SSE (<rpg_state> stripping + auto-track), and Omni multi-ref bubble illustration.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.server import create_app
from tests.mock_colab_bridge import MockColabServer


def _make_client(tmp_path: Path, bridge_url: str, token: str = "rpg-test-token") -> TestClient:
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "colab_base_url": bridge_url,
                "colab_api_key": token,
                "active_workspace_path": str(tmp_path / "ws"),
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ws").mkdir(parents=True, exist_ok=True)
    app = create_app(
        config_path=cfg_path,
        db_path=tmp_path / "harness.db",
        mcp_config_path=tmp_path / "mcp.json",
        workspace_root=tmp_path / "ws",
        connect_mcp_on_startup=False,
        enable_scheduler=False,
    )
    return TestClient(app)


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def test_rpg_session_kind_and_codex_isolation(tmp_path: Path) -> None:
    with MockColabServer(token="rpg-test-token", scenario="plain") as mock:
        with _make_client(tmp_path, mock.base_url) as client:
            # Create one Harness session and one RPG session
            h_sess = client.post("/api/sessions", json={"title": "Code Task", "kind": "harness"}).json()
            r_sess = client.post("/api/sessions", json={"title": "Ashen Citadel", "kind": "rpg"}).json()
            assert h_sess["kind"] == "harness"
            assert r_sess["kind"] == "rpg"

            harness_list = client.get("/api/sessions?kind=harness").json()["sessions"]
            rpg_list = client.get("/api/sessions?kind=rpg").json()["sessions"]
            assert [s["id"] for s in harness_list] == [h_sess["id"]]
            assert [s["id"] for s in rpg_list] == [r_sess["id"]]

            # Add entry to RPG Codex — must NOT appear in main Memory Vault
            char = client.post(
                "/api/rpg/codex",
                json={
                    "session_id": r_sess["id"],
                    "category": "character",
                    "name": "Lyra",
                    "summary": "Scout",
                    "appearance": "ash-white braid, charcoal cloak",
                },
            ).json()
            assert char["category"] == "character"
            assert char["name"] == "Lyra"

            main_memories = client.get("/api/memory").json()["memories"]
            assert main_memories == []

            # Deleting RPG session cascades its scoped Codex entries cleanly
            assert client.delete(f"/api/sessions/{r_sess['id']}").status_code == 200
            remaining_codex = client.get(f"/api/rpg/codex?session_id={r_sess['id']}&include_global=false").json()["entries"]
            assert remaining_codex == []


def test_rpg_chat_strips_state_auto_tracks_codex_and_no_tools(tmp_path: Path) -> None:
    with MockColabServer(token="rpg-test-token", scenario="rpg_state") as mock:
        with _make_client(tmp_path, mock.base_url) as client:
            r_sess = client.post("/api/sessions", json={"title": "New story", "kind": "rpg"}).json()
            sid = r_sess["id"]

            resp = client.post(
                f"/api/rpg/sessions/{sid}/chat",
                json={"message": "[SCENARIO:RPG_STATE] We step into the rain-slick archway."},
            )
            assert resp.status_code == 200
            events = _parse_sse(resp.text)
            ev_names = [e[0] for e in events]
            assert "message_saved" in ev_names
            assert "token" in ev_names
            assert "rpg_memory_update" in ev_names
            assert "done" in ev_names

            # Visible streamed text must NEVER leak <rpg_state> tags
            visible_stream = "".join(d.get("delta", "") for n, d in events if n == "token")
            assert "<rpg_state>" not in visible_stream
            assert "</rpg_state>" not in visible_stream
            assert "Lyra" in visible_stream

            # Strictly ZERO tools passed to Colab LLM
            chat_reqs = [r for r in mock.state.requests_log if r["path"] == "/v1/chat/completions"]
            assert chat_reqs
            assert chat_reqs[-1]["tool_count"] == 0

            # Auto-tracked entries saved in isolated RPG Codex (NOT main Memory Vault)
            codex = client.get(f"/api/rpg/codex?session_id={sid}&include_global=false").json()["entries"]
            names = {e["name"] for e in codex}
            assert "Lyra" in names
            assert "Obsidian Key" in names
            assert "Rain-slick Archway" in names
            assert client.get("/api/memory").json()["memories"] == []

            # Persisted assistant message also clean
            done_payload = next(d for n, d in events if n == "done")
            assert done_payload["message_id"]
            assert "<rpg_state>" not in done_payload["content"]


def test_rpg_bubble_illustration_omni_multiref_and_delete(tmp_path: Path) -> None:
    with MockColabServer(token="rpg-test-token", scenario="plain") as mock:
        with _make_client(tmp_path, mock.base_url) as client:
            r_sess = client.post("/api/sessions", json={"title": "Twin Scouts", "kind": "rpg"}).json()
            sid = r_sess["id"]

            c1 = client.post(
                "/api/rpg/codex",
                json={
                    "session_id": sid,
                    "category": "character",
                    "name": "Lyra",
                    "appearance": "ash-white braided hair, pale eyes, charcoal cloak",
                },
            ).json()
            c2 = client.post(
                "/api/rpg/codex",
                json={
                    "session_id": sid,
                    "category": "character",
                    "name": "Kael",
                    "appearance": "short black hair, bronze prosthetic arm, dark coat",
                },
            ).json()

            # Generate canonical reference portraits for both characters (distinct seeds)
            p1 = client.post(f"/api/rpg/codex/{c1['id']}/portrait", json={"seed": 101})
            p2 = client.post(f"/api/rpg/codex/{c2['id']}/portrait", json={"seed": 202})
            assert p1.status_code == 200 and p1.json()["entry"]["reference_image_path"]
            assert p2.status_code == 200 and p2.json()["entry"]["reference_image_path"]

            # Send a story message mentioning both characters
            chat_resp = client.post(
                f"/api/rpg/sessions/{sid}/chat",
                json={"message": "Lyra and Kael pause beneath the iron bell tower."},
            )
            events = _parse_sse(chat_resp.text)
            done = next(d for n, d in events if n == "done")
            user_msg_id = done["user_message_id"]
            asst_msg_id = done["message_id"]

            # Illustrate the user bubble with BOTH character reference portraits -> Omni multi-ref edit
            ill = client.post(
                f"/api/rpg/sessions/{sid}/messages/{user_msg_id}/illustrate",
                json={
                    "character_ids": [c1["id"], c2["id"]],
                    "use_reference_images": True,
                    "aspect_ratio": "16:9",
                    "use_llm_director": "never",
                },
            )
            assert ill.status_code == 200
            ill_data = ill.json()
            img_rec = ill_data["image"]
            assert img_rec["consistency_mode"] == "omni"
            assert set(img_rec["character_names"]) == {"Lyra", "Kael"}

            # Verify mock bridge received EXACTLY 2 unique reference images via images_b64 (no duplicate image_b64)
            edit_reqs = [r for r in mock.state.requests_log if r["path"] == "/v1/images/edits"]
            assert len(edit_reqs) == 1
            assert edit_reqs[0]["body"]["ref_count"] == 2
            assert "image_b64" not in edit_reqs[0]["body"]
            assert edit_reqs[0]["body"]["images_b64"] == "<b64:2>"

            # Verify image persists on that EXACT bubble and NOT on the assistant bubble
            session_detail = client.get(f"/api/sessions/{sid}").json()
            msgs_by_id = {m["id"]: m for m in session_detail["messages"]}
            assert len(msgs_by_id[user_msg_id]["images"]) == 1
            assert len(msgs_by_id[asst_msg_id]["images"]) == 0

            # Promote bubble image back to a character ref
            promoted = client.post(
                f"/api/rpg/codex/{c1['id']}/portrait/upload",
                json={"image_path": img_rec["path"]},
            )
            assert promoted.status_code == 200
            assert promoted.json()["entry"]["reference_image_path"] == img_rec["path"]

            # Delete image from bubble
            del_resp = client.delete(
                f"/api/rpg/sessions/{sid}/messages/{user_msg_id}/images/{img_rec['id']}"
            )
            assert del_resp.status_code == 200
            assert del_resp.json()["message"]["images"] == []
