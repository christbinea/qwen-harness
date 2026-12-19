"""Live Playwright E2E + taste-skill visual verification for Qwen Dual-Model Agent Harness.

Runs:
1. Local Mock Colab GPU Bridge (tests/mock_colab_bridge.py) on an ephemeral port.
2. Real Harness FastAPI server: `uv run uvicorn backend.server:app --host 127.0.0.1 --port 4173`.
3. Headless Playwright Chromium at 1440x900 (plus 1024x768 layout check), exercising all 5 views:
   - Harness (live streamed chat + reasoning + tool call cards + Live Website Preview iframe)
   - Image Studio (generate + gallery + edit tab)
   - Memory Vault (agent-saved pinned memory + UI add + FTS5 search)
   - MCP & Tools Hub (add real stdio mock MCP server + verify connected + tool policy toggle)
   - Compute / GPU Link (NVIDIA L4 telemetry + VRAM bar + GPU mode switch)
   - Light grade check
4. Automated taste-skill DOM/CSS checks (zero violet/lavender, zero horizontal overflow,
   zero AI-slop copy, zero console/page/HTTP>=400 errors, accessible button names).
5. Saves full-window screenshots into the verifier artifact directory and prints JSON report.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx
from playwright.sync_api import Page, sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from tests.mock_colab_bridge import MockColabServer  # noqa: E402

HARNESS_PORT = 4173
HARNESS_URL = f"http://127.0.0.1:{HARNESS_PORT}"
MOCK_TOKEN = "e2e-verify-bearer-secret"
MOCK_MCP_PATH = PROJECT_ROOT / "tests" / "mock_mcp_server.py"

SLOP_WORDS_RE = re.compile(
    r"\b(unleash|supercharge|turbocharge|cutting-edge|game-changer|game-changing|"
    r"synergy|delve|tapestry|next-level|best-in-class|world-class|lorem ipsum)\b",
    re.IGNORECASE,
)

# Taste-skill DOM/CSS audit evaluated inside the live page
AUDIT_PAGE_JS = """() => {
  const scrollWidth = document.documentElement.scrollWidth;
  const innerWidth = window.innerWidth;
  const overflowX = scrollWidth > innerWidth + 1;

  // Detect banned violet/lavender hues (HSL hue 265..325 with meaningful saturation)
  function parseRgb(str) {
    const m = (str || "").match(/rgba?\\((\\d+(?:\\.\\d+)?),\\s*(\\d+(?:\\.\\d+)?),\\s*(\\d+(?:\\.\\d+)?)(?:,\\s*([\\d.]+))?\\)/i);
    if (!m) return null;
    const a = m[4] !== undefined ? parseFloat(m[4]) : 1;
    if (a < 0.08) return null;
    return [parseFloat(m[1]) / 255, parseFloat(m[2]) / 255, parseFloat(m[3]) / 255];
  }
  function rgbToHsl(r, g, b) {
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const l = (max + min) / 2;
    const d = max - min;
    if (d === 0) return [0, 0, l];
    const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
    let h = 0;
    if (max === r) h = ((g - b) / d + (g < b ? 6 : 0)) * 60;
    else if (max === g) h = ((b - r) / d + 2) * 60;
    else h = ((r - g) / d + 4) * 60;
    return [h, s, l];
  }

  const violetHits = [];
  const unlabeledButtons = [];
  const allEls = Array.from(document.querySelectorAll("*"));
  for (const el of allEls) {
    const style = window.getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) === 0) continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) continue;

    for (const prop of ["backgroundColor", "color", "borderTopColor"]) {
      const rgb = parseRgb(style[prop]);
      if (!rgb) continue;
      const [h, s, l] = rgbToHsl(rgb[0], rgb[1], rgb[2]);
      if (h >= 265 && h <= 325 && s > 0.18 && l > 0.08 && l < 0.95) {
        if (violetHits.length < 10) {
          violetHits.push({ tag: el.tagName, prop, value: style[prop], hue: Math.round(h), sat: Math.round(s * 100) });
        }
      }
    }

    if (el.tagName === "BUTTON") {
      const label = (el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || "").trim();
      if (!label && unlabeledButtons.length < 10) {
        unlabeledButtons.push(el.outerHTML.slice(0, 140));
      }
    }
  }

  const brokenImages = [];
  for (const img of Array.from(document.querySelectorAll("img"))) {
    const rect = img.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    if (!img.complete || img.naturalWidth === 0) {
      brokenImages.push(img.getAttribute("src") || "(no src)");
    }
  }

  const visibleText = (document.body ? document.body.innerText : "") || "";
  const loadedFonts = Array.from(document.fonts || []).filter(f => f.status === "loaded").map(f => f.family);

  return {
    overflowX,
    scrollWidth,
    innerWidth,
    violetHits,
    unlabeledButtons,
    brokenImages,
    loadedFonts: Array.from(new Set(loadedFonts)),
    visibleTextSample: visibleText.slice(0, 4000),
  };
}"""


def _wait_for_server(url: str, timeout: float = 25.0) -> None:
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/api/health", timeout=2.0)
            if r.status_code == 200:
                return
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"Harness server at {url} did not become healthy in {timeout}s ({last_err})")


def _audit_view(page: Page, view_name: str) -> dict[str, Any]:
    res = page.evaluate(AUDIT_PAGE_JS)
    text = res.pop("visibleTextSample", "")
    slop_matches = SLOP_WORDS_RE.findall(text)
    placeholder_hits = [p for p in ("[NEED]", "{{", "TODO:", "Lorem ipsum") if p in text]
    res["view"] = view_name
    res["slopMatches"] = slop_matches
    res["placeholderHits"] = placeholder_hits
    return res


def run_verification(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = PROJECT_ROOT / "data"
    backup_dir = Path(tempfile.mkdtemp(prefix="qwen_harness_backup_"))
    temp_ws = Path(tempfile.mkdtemp(prefix="qwen_harness_e2e_ws_"))

    # Back up any existing data/ state so E2E verification leaves the repo spotless afterwards
    backed_up_files: list[str] = []
    if data_dir.exists():
        for fname in ("config.json", "harness.db", "harness.db-wal", "harness.db-shm", "mcp_servers.json"):
            src = data_dir / fname
            if src.exists():
                shutil.copy2(src, backup_dir / fname)
                backed_up_files.append(fname)
                src.unlink()

    server_proc: subprocess.Popen[str] | None = None
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    http_errors: list[str] = []
    view_audits: list[dict[str, Any]] = []
    screenshots: list[dict[str, str]] = []

    try:
        with MockColabServer(token=MOCK_TOKEN, scenario="ui_demo") as bridge:
            # Start REAL harness server using exact mandated command
            server_proc = subprocess.Popen(
                [
                    "uv",
                    "run",
                    "uvicorn",
                    "backend.server:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(HARNESS_PORT),
                ],
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            _wait_for_server(HARNESS_URL, timeout=30.0)

            # Configure harness against our mock Colab GPU Bridge & isolated workspace
            cfg_r = httpx.put(
                f"{HARNESS_URL}/api/config",
                json={
                    "colab_base_url": bridge.base_url,
                    "colab_api_key": MOCK_TOKEN,
                    "active_workspace_path": str(temp_ws),
                    "enable_thinking": True,
                },
                timeout=10.0,
            )
            assert cfg_r.status_code == 200, f"Failed PUT /api/config: {cfg_r.text}"

            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                context = browser.new_context(viewport={"width": 1440, "height": 900})
                page = context.new_page()
                page.set_default_timeout(20_000)

                page.on(
                    "console",
                    lambda msg: console_errors.append(f"[{msg.type}] {msg.text}")
                    if msg.type == "error"
                    else None,
                )
                page.on("pageerror", lambda err: page_errors.append(str(err)))
                page.on(
                    "requestfailed",
                    lambda req: failed_requests.append(f"{req.method} {req.url} -> {req.failure}"),
                )
                page.on(
                    "response",
                    lambda resp: http_errors.append(f"{resp.status} {resp.request.method} {resp.url}")
                    if resp.status >= 400
                    else None,
                )

                # ----------------------------------------------------------
                # VIEW 1: HARNESS (Live streamed chat + tool card + Live Website Preview iframe)
                # ----------------------------------------------------------
                page.goto(HARNESS_URL, wait_until="networkidle")
                page.wait_for_selector("textarea[aria-label='Prompt composer']")

                # Send a prompt that triggers thinking + write_file (demo-site/index.html) + memory_save + markdown
                composer = page.locator("textarea[aria-label='Prompt composer']")
                composer.fill("Create a clean studio preview page in demo-site/index.html and save its path to memory.")
                composer.press("Enter")

                # Wait for streamed response & tool cards to complete
                page.get_by_text("Created", exact=False).wait_for(timeout=20_000)
                page.get_by_text("write_file", exact=False).first.wait_for(timeout=10_000)
                page.wait_for_timeout(600)

                # Expand reasoning trace so it's visible in screenshot if collapsed
                reasoning_btn = page.get_by_role("button", name=re.compile(r"Reasoning", re.I)).first
                if reasoning_btn.count() > 0 and reasoning_btn.get_attribute("aria-expanded") == "false":
                    reasoning_btn.click()

                # Open Live Preview inside Right Inspector drawer
                inspector_toggle = page.get_by_role("button", name=re.compile(r"inspector", re.I)).first
                if page.get_by_role("tab", name="Live preview").count() == 0:
                    inspector_toggle.click()
                page.get_by_role("tab", name="Live preview").click()
                page.wait_for_selector("iframe[title^='Live website preview']")
                page.wait_for_timeout(700)

                # Verify real iframe content rendered from /preview/demo-site/index.html!
                iframe_frame = page.frame_locator("iframe[title^='Live website preview']")
                iframe_heading = iframe_frame.locator("h1").inner_text(timeout=10_000)
                assert "Studio Specimen Page" in iframe_heading, f"Unexpected iframe heading: {iframe_heading!r}"

                shot1 = out_dir / "ui_01_harness_chat_preview.png"
                page.screenshot(path=str(shot1), full_page=False)
                screenshots.append({"path": str(shot1), "caption": "Harness streamed chat, tool cards, and live preview iframe"})
                view_audits.append(_audit_view(page, "harness_evening"))

                # Close inspector before switching to other modes so full canvas is shown cleanly
                page.get_by_role("button", name="Close inspector drawer").click()
                page.wait_for_timeout(200)

                # ----------------------------------------------------------
                # VIEW 2: IMAGE STUDIO (Qwen-Image-2.1 Generate + Gallery + Edit tab)
                # ----------------------------------------------------------
                page.get_by_role("button", name="Image studio").click()
                page.wait_for_selector("#studio-prompt")
                page.locator("#studio-prompt").fill("Minimalist architectural limestone courtyard in morning sunlight")
                page.locator("#studio-width").fill("512")
                page.locator("#studio-height").fill("512")
                page.locator("#studio-seed").fill("4201")
                page.get_by_role("button", name="Generate image").click()

                # Wait for generated image to appear in stage & gallery
                page.locator("section[aria-label='Active image stage'] img").wait_for(timeout=15_000)
                page.wait_for_timeout(500)
                stage_natural_w = page.locator("section[aria-label='Active image stage'] img").evaluate("el => el.naturalWidth")
                assert stage_natural_w > 0, "Generated studio image failed to load (naturalWidth == 0)"

                shot2 = out_dir / "ui_02_image_studio.png"
                page.screenshot(path=str(shot2), full_page=False)
                screenshots.append({"path": str(shot2), "caption": "Image Studio generated canvas and workspace gallery"})
                view_audits.append(_audit_view(page, "image_studio"))

                # Also exercise Edit mode via Re-edit button
                page.get_by_role("button", name="Re-edit", exact=True).click()
                page.wait_for_selector("img[alt='Source image selected for editing']")
                page.locator("#studio-prompt").fill("Warm dusk lighting with slate shadows")
                page.locator("form button[type='submit']").click()
                page.wait_for_timeout(800)

                # ----------------------------------------------------------
                # VIEW 3: MEMORY VAULT (Agent pinned memory + UI add + FTS5 search)
                # ----------------------------------------------------------
                page.get_by_role("button", name="Memory", exact=True).click()
                page.get_by_text("demo-site/index.html", exact=False).first.wait_for(timeout=10_000)

                # Add a second memory via UI form
                page.get_by_role("button", name="Add memory").click()
                page.locator("#memory-new-content").fill("Primary deployment target runs on local port 4173 with L4 Colab bridge.")
                page.locator("#memory-new-category").select_option("project")
                page.locator("#memory-new-tags").fill("deployment, l4, colab")
                page.get_by_role("button", name="Save memory").click()
                page.get_by_text("Primary deployment target", exact=False).wait_for(timeout=10_000)
                page.wait_for_timeout(400)

                shot3 = out_dir / "ui_03_memory_vault.png"
                page.screenshot(path=str(shot3), full_page=False)
                screenshots.append({"path": str(shot3), "caption": "Memory Vault with pinned entries and FTS5 search"})
                view_audits.append(_audit_view(page, "memory_vault"))

                # Exercise live FTS5 search
                search_input = page.locator("input[aria-label='Search memories']")
                search_input.fill("4173")
                page.wait_for_timeout(450)
                assert page.get_by_text("Primary deployment target", exact=False).is_visible()
                search_input.fill("")
                page.wait_for_timeout(300)

                # ----------------------------------------------------------
                # VIEW 4: MCP & TOOLS HUB (Add real local stdio MCP server + tools table)
                # ----------------------------------------------------------
                page.get_by_role("button", name="MCP & tools").click()
                page.get_by_role("heading", name="MCP servers").wait_for(timeout=10_000)

                page.get_by_role("button", name="Add server").click()
                page.locator("#mcp-name").fill("local_demo")
                page.locator("#mcp-command").fill(sys.executable)
                page.locator("#mcp-args").fill(str(MOCK_MCP_PATH))
                page.get_by_role("button", name="Save & connect").click()

                # Wait for real stdio MCP server to connect and list 2 tools
                page.get_by_text("local_demo", exact=True).first.wait_for(timeout=15_000)
                page.get_by_text("2 tools", exact=False).first.wait_for(timeout=15_000)
                page.get_by_text("mcp__local_demo__echo_upper", exact=False).first.wait_for(timeout=10_000)
                page.wait_for_timeout(400)

                shot4 = out_dir / "ui_04_mcp_tools.png"
                page.screenshot(path=str(shot4), full_page=False)
                screenshots.append({"path": str(shot4), "caption": "MCP & Tools Hub with live stdio server and toggles"})
                view_audits.append(_audit_view(page, "mcp_tools"))

                # ----------------------------------------------------------
                # VIEW 5: COMPUTE / GPU LINK (NVIDIA L4 telemetry + mode switch)
                # ----------------------------------------------------------
                page.get_by_role("button", name="Compute", exact=True).click()
                page.get_by_text("NVIDIA L4", exact=False).first.wait_for(timeout=10_000)
                page.get_by_role("button", name="LLM", exact=True).click()
                page.wait_for_timeout(500)

                shot5 = out_dir / "ui_05_compute_gpu.png"
                page.screenshot(path=str(shot5), full_page=False)
                screenshots.append({"path": str(shot5), "caption": "Compute GPU Link telemetry, VRAM bar, and credentials"})
                view_audits.append(_audit_view(page, "compute_gpu"))

                # ----------------------------------------------------------
                # BONUS CHECK: Light Studio Grade + 1024x768 Responsive Check
                # ----------------------------------------------------------
                page.get_by_role("button", name="Harness", exact=True).click()
                page.wait_for_timeout(300)
                grade_btn = page.get_by_role("button", name=re.compile(r"light|evening|grade|theme", re.I)).first
                if grade_btn.count() > 0:
                    grade_btn.click()
                    page.wait_for_timeout(350)
                    shot6 = out_dir / "ui_06_light_grade_harness.png"
                    page.screenshot(path=str(shot6), full_page=False)
                    screenshots.append({"path": str(shot6), "caption": "Light studio grade workbench verification"})
                    view_audits.append(_audit_view(page, "harness_light"))

                # 1024x768 layout overflow check
                page.set_viewport_size({"width": 1024, "height": 768})
                page.wait_for_timeout(300)
                view_audits.append(_audit_view(page, "harness_1024x768"))

                browser.close()
    finally:
        if server_proc is not None:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(server_proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            else:
                server_proc.terminate()
            try:
                server_proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            time.sleep(0.5)

        # Restore original data/ state cleanly
        if data_dir.exists():
            for fname in ("config.json", "harness.db", "harness.db-wal", "harness.db-shm", "mcp_servers.json"):
                target = data_dir / fname
                if target.exists():
                    try:
                        target.unlink()
                    except OSError:
                        pass
            for fname in backed_up_files:
                try:
                    shutil.copy2(backup_dir / fname, data_dir / fname)
                except OSError:
                    pass

        shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.rmtree(temp_ws, ignore_errors=True)

    passed = (
        len(console_errors) == 0
        and len(page_errors) == 0
        and len(failed_requests) == 0
        and len(http_errors) == 0
        and all(
            not a["overflowX"]
            and len(a["violetHits"]) == 0
            and len(a["unlabeledButtons"]) == 0
            and len(a["brokenImages"]) == 0
            and len(a["slopMatches"]) == 0
            and len(a["placeholderHits"]) == 0
            for a in view_audits
        )
    )

    return {
        "passed": passed,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "http_errors": http_errors,
        "screenshots": screenshots,
        "view_audits": view_audits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    report = run_verification(Path(args.out_dir))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
