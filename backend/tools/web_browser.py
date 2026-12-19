"""Web search, safe web fetching, and persistent Playwright headless Chromium browser tools."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from .registry import ToolContext, ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)


def _validate_http_url(url: str, *, block_private_lan: bool = True) -> str:
    """Validate URL uses http/https and does not target blocked metadata/LAN SSRF ranges."""
    raw = str(url or "").strip()
    if not raw:
        raise ValueError("URL must not be empty.")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}; only http and https are allowed."
        )
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("URL must include a valid hostname.")
    if hostname in BLOCKED_HOSTNAMES:
        raise ValueError(f"Access to restricted metadata host {hostname!r} is blocked.")

    if not block_private_lan:
        return raw

    # Allow explicit localhost / loopback for local workspace preview and local test servers,
    # while blocking cloud metadata (169.254.0.0/16), unspecified, multicast, and RFC1918 LAN IPs.
    if hostname in ("localhost", "127.0.0.1", "::1"):
        return raw

    def _check_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        if ip_obj.is_loopback:
            return
        if (
            ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
            or ip_obj.is_reserved
            or ip_obj.is_private
        ):
            raise ValueError(
                f"Access to private/restricted IP address {ip_obj} is blocked for safety."
            )

    try:
        literal_ip = ipaddress.ip_address(hostname)
        _check_ip(literal_ip)
        return raw
    except ValueError as exc:
        if "blocked for safety" in str(exc):
            raise

    # Resolve DNS and verify returned addresses do not point to blocked ranges
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        for info in infos:
            addr = info[4][0]
            try:
                _check_ip(ipaddress.ip_address(addr))
            except ValueError as exc:
                if "blocked for safety" in str(exc):
                    raise
    except socket.gaierror:
        # Let httpx surface clean DNS failure during fetch
        pass

    return raw


def _html_to_clean_markdown(html_text: str, base_url: str = "") -> tuple[str, str]:
    """Extract page title and readable markdown-like text from HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    for tag in soup(["script", "style", "noscript", "template", "svg", "iframe", "canvas"]):
        tag.decompose()

    root: Tag = soup.body if soup.body else soup

    lines: list[str] = []
    block_tags = {
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "p",
        "li",
        "blockquote",
        "pre",
        "tr",
        "dt",
        "dd",
    }

    def _format_inline(node: Tag) -> str:
        parts: list[str] = []
        for child in node.descendants:
            if isinstance(child, Tag):
                continue
            parent = child.parent
            text = str(child)
            if not text.strip():
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
                continue
            cleaned = re.sub(r"\s+", " ", text).strip()
            if parent and parent.name == "a" and parent.get("href"):
                href = urljoin(base_url, str(parent["href"])) if base_url else str(parent["href"])
                if href.startswith(("http://", "https://")) and cleaned != href:
                    parts.append(f"[{cleaned}]({href})")
                    continue
            parts.append(cleaned)
        return re.sub(r"\s+", " ", " ".join(parts)).strip()

    found_blocks = root.find_all(block_tags)
    if found_blocks:
        seen_ids: set[int] = set()
        for el in found_blocks:
            if any(id(anc) in seen_ids for anc in el.parents):
                continue
            seen_ids.add(id(el))
            if el.name == "pre":
                code_text = el.get_text("\n").strip()
                if code_text:
                    lines.append(f"```\n{code_text}\n```")
                continue
            text = _format_inline(el)
            if not text:
                continue
            if el.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                level = int(el.name[1])
                lines.append(f"{'#' * level} {text}")
            elif el.name == "li":
                lines.append(f"- {text}")
            elif el.name == "blockquote":
                lines.append(f"> {text}")
            else:
                lines.append(text)
    else:
        raw_text = root.get_text("\n", strip=True)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw_text.splitlines() if ln.strip()]

    content = "\n\n".join(lines)
    content = re.sub(r"\n{3,}", "\n\n", content).strip()
    return title, content


def _ddgs_search_sync(query: str, max_results: int) -> tuple[list[dict[str, str]], str]:
    """Run DuckDuckGo search using ddgs (preferred) or duckduckgo_search fallback."""
    last_err: Exception | None = None
    for module_name in ("ddgs", "duckduckgo_search"):
        try:
            mod = __import__(module_name, fromlist=["DDGS"])
            ddgs_cls = getattr(mod, "DDGS")
            with ddgs_cls() as client:
                raw_items = list(client.text(query, max_results=max_results) or [])
            results: list[dict[str, str]] = []
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("href") or item.get("url") or "").strip()
                title = str(item.get("title") or "").strip()
                snippet = str(item.get("body") or item.get("snippet") or "").strip()
                if url or title:
                    results.append({"title": title, "url": url, "snippet": snippet})
            if results:
                return results[:max_results], module_name
        except Exception as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err
    return [], "ddgs"


async def _ddg_html_fallback(query: str, max_results: int) -> list[dict[str, str]]:
    """Lightweight DuckDuckGo HTML fallback when SDK rate-limits or returns empty."""
    async with httpx.AsyncClient(
        timeout=15.0,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        resp = await client.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
        )
        resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    results: list[dict[str, str]] = []
    for block in soup.select(".result"):
        link = block.select_one("a.result__a")
        if not link:
            continue
        href = str(link.get("href") or "").strip()
        if "uddg=" in href:
            qs = parse_qs(urlparse(href).query)
            if "uddg" in qs and qs["uddg"]:
                href = unquote(qs["uddg"][0])
        elif href.startswith("//"):
            href = "https:" + href

        title = link.get_text(" ", strip=True)
        snip_el = block.select_one(".result__snippet")
        snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
        if title or href:
            results.append({"title": title, "url": href, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


async def _handle_web_search(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del ctx
    query = str(args.get("query", "") or "").strip()
    if not query:
        return {"ok": False, "error": "Missing required argument: query"}
    max_results = max(1, min(int(args.get("max_results", 6) or 6), 20))

    sdk_error: str | None = None
    try:
        results, provider = await asyncio.to_thread(_ddgs_search_sync, query, max_results)
        if results:
            return {
                "ok": True,
                "query": query,
                "results": results,
                "count": len(results),
                "provider": provider,
            }
    except Exception as exc:
        sdk_error = str(exc)
        logger.debug("DDGS library search failed, falling back to HTML: %s", exc)

    try:
        results = await _ddg_html_fallback(query, max_results)
        return {
            "ok": True,
            "query": query,
            "results": results,
            "count": len(results),
            "provider": "duckduckgo_html",
        }
    except Exception as exc:
        err = f"Web search failed: {exc}"
        if sdk_error:
            err = f"Web search failed (sdk: {sdk_error}; html: {exc})"
        return {"ok": False, "query": query, "results": [], "error": err}


async def _handle_web_fetch(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del ctx
    url_raw = str(args.get("url", "") or "").strip()
    if not url_raw:
        return {"ok": False, "error": "Missing required argument: url"}
    max_chars = max(500, min(int(args.get("max_chars", 12000) or 12000), 50000))

    url = await asyncio.to_thread(_validate_http_url, url_raw, block_private_lan=True)

    async def _guard_redirect(request: httpx.Request) -> None:
        await asyncio.to_thread(_validate_http_url, str(request.url), block_private_lan=True)

    async with httpx.AsyncClient(
        timeout=20.0,
        follow_redirects=True,
        max_redirects=5,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8",
        },
        event_hooks={"request": [_guard_redirect]},
    ) as client:
        resp = await client.get(url)

    content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
    final_url = str(resp.url)
    title = ""

    if "html" in content_type or (not content_type and "<html" in resp.text[:500].lower()):
        title, text = _html_to_clean_markdown(resp.text, base_url=final_url)
    elif "json" in content_type:
        try:
            text = json.dumps(resp.json(), indent=2, ensure_ascii=False)
        except Exception:
            text = resp.text
    else:
        text = resp.text

    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars] + "\n...[content truncated]"

    return {
        "ok": resp.status_code < 400,
        "url": final_url,
        "status_code": resp.status_code,
        "content_type": content_type,
        "title": title,
        "content": text,
        "truncated": truncated,
    }


_EXTRACT_PAGE_JS = """() => {
  const clean = (s) => (s || "").replace(/\\s+/g, " ").trim();
  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === "none" || style.visibility === "hidden" || parseFloat(style.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };
  const cssEscape = (val) => {
    if (window.CSS && CSS.escape) return CSS.escape(val);
    return val.replace(/([^a-zA-Z0-9_-])/g, "\\\\$1");
  };
  const buildSelector = (el) => {
    if (el.id) return "#" + cssEscape(el.id);
    const testId = el.getAttribute("data-testid");
    if (testId) return `[data-testid="${testId.replace(/"/g, '\\\\"')}"]`;
    const nameAttr = el.getAttribute("name");
    if (nameAttr) {
      const sel = `${el.tagName.toLowerCase()}[name="${nameAttr.replace(/"/g, '\\\\"')}"]`;
      if (document.querySelectorAll(sel).length === 1) return sel;
    }
    const aria = el.getAttribute("aria-label");
    if (aria) {
      const sel = `${el.tagName.toLowerCase()}[aria-label="${aria.replace(/"/g, '\\\\"')}"]`;
      if (document.querySelectorAll(sel).length === 1) return sel;
    }
    const parts = [];
    let cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.body && parts.length < 4) {
      let part = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift("#" + cssEscape(cur.id));
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        const siblings = Array.from(parent.children).filter(c => c.tagName === cur.tagName);
        if (siblings.length > 1) {
          part += `:nth-of-type(${siblings.indexOf(cur) + 1})`;
        }
      }
      parts.unshift(part);
      cur = parent;
    }
    return parts.join(" > ");
  };

  const interactiveSelector = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [role="textbox"]';
  const nodes = Array.from(document.querySelectorAll(interactiveSelector));
  const elements = [];
  for (const el of nodes) {
    if (!isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();
    const label = clean(el.innerText || el.value || el.getAttribute("aria-label") || el.getAttribute("placeholder") || el.getAttribute("title") || "");
    elements.push({
      index: elements.length + 1,
      tag,
      type: el.getAttribute("type") || "",
      text: label.slice(0, 120),
      placeholder: clean(el.getAttribute("placeholder") || "").slice(0, 80),
      href: tag === "a" ? (el.href || "") : "",
      selector: buildSelector(el),
    });
    if (elements.length >= 60) break;
  }

  const bodyText = clean(document.body ? document.body.innerText : "").slice(0, 6000);
  return {
    url: window.location.href,
    title: document.title || "",
    text: bodyText,
    elements,
  };
}"""


class BrowserManager:
    """Lazy-started persistent Playwright headless Chromium manager with live screenshot state."""

    def __init__(self, workspace_root: Path | str | None = None) -> None:
        self._workspace_root: Optional[Path] = (
            Path(workspace_root).resolve() if workspace_root is not None else None
        )
        self._lock = asyncio.Lock()
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._state: dict[str, Any] = {
            "active": False,
            "url": "",
            "title": "",
            "screenshot_url": "",
            "screenshot_path": "",
            "updated_at": None,
            "error": None,
        }

    def set_workspace_root(self, workspace_root: Path | str) -> None:
        self._workspace_root = Path(workspace_root).resolve()

    def get_state(self) -> dict[str, Any]:
        return dict(self._state)

    async def _ensure_page(self) -> Any:
        if self._page is not None and not self._page.is_closed():
            return self._page

        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            msg = "Playwright is not installed. Run: uv sync && uv run playwright install chromium"
            self._state["error"] = msg
            raise RuntimeError(msg) from exc

        try:
            if self._playwright is None:
                self._playwright = await async_playwright().start()
            if self._browser is None or not self._browser.is_connected():
                self._browser = await self._playwright.chromium.launch(headless=True)
            if self._context is None:
                self._context = await self._browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    user_agent=USER_AGENT,
                )
            self._page = await self._context.new_page()
            self._page.set_default_timeout(15_000)
            self._state["active"] = True
            self._state["error"] = None
            return self._page
        except Exception as exc:
            msg = str(exc)
            if "Executable doesn't exist" in msg or "playwright install" in msg.lower():
                msg = (
                    "Playwright Chromium browser binary is not installed. "
                    "Run `uv run playwright install chromium` to enable live browser tools."
                )
            self._state["error"] = msg
            raise RuntimeError(msg) from exc

    def _browser_dir(self, workspace_root: Optional[Path] = None) -> Path:
        root = Path(workspace_root).resolve() if workspace_root else self._workspace_root
        if root is None:
            root = Path.cwd().resolve()
        out_dir = root / ".harness" / "browser"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    async def _capture_state(
        self,
        *,
        workspace_root: Optional[Path] = None,
        full_page: bool = False,
        save_timestamped: bool = False,
    ) -> dict[str, Any]:
        page = await self._ensure_page()
        out_dir = self._browser_dir(workspace_root)
        latest_path = out_dir / "latest.png"
        ts_ms = int(time.time() * 1000)

        await page.screenshot(path=str(latest_path), full_page=full_page)

        saved_rel = ".harness/browser/latest.png"
        saved_url = f"/api/files/raw?path={saved_rel}&t={ts_ms}"

        if save_timestamped:
            shot_name = f"screenshot_{ts_ms}.png"
            shot_path = out_dir / shot_name
            shot_path.write_bytes(latest_path.read_bytes())
            saved_rel = f".harness/browser/{shot_name}"
            saved_url = f"/api/files/raw?path={saved_rel}&t={ts_ms}"

        title = ""
        try:
            title = await page.title()
        except Exception:
            pass

        now_iso = datetime.now(timezone.utc).isoformat()
        self._state = {
            "active": True,
            "url": page.url,
            "title": title,
            "screenshot_url": f"/api/files/raw?path=.harness/browser/latest.png&t={ts_ms}",
            "screenshot_path": ".harness/browser/latest.png",
            "updated_at": now_iso,
            "error": None,
        }
        return {
            "url": page.url,
            "title": title,
            "screenshot_path": saved_rel,
            "screenshot_url": saved_url,
            "updated_at": now_iso,
        }

    async def _extract_summary(self) -> dict[str, Any]:
        page = await self._ensure_page()
        try:
            return await page.evaluate(_EXTRACT_PAGE_JS)
        except Exception as exc:
            return {
                "url": page.url,
                "title": await page.title() if page else "",
                "text": "",
                "elements": [],
                "extract_warning": str(exc),
            }

    async def navigate(
        self, url: str, workspace_root: Optional[Path] = None
    ) -> dict[str, Any]:
        validated = await asyncio.to_thread(_validate_http_url, url, block_private_lan=True)
        async with self._lock:
            page = await self._ensure_page()
            response = await page.goto(validated, wait_until="domcontentloaded", timeout=25_000)
            try:
                await page.wait_for_load_state("networkidle", timeout=2_500)
            except Exception:
                pass
            summary = await self._extract_summary()
            capture = await self._capture_state(workspace_root=workspace_root)
            return {
                "ok": True,
                "status_code": response.status if response else None,
                "url": capture["url"],
                "title": capture["title"],
                "text": summary.get("text", ""),
                "elements": summary.get("elements", []),
                "screenshot_url": capture["screenshot_url"],
                "screenshot_path": capture["screenshot_path"],
                "updated_at": capture["updated_at"],
            }

    async def snapshot(self, workspace_root: Optional[Path] = None) -> dict[str, Any]:
        async with self._lock:
            await self._ensure_page()
            summary = await self._extract_summary()
            capture = await self._capture_state(workspace_root=workspace_root)
            return {
                "ok": True,
                "url": capture["url"],
                "title": capture["title"],
                "text": summary.get("text", ""),
                "elements": summary.get("elements", []),
                "screenshot_url": capture["screenshot_url"],
                "screenshot_path": capture["screenshot_path"],
                "updated_at": capture["updated_at"],
            }

    async def click(
        self, selector_or_text: str, workspace_root: Optional[Path] = None
    ) -> dict[str, Any]:
        target = str(selector_or_text or "").strip()
        if not target:
            return {"ok": False, "error": "Missing required argument: selector_or_text"}

        async with self._lock:
            page = await self._ensure_page()
            clicked = False
            errors: list[str] = []

            # 1. Try CSS selector directly
            try:
                loc = page.locator(target).first
                if await loc.count() > 0:
                    await loc.click(timeout=8_000)
                    clicked = True
            except Exception as exc:
                errors.append(f"css: {exc}")

            # 2. Fall back to accessible button/link/text match
            if not clicked:
                for locator_fn in (
                    lambda: page.get_by_role("button", name=target).first,
                    lambda: page.get_by_role("link", name=target).first,
                    lambda: page.get_by_text(target, exact=False).first,
                ):
                    try:
                        loc = locator_fn()
                        if await loc.count() > 0:
                            await loc.click(timeout=8_000)
                            clicked = True
                            break
                    except Exception as exc:
                        errors.append(str(exc))

            if not clicked:
                return {
                    "ok": False,
                    "error": f"Could not find or click element matching {target!r}: {'; '.join(errors[:2])}",
                }

            try:
                await page.wait_for_load_state("domcontentloaded", timeout=3_000)
            except Exception:
                pass
            await asyncio.sleep(0.25)

            summary = await self._extract_summary()
            capture = await self._capture_state(workspace_root=workspace_root)
            return {
                "ok": True,
                "clicked": target,
                "url": capture["url"],
                "title": capture["title"],
                "text": summary.get("text", "")[:2500],
                "elements": summary.get("elements", []),
                "screenshot_url": capture["screenshot_url"],
                "screenshot_path": capture["screenshot_path"],
                "updated_at": capture["updated_at"],
            }

    async def type_text(
        self,
        selector: str,
        text: str,
        submit: bool = False,
        workspace_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        target = str(selector or "").strip()
        if not target:
            return {"ok": False, "error": "Missing required argument: selector"}

        async with self._lock:
            page = await self._ensure_page()
            filled = False
            errors: list[str] = []

            for locator_fn in (
                lambda: page.locator(target).first,
                lambda: page.get_by_placeholder(target).first,
                lambda: page.get_by_label(target).first,
            ):
                try:
                    loc = locator_fn()
                    if await loc.count() > 0:
                        await loc.fill(str(text), timeout=8_000)
                        if submit:
                            await loc.press("Enter")
                        filled = True
                        break
                except Exception as exc:
                    errors.append(str(exc))

            if not filled:
                return {
                    "ok": False,
                    "error": f"Could not locate input matching {target!r}: {'; '.join(errors[:2])}",
                }

            if submit:
                try:
                    await page.wait_for_load_state("domcontentloaded", timeout=4_000)
                except Exception:
                    pass
                await asyncio.sleep(0.25)

            capture = await self._capture_state(workspace_root=workspace_root)
            return {
                "ok": True,
                "selector": target,
                "submitted": bool(submit),
                "url": capture["url"],
                "title": capture["title"],
                "screenshot_url": capture["screenshot_url"],
                "screenshot_path": capture["screenshot_path"],
                "updated_at": capture["updated_at"],
            }

    async def screenshot(
        self,
        full_page: bool = False,
        workspace_root: Optional[Path] = None,
    ) -> dict[str, Any]:
        async with self._lock:
            capture = await self._capture_state(
                workspace_root=workspace_root,
                full_page=full_page,
                save_timestamped=True,
            )
            return {
                "ok": True,
                "url": capture["url"],
                "title": capture["title"],
                "path": capture["screenshot_path"],
                "screenshot_path": capture["screenshot_path"],
                "screenshot_url": capture["screenshot_url"],
                "full_page": bool(full_page),
                "updated_at": capture["updated_at"],
            }

    async def eval_js(
        self, script: str, workspace_root: Optional[Path] = None
    ) -> dict[str, Any]:
        del workspace_root
        code = str(script or "").strip()
        if not code:
            return {"ok": False, "error": "Missing required argument: script"}

        async with self._lock:
            page = await self._ensure_page()
            # Wrap multi-statement snippets automatically if not already a function expression
            if code.startswith(("() =>", "async () =>", "function", "async function")):
                wrapped = code
            elif "\n" in code or ";" in code or code.startswith("return "):
                body = code if "return " in code else f"return ({code});"
                wrapped = f"() => {{ {body} }}"
            else:
                wrapped = f"() => ({code})"

            value = await page.evaluate(wrapped)
            try:
                serialized = json.dumps(value, ensure_ascii=False, default=str)
                if len(serialized) > 12_000:
                    value = serialized[:12_000] + "...[truncated]"
            except Exception:
                value = str(value)[:12_000]

            return {
                "ok": True,
                "url": page.url,
                "result": value,
            }

    async def close(self) -> None:
        async with self._lock:
            for obj, method in (
                (self._page, "close"),
                (self._context, "close"),
                (self._browser, "close"),
                (self._playwright, "stop"),
            ):
                if obj is not None:
                    try:
                        await getattr(obj, method)()
                    except Exception:
                        pass
            self._page = None
            self._context = None
            self._browser = None
            self._playwright = None
            self._state["active"] = False


def _get_browser(ctx: ToolContext) -> BrowserManager:
    mgr = ctx.browser_manager
    if mgr is None:
        mgr = BrowserManager(ctx.workspace_root)
        ctx.browser_manager = mgr
    elif hasattr(mgr, "set_workspace_root"):
        mgr.set_workspace_root(ctx.workspace_root)
    return mgr


async def _handle_browser_navigate(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    url = str(args.get("url", "") or "").strip()
    if not url:
        return {"ok": False, "error": "Missing required argument: url"}
    mgr = _get_browser(ctx)
    return await mgr.navigate(url, workspace_root=ctx.workspace_root)


async def _handle_browser_snapshot(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del args
    mgr = _get_browser(ctx)
    return await mgr.snapshot(workspace_root=ctx.workspace_root)


async def _handle_browser_click(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    target = str(args.get("selector_or_text", "") or "").strip()
    mgr = _get_browser(ctx)
    return await mgr.click(target, workspace_root=ctx.workspace_root)


async def _handle_browser_type(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    selector = str(args.get("selector", "") or "").strip()
    text = str(args.get("text", "") or "")
    submit = bool(args.get("submit", False))
    mgr = _get_browser(ctx)
    return await mgr.type_text(selector, text, submit=submit, workspace_root=ctx.workspace_root)


async def _handle_browser_screenshot(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    full_page = bool(args.get("full_page", False))
    mgr = _get_browser(ctx)
    result = await mgr.screenshot(full_page=full_page, workspace_root=ctx.workspace_root)
    if result.get("ok"):
        await ctx.emit_event(
            "image",
            {
                "source": "browser",
                "path": result["screenshot_path"],
                "url": result["screenshot_url"],
                "title": result.get("title", ""),
                "page_url": result.get("url", ""),
            },
        )
    return result


async def _handle_browser_eval(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    script = str(args.get("script", "") or "")
    mgr = _get_browser(ctx)
    return await mgr.eval_js(script, workspace_root=ctx.workspace_root)


async def _handle_browser_scroll(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    direction = str(args.get("direction", "down") or "down").lower()
    pixels = max(50, min(int(args.get("pixels", 700) or 700), 5000))
    dy = -pixels if direction == "up" else pixels
    mgr = _get_browser(ctx)
    async with mgr._lock:
        page = await mgr._ensure_page()
        await page.mouse.wheel(0, dy)
        await page.wait_for_timeout(250)
    return await mgr.snapshot(workspace_root=ctx.workspace_root)


async def _handle_browser_back(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    del args
    mgr = _get_browser(ctx)
    async with mgr._lock:
        page = await mgr._ensure_page()
        await page.go_back(wait_until="domcontentloaded", timeout=15000)
    return await mgr.snapshot(workspace_root=ctx.workspace_root)


async def _handle_browser_wait(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    seconds = max(0.1, min(float(args.get("seconds", 2.0) or 2.0), 15.0))
    await asyncio.sleep(seconds)
    mgr = _get_browser(ctx)
    return await mgr.snapshot(workspace_root=ctx.workspace_root)


def register_web_and_browser_tools(
    registry: ToolRegistry,
    *,
    auto_approve_browser: bool = True,
) -> None:
    """Register web search/fetch and Playwright browser automation tools."""
    browser_requires_approval = not auto_approve_browser

    specs = [
        ToolSpec(
            name="web_search",
            description="Search the web via DuckDuckGo and return titles, URLs, and snippets.",
            category="web",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of search results to return (default 6, max 20).",
                        "default": 6,
                    },
                },
                "required": ["query"],
            },
            handler=_handle_web_search,
            read_only=True,
        ),
        ToolSpec(
            name="web_fetch",
            description="Fetch an HTTP/HTTPS web page and extract clean readable text/markdown.",
            category="web",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP or HTTPS URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return (default 12000).",
                        "default": 12000,
                    },
                },
                "required": ["url"],
            },
            handler=_handle_web_fetch,
            read_only=True,
        ),
        ToolSpec(
            name="browser_navigate",
            description=(
                "Navigate the persistent headless Chromium browser to a URL and return page "
                "title, text, interactive elements with selectors, and screenshot URL."
            ),
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "HTTP or HTTPS URL to open in the browser.",
                    },
                },
                "required": ["url"],
            },
            handler=_handle_browser_navigate,
            require_approval=browser_requires_approval,
        ),
        ToolSpec(
            name="browser_snapshot",
            description="Capture structured page text, interactive elements, and screenshot of the current browser page.",
            category="browser",
            parameters={"type": "object", "properties": {}},
            handler=_handle_browser_snapshot,
            require_approval=browser_requires_approval,
            read_only=True,
        ),
        ToolSpec(
            name="browser_click",
            description="Click an element on the current browser page by CSS selector or visible button/link text.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "selector_or_text": {
                        "type": "string",
                        "description": "CSS selector or visible accessible text of the element to click.",
                    },
                },
                "required": ["selector_or_text"],
            },
            handler=_handle_browser_click,
            require_approval=browser_requires_approval,
        ),
        ToolSpec(
            name="browser_type",
            description="Fill text into an input or textarea on the current browser page and optionally press Enter.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "selector": {
                        "type": "string",
                        "description": "CSS selector, placeholder, or label of the input field.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Text to enter into the input field.",
                    },
                    "submit": {
                        "type": "boolean",
                        "description": "Press Enter after typing (default false).",
                        "default": False,
                    },
                },
                "required": ["selector", "text"],
            },
            handler=_handle_browser_type,
            require_approval=browser_requires_approval,
        ),
        ToolSpec(
            name="browser_screenshot",
            description="Save a PNG screenshot of the current browser page into the workspace and emit an inline preview.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "full_page": {
                        "type": "boolean",
                        "description": "Capture full scrollable page instead of viewport (default false).",
                        "default": False,
                    },
                },
            },
            handler=_handle_browser_screenshot,
            require_approval=browser_requires_approval,
            read_only=True,
        ),
        ToolSpec(
            name="browser_scroll",
            description="Scroll the current browser page up or down and return an updated snapshot and screenshot.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "direction": {
                        "type": "string",
                        "enum": ["down", "up"],
                        "default": "down",
                    },
                    "pixels": {
                        "type": "integer",
                        "description": "Pixels to scroll (default 700).",
                        "default": 700,
                    },
                },
            },
            handler=_handle_browser_scroll,
            require_approval=browser_requires_approval,
        ),
        ToolSpec(
            name="browser_back",
            description="Navigate back in browser history and return the updated snapshot.",
            category="browser",
            parameters={"type": "object", "properties": {}},
            handler=_handle_browser_back,
            require_approval=browser_requires_approval,
        ),
        ToolSpec(
            name="browser_wait",
            description="Wait briefly (0.1-15s) for dynamic content or animations to settle, then snapshot the page.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "seconds": {
                        "type": "number",
                        "description": "Seconds to wait (default 2.0).",
                        "default": 2.0,
                    },
                },
            },
            handler=_handle_browser_wait,
            require_approval=browser_requires_approval,
            read_only=True,
        ),
        ToolSpec(
            name="browser_eval",
            description="Execute a JavaScript expression or DOM inspection snippet on the current browser page and return JSON result.",
            category="browser",
            parameters={
                "type": "object",
                "properties": {
                    "script": {
                        "type": "string",
                        "description": "JavaScript expression or arrow function to evaluate in page context.",
                    },
                },
                "required": ["script"],
            },
            handler=_handle_browser_eval,
            require_approval=browser_requires_approval,
        ),
    ]
    for spec in specs:
        registry.register(spec)
