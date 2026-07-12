"""Screenshot every key page of the TestOps app.

Run AFTER authenticate.py has saved auth_state.json:

    python screenshot_crawler.py

What it does:
  - Loads auth_state.json (your saved login session).
  - Visits each of the 7 key pages in a headless browser.
  - Waits for each page to fully render (network idle + key element present).
  - Saves a full-viewport PNG to figma-agent/screenshots/<page_name>.png.
  - Saves screenshots/index.json mapping page names → file paths + URLs.

Run again whenever the UI changes significantly (new component, redesigned page).
screenshot_crawler.py does NOT call the LLM — that's vision_indexer.py's job.

Dependencies: pip install playwright  &&  playwright install chromium
"""

from __future__ import annotations
import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

TESTOPS_URL     = os.getenv("TESTOPS_URL",     "https://dev.testops.ab-inbev.com")
EXPERIMENT_ID   = os.getenv("TESTOPS_EXPERIMENT_ID", "")   # e.g. experiment_Qkpcvf2qu
AUTH_STATE      = Path(__file__).parent / "auth_state.json"
SCREENSHOTS_DIR = Path(__file__).parent / "screenshots"
INDEX_FILE      = SCREENSHOTS_DIR / "index.json"
PAGES_CONFIG    = Path(__file__).parent / "pages.json"


# ── Pages to screenshot ────────────────────────────────────────────────────────
#
# Loaded from pages.json (edit that file to add/remove pages).
# Each entry has:
#   name        — slug used as filename + ChromaDB document ID
#   path        — URL path; supports {experiment_id} and {step} placeholders
#   full_page   — true for long scrolling pages, false for viewport-only
#   wait_for    — optional CSS selector to wait for before screenshot
#   description — human hint so vision_indexer knows context

def _load_pages(experiment_id: str) -> list[dict]:
    if not PAGES_CONFIG.exists():
        print(f"pages.json not found at {PAGES_CONFIG}")
        return []

    cfg = json.loads(PAGES_CONFIG.read_text(encoding="utf-8"))
    raw = cfg.get("pages", [])

    resolved: list[dict] = []
    for entry in raw:
        # Skip section-header marker entries (no "name" + "path" pair).
        if "name" not in entry or "path" not in entry:
            continue

        path = entry["path"]
        name = entry["name"]

        # {experiment_id} requires the env var.
        if "{experiment_id}" in path and not experiment_id:
            print(f"  ⚠  Skipping {name} — set TESTOPS_EXPERIMENT_ID in .env to include it.")
            continue

        # Build the per-step variants. If `steps` not provided but {step} is in
        # the path, fall back to a single step=1 so we still produce one entry.
        steps = entry.get("steps")
        if "{step}" in path:
            if not steps:
                steps = [1]
        else:
            steps = [None]   # one variant, no step substitution

        for step in steps:
            sub = {"experiment_id": experiment_id, "step": step if step is not None else ""}
            try:
                resolved_path = path.format(**sub)
            except KeyError as e:
                print(f"  ⚠  Skipping {name} — unknown placeholder {e} in path.")
                continue

            variant_name = f"{name}_step_{step}" if step is not None else name
            description  = entry.get("description", "")
            if step is not None:
                description = f"[Step {step}] {description}"

            resolved.append({
                "name":        variant_name,
                "path":        resolved_path,
                "full_page":   bool(entry.get("full_page", True)),
                "wait_for":    entry.get("wait_for"),
                "description": description,
            })

    return resolved


# ── Helpers ───────────────────────────────────────────────────────────────────

def _wait_for_page(page, wait_selector: str | None) -> None:
    """Wait for network to settle and optionally for a specific element."""
    try:
        page.wait_for_load_state("networkidle", timeout=20_000)
    except Exception:
        pass  # dashboards with long-polling never fully idle — ok

    if wait_selector:
        try:
            page.wait_for_selector(wait_selector, timeout=10_000)
        except Exception:
            pass

    # Extra wait for lazy-loaded React components (charts, ag-Grid) to render.
    page.wait_for_timeout(15_000)


def _dismiss_overlays(page) -> None:
    """Dismiss cookie banners, modals, tooltips that could block the screenshot."""
    for selector in [
        "button[aria-label='Close']",
        "button[aria-label='close']",
        ".modal-close",
        "[data-testid='close-button']",
        "button:has-text('Got it')",
        "button:has-text('Dismiss')",
        "button:has-text('OK')",
    ]:
        try:
            el = page.query_selector(selector)
            if el and el.is_visible():
                el.click()
                page.wait_for_timeout(300)
        except Exception:
            pass


def _is_404(page) -> bool:
    """Return True if the page is a 404 / not-found error page."""
    try:
        body = page.inner_text("body", timeout=3_000).lower()
        signals = ["404", "page not found", "not exist", "doesn't exist",
                   "no page", "cannot be found", "could not be found"]
        return any(s in body for s in signals)
    except Exception:
        return False


def _check_auth(page) -> bool:
    """Return True if the page looks authenticated — not on any login/SSO page."""
    url = page.url
    login_signals = [
        "microsoftonline.com",
        "login.windows.net",
        "login.ab-inbev.com",
        "/signin",
        "/auth",
    ]
    for signal in login_signals:
        if signal in url:
            return False
    # If URL contains /login and it's not our TestOps URL, it's an SSO page.
    if "/login" in url and TESTOPS_URL.rstrip("/") not in url:
        return False
    # Check page title / body for login indicators.
    try:
        title = page.title().lower()
        if "sign in" in title or "login" in title or "ab inbev" == title.strip():
            return False
    except Exception:
        pass
    return True


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Run: pip install playwright && playwright install chromium")
        return 1

    if not AUTH_STATE.exists():
        print(f"auth_state.json not found at {AUTH_STATE}")
        print("Run authenticate.py first: python authenticate.py")
        return 1

    SCREENSHOTS_DIR.mkdir(exist_ok=True)
    pages_config = _load_pages(EXPERIMENT_ID)
    if not pages_config:
        print("No pages to crawl. Check pages.json.")
        return 1

    print(f"\nTestOps Screenshot Crawler")
    print(f"  Base URL : {TESTOPS_URL}")
    print(f"  Pages    : {len(pages_config)}")
    print(f"  Output   : {SCREENSHOTS_DIR}\n")

    index: dict[str, dict] = {}
    failed: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)  # use installed Chrome
        context = browser.new_context(
            storage_state=str(AUTH_STATE),
            viewport={"width": 1440, "height": 900},
            device_scale_factor=1,
            locale="en-US",
        )
        page = context.new_page()

        for cfg in pages_config:
            name     = cfg["name"]
            url      = f"{TESTOPS_URL.rstrip('/')}{cfg['path']}"
            out_file = SCREENSHOTS_DIR / f"{name}.png"

            print(f"  → {name}")
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=30_000)

                # Auth check — if we landed on Microsoft login, session expired.
                if not _check_auth(page):
                    print(f"     ✗ Session expired — re-run authenticate.py")
                    failed.append(name)
                    continue

                # 404 check — skip pages that don't exist in this app.
                if _is_404(page):
                    print(f"     ⚠ 404 — URL not found in app, skipping. "
                          f"Fix path in pages.json: {cfg['path']}")
                    failed.append(name)
                    continue

                _wait_for_page(page, cfg.get("wait_for"))
                _dismiss_overlays(page)

                page.screenshot(path=str(out_file), full_page=cfg.get("full_page", True))
                size_kb = out_file.stat().st_size // 1024
                print(f"     ✓ {out_file.name} ({size_kb} KB)")

                index[name] = {
                    "name":        name,
                    "url":         url,
                    "path":        cfg["path"],
                    "file":        str(out_file),
                    "description": cfg["description"],
                    "crawled_at":  datetime.now().isoformat(),
                }

            except Exception as e:
                print(f"     ✗ Failed: {e}")
                failed.append(name)

        browser.close()

    # Save index
    existing = json.loads(INDEX_FILE.read_text()) if INDEX_FILE.exists() else {}
    existing.update(index)
    INDEX_FILE.write_text(json.dumps(existing, indent=2))

    print(f"\n  ✓ {len(index)} screenshot(s) saved")
    if failed:
        print(f"  ✗ {len(failed)} failed: {failed}")
    print(f"  Index: {INDEX_FILE}")
    print("\nNext step: python vision_indexer.py\n")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
