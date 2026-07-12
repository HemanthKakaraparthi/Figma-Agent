"""One-time authentication helper for the TestOps screenshot crawler.

Run this ONCE (and again every ~2-4 weeks when your session expires):

    python authenticate.py

What happens:
  1. A real Chrome window opens and navigates to your TestOps dev URL.
  2. It hits the Azure SSO redirect — you log in normally (email, password, MFA).
  3. Once the app loads, Playwright captures the full browser state
     (cookies, localStorage tokens, Redux persist root) to auth_state.json.
  4. screenshot_crawler.py loads auth_state.json on every run so it never
     needs to log in again until the session fully expires.

auth_state.json is gitignored — it contains your access tokens.
"""

from __future__ import annotations
import os
import sys
import json
import urllib.request
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

TESTOPS_URL   = os.getenv("TESTOPS_URL", "https://dev.testops.ab-inbev.com")
AUTH_STATE    = Path(__file__).parent / "auth_state.json"


def _try_click_account_picker(page) -> bool:
    """If Microsoft 'Pick an account' screen is showing, click the first account.
    Returns True if clicked, False if screen not present."""
    try:
        # Wait briefly for the account picker to appear.
        page.wait_for_selector("[data-test-id='account-tile'], .account, [role='option']",
                               timeout=4_000)
    except Exception:
        return False

    # Microsoft account picker — try several known selectors for the tile.
    selectors = [
        "[data-test-id='account-tile']",   # modern MSAL picker
        ".account",                         # older ADAL picker
        "[role='option']",                  # generic option list
        "div[tabindex='0']",               # fallback — first focusable tile
    ]
    for sel in selectors:
        try:
            els = page.query_selector_all(sel)
            if els:
                els[0].click()
                print(f"  ✓ Clicked account picker tile ({sel})")
                page.wait_for_timeout(2_000)
                return True
        except Exception:
            continue
    return False


def wait_for_login(page) -> None:
    """Block until the user completes Azure SSO and the TestOps app fully renders."""
    print("\n─── Browser opened ──────────────────────────────────────────")
    print("  The TestOps app will open and redirect to Microsoft login.")
    print("  If a 'Pick an account' screen appears, the script will click")
    print("  it automatically. For MFA prompts, approve on your phone.")
    print("  Do NOT close the browser.")
    print("─────────────────────────────────────────────────────────────\n")

    # Step 0: Auto-click the "Pick an account" screen if it appears.
    # Poll up to 30 s — it can take a few seconds to redirect there.
    for _ in range(6):
        page.wait_for_timeout(5_000)
        url = page.url
        if "microsoftonline.com" in url or "login.windows.net" in url:
            clicked = _try_click_account_picker(page)
            if clicked:
                break   # clicked — let SSO proceed
        else:
            break       # already past login

    # Step 1: Wait until we leave ALL login/SSO pages.
    page.wait_for_function(
        """() => {
            const href = window.location.href;
            return !href.includes('microsoftonline.com')
                && !href.includes('login.windows.net')
                && !href.includes('login.ab-inbev.com')
                && !href.includes('/login')
                && !href.includes('/signin')
                && !href.includes('/auth');
        }""",
        timeout=300_000,
    )
    print("  ✓ SSO complete — back on TestOps")

    # Step 2: Wait for network to settle.
    try:
        page.wait_for_load_state("networkidle", timeout=30_000)
    except Exception:
        pass

    # Step 3: Wait for a real TestOps UI element — confirms app rendered, not login.
    # Try several selectors that only appear when the user is authenticated.
    app_selectors = [
        "text=My Experiments",        # TestOps nav tab — only present when logged in
        "text=Executive Dashboard",   # another nav tab
        "text=Welcome",               # welcome banner on dashboard
        "text=Data Onboarding",       # another nav tab
        ".ant-layout-content",        # Ant Design main content area
    ]
    app_loaded = False
    for selector in app_selectors:
        try:
            page.wait_for_selector(selector, timeout=10_000)
            print(f"  ✓ App element found: {selector}")
            app_loaded = True
            break
        except Exception:
            continue

    if not app_loaded:
        print("  ⚠  Could not confirm app loaded — proceeding anyway.")
        print("     If screenshots show the login page, re-run authenticate.py")
        print("     and wait for the full dashboard before this script finishes.")

    # Step 4: Scan localStorage + sessionStorage for any auth token.
    try:
        keys = page.evaluate("""() => {
            const auth_terms = ['auth', 'token', 'access', 'session', 'jwt', 'oidc'];
            const scan = (storage) => Object.keys(storage).filter(k =>
                auth_terms.some(t => k.toLowerCase().includes(t)));
            return {
                local:   scan(localStorage),
                session: scan(sessionStorage),
                all_local: Object.keys(localStorage).slice(0, 20),
            };
        }""")
        if keys['local'] or keys['session']:
            print(f"  ✓ Auth keys — localStorage: {keys['local']}  sessionStorage: {keys['session']}")
        else:
            print(f"  ⚠  No auth keys found. All localStorage keys: {keys['all_local']}")
    except Exception:
        pass

    # Step 5: Give React extra time to persist tokens.
    print("  Waiting 5s for token persistence…")
    page.wait_for_timeout(5_000)


def _get_proxy() -> dict | None:
    """Read corporate proxy from system settings or HTTPS_PROXY env var.
    Returns Playwright proxy dict or None if no proxy detected."""
    # Explicit override in .env always wins.
    explicit = os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY")
    if explicit:
        return {"server": explicit}
    # Read from Windows Internet Settings / macOS system proxy.
    proxies = urllib.request.getproxies()
    server = proxies.get("https") or proxies.get("http")
    if server:
        # urllib returns "host:port" without scheme — Playwright needs "http://host:port"
        if not server.startswith("http"):
            server = "http://" + server
        return {"server": server}
    return None


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright not installed. Run: pip install playwright")
        return 1

    proxy = _get_proxy()
    if proxy:
        print(f"Using corporate proxy: {proxy['server']}")
    else:
        print("No proxy detected — connecting directly.")

    with sync_playwright() as p:
        # Fresh Chrome instance — runs alongside your existing Chrome, no conflict.
        # Playwright uses a temp profile so it never touches your real profile.
        browser = p.chromium.launch(
            channel="chrome",
            headless=False,
            slow_mo=200,
            args=["--start-maximized"],
            proxy=proxy,     # None = direct; dict = route through corporate proxy
        )
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            locale="en-US",
        )
        page = context.new_page()

        print(f"Navigating to {TESTOPS_URL} …")
        # "commit" fires as soon as the first byte arrives — before any JS runs.
        # This is the most lenient wait_until and handles SSO redirects cleanly.
        page.goto(TESTOPS_URL, wait_until="commit", timeout=90_000)

        wait_for_login(page)

        # Capture full browser state: cookies + localStorage + sessionStorage.
        context.storage_state(path=str(AUTH_STATE))
        print(f"\n  ✓ Auth state saved to {AUTH_STATE}")
        print("  You can now run: python screenshot_crawler.py\n")

        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
