"""Auto-extract a design_context.json from the UI repo.

Why a script instead of a hand-written JSON:
  - The UI repo evolves. Fonts/colors/components change.
  - A frozen JSON lies quietly; a script that re-reads source-of-truth
    (tailwind.config.js, daisyui theme, global CSS, components folder)
    stays honest.
  - Re-run after big UI refactors to refresh context without manual work.

What it extracts (everything the Figma Agent's LLM needs to make
designs that don't clash with the real app):

  1. Colors        — daisyui theme tokens + tailwind.config.extend.colors
                     + hex colors mentioned in global CSS.
  2. Fonts         — Google Fonts imports + font-family rules.
  3. Component names — one-level listing of src/components/ and src/elements/.
                       We want names, not code — the LLM references these
                       by name when emitting COMPONENT_REF nodes.
  4. Layout hint   — one-line pattern pulled from dashboardLayout.tsx / App.tsx.
  5. Locales       — folder names under src/locales/.

All extraction is heuristic regex, not a JS parser — tailwind.config.js is
not valid JSON and we don't want a Node dependency in the Python agent.
Good-enough accuracy is the goal; the LLM does the rest.

Run: python generate_design_context.py
Output: SDLC/figma-agent/design_context.json
"""

from __future__ import annotations
import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

UI_REPO  = Path(os.getenv("UI_REPO_PATH", ""))
OUT_PATH = Path(__file__).parent / "design_context.json"


# ── helpers ──────────────────────────────────────────────────────────────────

HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{3}){1,2}\b")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


def _extract_tailwind_colors(tw_text: str) -> dict:
    """Pull daisyui theme tokens (the dominant color system in this repo)
    plus anything under theme.extend.colors.

    daisyui themes look like:
        daisyui: { themes: [{ testops: { primary: "#F5E003", ... } }] }
    """
    colors: dict[str, str] = {}

    # 1. daisyui theme block — find the inner { primary: "...", ... }
    theme_match = re.search(
        r"daisyui\s*:\s*\{\s*themes\s*:\s*\[\s*\{\s*['\"]?(\w+)['\"]?\s*:\s*\{([^}]*)\}",
        tw_text, re.DOTALL,
    )
    if theme_match:
        inner = theme_match.group(2)
        for k, v in re.findall(r"['\"]?(\w[\w-]*)['\"]?\s*:\s*['\"](#[0-9a-fA-F]{3,8})['\"]", inner):
            colors[f"daisy-{k}"] = v

    # 2. theme.extend.colors
    extend_match = re.search(
        r"extend\s*:\s*\{[^}]*colors\s*:\s*\{([^}]*)\}",
        tw_text, re.DOTALL,
    )
    if extend_match:
        inner = extend_match.group(1)
        for k, v in re.findall(r"['\"]?(\w[\w-]*)['\"]?\s*:\s*['\"](#[0-9a-fA-F]{3,8})['\"]", inner):
            colors[k] = v

    return colors


def _extract_fonts(css_text: str, tw_text: str) -> dict:
    """Primary font families from Google Fonts import and font-family rules."""
    fonts: list[str] = []

    # Google Fonts ?family=Poppins&family=Roboto
    for fam in re.findall(r"family=([A-Za-z+]+)[:&]", css_text):
        name = fam.replace("+", " ").strip()
        if name and name not in fonts:
            fonts.append(name)

    # font-family: 'Poppins', ...
    for fam in re.findall(r"font-family\s*:\s*['\"]([^'\",]+)['\"]", css_text):
        fam = fam.strip()
        if fam and fam not in fonts:
            fonts.append(fam)

    # tailwind.config.js fontFamily
    ff_match = re.search(r"fontFamily\s*:\s*\{([^}]*)\}", tw_text, re.DOTALL)
    if ff_match:
        for fam in re.findall(r"['\"]([A-Za-z][A-Za-z0-9 _-]+)['\"]", ff_match.group(1)):
            if fam and fam not in fonts:
                fonts.append(fam)

    return {"primary": fonts[0] if fonts else "Inter", "all": fonts[:8]}


def _extract_css_hex_palette(css_text: str) -> list[str]:
    """Hex colors the app actually renders (cap at 20 — anything beyond is noise)."""
    seen: dict[str, int] = {}
    for h in HEX_RE.findall(css_text):
        h = h.lower()
        seen[h] = seen.get(h, 0) + 1
    # Sort by frequency, take top 20
    top = sorted(seen.items(), key=lambda kv: -kv[1])[:20]
    return [h for h, _ in top]


def _list_components(components_dir: Path) -> list[str]:
    """Names of files/folders directly under src/components (one level).

    For .tsx files, strip the extension. For folders, treat the folder name
    as the component. Skip test files, storybook files, and hidden entries.
    """
    out: list[str] = []
    if not components_dir.exists():
        return out
    for entry in sorted(components_dir.iterdir()):
        name = entry.name
        if name.startswith(".") or name.startswith("_"):
            continue
        if entry.is_dir():
            out.append(name)
        elif entry.suffix in (".tsx", ".ts", ".jsx"):
            stem = entry.stem
            if stem.endswith(".test") or stem.endswith(".stories"):
                continue
            out.append(stem)
    return out


def _list_locales(locales_dir: Path) -> list[str]:
    if not locales_dir.exists():
        return []
    out = []
    for entry in sorted(locales_dir.iterdir()):
        if entry.is_file() and entry.suffix == ".json":
            out.append(entry.stem)
        elif entry.is_dir():
            out.append(entry.name)
    return out


def _layout_hint(ui_repo: Path) -> str:
    """Look at dashboardLayout.tsx for the dominant layout pattern."""
    candidates = [
        ui_repo / "src/components/dashboardLayout.tsx",
        ui_repo / "src/components/adminDashboardLayout.tsx",
        ui_repo / "src/App.tsx",
    ]
    for p in candidates:
        if p.exists():
            txt = _read(p).lower()
            pieces = []
            if "header" in txt:       pieces.append("Header")
            if "sidebar" in txt or "sider" in txt: pieces.append("Sidebar")
            if "tab" in txt:          pieces.append("Tabs")
            if "footer" in txt:       pieces.append("Footer")
            if pieces:
                return " + ".join(pieces) + " + Main content"
    return "Header + Main content + Footer"


# ── main ─────────────────────────────────────────────────────────────────────

def build_design_context() -> dict:
    if not UI_REPO or not UI_REPO.exists():
        raise RuntimeError(
            f"UI_REPO_PATH not set or missing: {UI_REPO!r}. "
            "Set it in the root .env (UI_REPO_PATH=C:/path/to/test-and-learn-v2-UI)."
        )

    tw_text   = _read(UI_REPO / "tailwind.config.js") or _read(UI_REPO / "tailwind.config.ts")
    app_css   = _read(UI_REPO / "src/App.css")
    index_css = _read(UI_REPO / "src/index.css")
    css_all   = app_css + "\n" + index_css

    colors    = _extract_tailwind_colors(tw_text)
    fonts     = _extract_fonts(css_all, tw_text)
    palette   = _extract_css_hex_palette(css_all)
    components = _list_components(UI_REPO / "src/components")
    elements   = _list_components(UI_REPO / "src/elements")
    locales    = _list_locales(UI_REPO / "src/locales")
    layout     = _layout_hint(UI_REPO)

    # Component library used (from package.json is authoritative, but parsing
    # just the dependency names is robust enough as a keyword grep).
    pkg_json = _read(UI_REPO / "package.json")
    ui_libs = []
    for marker, label in [
        ("\"antd\"",            "Ant Design"),
        ("\"daisyui\"",         "DaisyUI"),
        ("\"tailwindcss\"",     "Tailwind CSS"),
        ("\"@headlessui/",      "Headless UI"),
        ("\"react-daisyui\"",   "react-daisyui"),
        ("\"ag-grid-react\"",   "ag-Grid"),
        ("\"react-select\"",    "react-select"),
        ("\"lucide-react\"",    "lucide-react"),
    ]:
        if marker in pkg_json:
            ui_libs.append(label)

    return {
        "meta": {
            "generated_from": str(UI_REPO),
            "note": "Regenerate with `python generate_design_context.py` after design-system changes.",
        },
        "colors": {
            "tokens":  colors,          # daisy-primary, daisy-secondary, ...
            "palette": palette,          # top-20 hex values actually used in CSS
        },
        "fonts": fonts,
        "ui_libraries": ui_libs,
        "components":   components,      # src/components/
        "elements":     elements,        # src/elements/  (buttons, typo, inputs)
        "layout_pattern": layout,
        "locales": locales,
        "conventions": {
            "design_language": "Flat, data-dense dashboard UI. Yellow/black accent. "
                               "Tables (ag-Grid) are the dominant content type.",
            "component_naming": "camelCase files, PascalCase exports.",
            "preferred_widgets": "Use COMPONENT_REF to `Button`, `Pagination`, `DateRangePicker`, "
                                 "`CustomAgGrid`, `Modal` when the real app would use them — "
                                 "do not redraw them from primitives.",
        },
    }


def main() -> None:
    ctx = build_design_context()
    OUT_PATH.write_text(json.dumps(ctx, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    print(f"  colors.tokens: {len(ctx['colors']['tokens'])}")
    print(f"  colors.palette: {len(ctx['colors']['palette'])}")
    print(f"  components: {len(ctx['components'])}")
    print(f"  elements: {len(ctx['elements'])}")
    print(f"  fonts: {ctx['fonts']['primary']} (+{len(ctx['fonts']['all'])-1} fallbacks)")
    print(f"  layout: {ctx['layout_pattern']}")


if __name__ == "__main__":
    main()
