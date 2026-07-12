"""Vision indexer — describe each screenshot with a Vision LLM → store in ChromaDB.

Run AFTER screenshot_crawler.py:

    python vision_indexer.py

What it does:
  1. Reads every PNG from figma-agent/screenshots/.
  2. Sends each one to the Vision LLM (same Asimov gateway, GPT-4V compatible).
  3. Gets back a structured JSON description of the page layout, components,
     colors, and design patterns.
  4. Stores the description in a ChromaDB collection 'testops_pages'.
  5. The Figma Agent's explore_design_system node queries this collection
     to understand what the relevant page looks like BEFORE generating a spec.

Re-run after screenshot_crawler.py whenever the UI changes.
"""

from __future__ import annotations
import os
import sys
import json
import base64
import hashlib
import time
import httpx
import chromadb
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

SCREENSHOTS_DIR = Path(__file__).parent / "screenshots"
INDEX_FILE      = SCREENSHOTS_DIR / "index.json"
CHROMA_DIR      = Path(__file__).parent / "chromadb_store"
COLLECTION_NAME = "testops_pages"

# Vision model — default to same model (GPT-4-class supports vision).
ASIMOV_BASE_URL     = (os.getenv("ASIMOV_BASE_URL") or "").rstrip("/")
ASIMOV_API_KEY      = os.getenv("ASIMOV_API_KEY") or ""
ASIMOV_VISION_MODEL = os.getenv("ASIMOV_VISION_MODEL") or os.getenv("ASIMOV_MODEL", "openai/gpt-4o")

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

VISION_PROMPT = """\
You are analysing a screenshot of the TestOps web application — a data-dense
React/TypeScript dashboard used for A/B experiment analysis.

Describe this screenshot as a structured design spec a UI designer would use
to recreate the page in Figma. Output ONLY valid JSON, no prose.

Required JSON schema:
{
  "page_name": "short slug, e.g. experiment_details",
  "page_title": "human-readable title shown in the UI",
  "layout_pattern": "one line, e.g. Header + Tab Nav + 2-column card grid + Footer",
  "header": {
    "background": "#hexcolor",
    "logo": true/false,
    "navigation_tabs": ["tab1", "tab2", ...],
    "active_tab": "tab name or null",
    "right_side": "describe any buttons/controls on the right"
  },
  "main_content": [
    {
      "section_name": "short name",
      "position": "full-width | top-left | top-right | bottom | grid",
      "component_type": "card | table | chart | form | list | banner | grid",
      "title": "section title if any",
      "description": "what this section shows and does",
      "sub_components": ["list of visible sub-elements"],
      "colors": ["#hex used here"],
      "approximate_size": "e.g. 400x300 or full-width"
    }
  ],
  "footer": "describe footer if visible, or null",
  "color_scheme": {
    "primary": "#hex",
    "background": "#hex",
    "text": "#hex",
    "accent": "#hex or null",
    "other": ["any other notable hex colors"]
  },
  "typography": {
    "font_family": "name",
    "heading_size": "px",
    "body_size": "px"
  },
  "design_notes": [
    "important observations a developer/designer needs to know"
  ]
}
"""


# ── Vision LLM call ──────────────────────────────────────────────────────────

def _image_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _existing_md5(collection, page_name: str) -> str:
    """Return stored MD5 for this page, or empty string if not indexed yet."""
    try:
        res = collection.get(ids=[page_name], include=["metadatas"])
        metas = res.get("metadatas") or []
        if metas and metas[0]:
            return metas[0].get("image_md5", "") or ""
    except Exception:
        pass
    return ""


def _call_vision(image_path: Path, page_hint: str, retries: int = 3) -> dict:
    """Send a screenshot to the vision LLM. Returns the parsed JSON description."""
    b64 = _image_to_b64(image_path)
    payload = {
        "model": ASIMOV_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": VISION_PROMPT + f"\n\nPage hint: {page_hint}",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                            "detail": "high",
                        },
                    },
                ],
            }
        ],
        "max_tokens": 2048,
        "temperature": 0.1,
    }
    headers = {
        "Authorization": f"Bearer {ASIMOV_API_KEY}",
        "Content-Type":  "application/json",
        "User-Agent":    _BROWSER_UA,
        "Accept":        "application/json",
    }

    last_err = ""
    for attempt in range(retries):
        try:
            with httpx.Client(verify=False, timeout=120) as c:
                r = c.post(f"{ASIMOV_BASE_URL}/chat/completions",
                           headers=headers, json=payload)
            if r.status_code == 200:
                content = (
                    r.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "{}")
                )
                # Strip markdown fences if present
                content = content.strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                return json.loads(content)
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (403, 429) and attempt < retries - 1:
                time.sleep(2 ** attempt)
        except json.JSONDecodeError as e:
            last_err = f"JSON parse error: {e}"
            break
        except Exception as e:
            last_err = str(e)
            if attempt < retries - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(f"Vision LLM failed after {retries} attempts: {last_err}")


# ── ChromaDB ──────────────────────────────────────────────────────────────────

def _get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "TestOps page layout descriptions from screenshots"},
    )


def _upsert(collection, page_name: str, description: dict, meta: dict, image_md5: str = "") -> None:
    """Store or update the page description. Document is searchable plain text."""
    # Build a rich text blob so semantic search finds it correctly.
    text_parts = [
        f"Page: {description.get('page_title', page_name)}",
        f"Layout: {description.get('layout_pattern', '')}",
        f"Sections: {', '.join(s.get('section_name','') for s in description.get('main_content', []))}",
    ]
    for section in description.get("main_content", []):
        text_parts.append(
            f"{section.get('section_name','')}: {section.get('description','')} "
            f"({section.get('component_type','')}, {section.get('position','')})"
        )
    notes = description.get("design_notes", [])
    if notes:
        text_parts.append("Notes: " + ". ".join(notes))

    document = "\n".join(text_parts)
    metadata = {
        "page_name":    page_name,
        "page_title":   description.get("page_title", page_name),
        "layout":       description.get("layout_pattern", ""),
        "url_path":     meta.get("path", ""),
        "screenshot":   meta.get("file", ""),
        "indexed_at":   datetime.now().isoformat(),
        "image_md5":    image_md5,
        # Store full JSON so nodes.py can show the complete spec to the LLM.
        "full_json":    json.dumps(description),
    }
    collection.upsert(
        ids=[page_name],
        documents=[document],
        metadatas=[metadata],
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    if not INDEX_FILE.exists():
        print(f"screenshots/index.json not found. Run screenshot_crawler.py first.")
        return 1

    index = json.loads(INDEX_FILE.read_text())
    if not index:
        print("No screenshots indexed. Run screenshot_crawler.py first.")
        return 1

    if not ASIMOV_BASE_URL or not ASIMOV_API_KEY:
        print("ASIMOV_BASE_URL / ASIMOV_API_KEY not set in .env")
        return 1

    print(f"\nVision Indexer")
    print(f"  Model      : {ASIMOV_VISION_MODEL}")
    print(f"  Screenshots: {len(index)}")
    print(f"  ChromaDB   : {CHROMA_DIR / COLLECTION_NAME}\n")

    collection = _get_collection()
    ok = 0
    skipped = 0
    failed = []
    force = "--force" in sys.argv

    for page_name, meta in index.items():
        img_path = Path(meta["file"])
        if not img_path.exists():
            print(f"  ✗ {page_name}: PNG missing at {img_path}")
            failed.append(page_name)
            continue

        size_kb  = img_path.stat().st_size // 1024
        img_md5  = _file_md5(img_path)
        prev_md5 = _existing_md5(collection, page_name)

        if not force and img_md5 and img_md5 == prev_md5:
            print(f"  = {page_name} ({size_kb} KB) … unchanged, skipping")
            skipped += 1
            continue

        print(f"  → {page_name} ({size_kb} KB) … ", end="", flush=True)
        try:
            description = _call_vision(img_path, meta.get("description", page_name))
            _upsert(collection, page_name, description, meta, image_md5=img_md5)
            sections = len(description.get("main_content", []))
            print(f"✓  {sections} section(s) indexed")
            ok += 1
        except Exception as e:
            print(f"✗  {e}")
            failed.append(page_name)

    print(f"\n  ✓ {ok} page(s) indexed   ={skipped} unchanged   (collection '{COLLECTION_NAME}')")
    if failed:
        print(f"  ✗ {len(failed)} failed: {failed}")
    if skipped and not force:
        print(f"  (use 'python vision_indexer.py --force' to re-index unchanged pages)")
    print(f"\nFigma Agent will now use page knowledge on every run.\n")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
