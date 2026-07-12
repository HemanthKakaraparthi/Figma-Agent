"""LangGraph node functions for the Figma Agent.

Flow:
  1. pick_ticket           — next design-labelled ticket from the planning file.
  2. explore_design_system — load auto-extracted design_context.json; if
                             FIGMA_FILE_KEY is set, also peek at existing
                             frames via the Dev Mode MCP.
  3. generate_spec         — LLM emits a DesignSpec JSON (frames + children).
  4. submit_to_plugin      — POST the spec to the local bridge; the Figma
                             plugin picks it up and materialises nodes.
  5. verify_and_attach_url — wait for the plugin's ack + Figma URL, then
                             patch it back onto the ticket.
  6. close_ticket          — mark Done (or keep 'In Progress' on failure).

LLM transport: we reuse the same raw-httpx + WAF-sanitise shim from the
dev-agent (browser UA, no x-stainless-* headers) so corporate Incapsula
doesn't 403 us. Copy-pasted intentionally — keeping the two agents fully
independent is worth the small duplication.
"""

from __future__ import annotations
import os
import re
import json
import time
import base64
import hashlib
import httpx
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage

from schemas import (
    TicketSlim, DesignSpec, DesignNode, LogEntry,
    ticket_needs_figma,
)

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)


# ── LLM shim (same as dev-agent — WAF-friendly raw httpx) ─────────────────────

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def _sanitize_for_waf(text: str) -> str:
    text = re.sub(r'<(/?)(\w[\w\-]*)', r'‹\1\2', text)
    text = re.sub(r'(\w)>', r'\1›', text)
    for tag in ('script', 'iframe', 'object', 'embed', 'form', 'input'):
        text = re.sub(rf'<\s*{tag}', f'‹{tag}', text, flags=re.IGNORECASE)
    return text


class _LLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _AsimovChat:
    def __init__(self, temperature: float, max_tokens: int = 4096) -> None:
        self.model       = os.getenv("ASIMOV_MODEL", "openai/gpt-5-chat")
        self.base_url    = (os.getenv("ASIMOV_BASE_URL") or "").rstrip("/")
        self.api_key     = os.getenv("ASIMOV_API_KEY") or ""
        self.temperature = temperature
        self.max_tokens  = max_tokens

    @staticmethod
    def _to_role(msg) -> str:
        cls = type(msg).__name__
        if cls == "SystemMessage": return "system"
        if cls == "HumanMessage":  return "user"
        if cls == "AIMessage":     return "assistant"
        return "user"

    @staticmethod
    def _format_content(msg):
        """Normalise message content for the API.
        Handles plain strings AND multimodal list content (text + image_url parts)."""
        content = msg.content
        if isinstance(content, str):
            return _sanitize_for_waf(content)
        # Multimodal list: sanitize only the text parts, pass image_url parts as-is.
        if isinstance(content, list):
            out = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    out.append({**part, "text": _sanitize_for_waf(part["text"])})
                else:
                    out.append(part)
            return out
        return content

    def invoke(self, messages: list, _max_retries: int = 3) -> _LLMResponse:
        payload = {
            "model":       self.model,
            "messages":    [
                {"role": self._to_role(m), "content": self._format_content(m)}
                for m in messages
            ],
            "temperature": self.temperature,
            "max_tokens":  self.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
            "User-Agent":    _BROWSER_UA,
            "Accept":        "application/json",
        }
        last_status, last_snippet = None, ""
        for attempt in range(_max_retries):
            with httpx.Client(verify=False, timeout=180) as client:
                r = client.post(f"{self.base_url}/chat/completions",
                                headers=headers, json=payload)
            if r.status_code == 200:
                break
            last_status = r.status_code
            last_snippet = r.text[:200].replace("\n", " ")
            if r.status_code in (403, 429) and attempt < _max_retries - 1:
                time.sleep(2 ** attempt)
                continue
            break
        else:
            r = None

        if r is None or r.status_code != 200:
            raise RuntimeError(f"Asimov chat failed: HTTP {last_status} — {last_snippet}")
        data = r.json()
        content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return _LLMResponse(content)


def _get_llm(temperature: float = 0.2) -> _AsimovChat:
    return _AsimovChat(temperature=temperature, max_tokens=8192)


def _get_vision_llm(temperature: float = 0.0) -> _AsimovChat:
    """Vision-capable LLM for multimodal calls (screenshot extraction).
    Uses ASIMOV_VISION_MODEL if set, otherwise falls back to ASIMOV_MODEL."""
    llm = _AsimovChat(temperature=temperature, max_tokens=4096)
    vision_model = os.getenv("ASIMOV_VISION_MODEL", "").strip()
    if vision_model:
        llm.model = vision_model
    return llm


def _log(node: str, action: str, detail: str = "", success: bool = True) -> dict:
    return LogEntry(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        node=node, action=action, detail=detail, success=success,
    ).model_dump()


def _ticket_from_state(state: dict) -> TicketSlim:
    t = state.get("ticket")
    if t is None:
        raise ValueError("state['ticket'] is missing — pick_ticket_node may have failed.")
    if isinstance(t, TicketSlim):
        return t
    if isinstance(t, dict):
        return TicketSlim(**t)
    raise ValueError(f"state['ticket'] is not a TicketSlim or dict: {type(t).__name__}")


# ── Layer 3: page + component routing helpers ─────────────────────────────────

def _load_page_names() -> list[str]:
    """All known page_names from pages.json (with step variants expanded)."""
    pages_file = Path(__file__).parent / "pages.json"
    if not pages_file.exists():
        return []
    cfg = json.loads(pages_file.read_text(encoding="utf-8"))
    names: list[str] = []
    for entry in cfg.get("pages", []):
        if "name" not in entry:
            continue
        steps = entry.get("steps")
        if steps:
            for s in steps:
                names.append(f"{entry['name']}_step_{s}")
        else:
            names.append(entry["name"])
    return names


def _route_ticket_to_page(ticket: TicketSlim, available_pages: list[str]) -> dict:
    """One fast LLM call: ticket text → {page, component, change_type}.
    Uses temperature=0 — just routing, no creativity needed."""
    if not available_pages:
        return {"page": "", "component": "", "change_type": ""}

    llm = _AsimovChat(temperature=0.0, max_tokens=300)
    pages_list = "\n".join(f"  - {p}" for p in available_pages)
    prompt = (
        "You are a UI routing agent for TestOps — a React dashboard for A/B experiment analysis.\n\n"
        "Given the ticket below, output ONLY a JSON object identifying:\n"
        "  page        — EXACT page_name from the list (copy it verbatim)\n"
        "  component   — the specific UI section/component being changed\n"
        "                (e.g. 'metric cards', 'filter bar', 'DID chart', 'header tabs')\n"
        "  change_type — one of: add | modify | remove | style\n\n"
        f"Available page names:\n{pages_list}\n\n"
        f"Ticket: [{ticket.id}] {ticket.title}\n"
        f"Description: {ticket.description[:500]}\n"
        f"Acceptance criteria: {'; '.join(ticket.acceptance_criteria[:5])}\n\n"
        'Output ONLY this JSON, no other text:\n'
        '{"page": "<exact_name>", "component": "<short_name>", "change_type": "<type>"}'
    )
    try:
        r = llm.invoke([HumanMessage(content=prompt)])
        data = json.loads(_extract_json_block(r.content))
        return {
            "page":        data.get("page", "").strip(),
            "component":   data.get("component", "").strip(),
            "change_type": data.get("change_type", "").strip(),
        }
    except Exception as e:
        return {"page": "", "component": "", "change_type": "", "error": str(e)}


# ── Layer 2: section-level extraction ─────────────────────────────────────────

def _extract_section(full_spec: dict, component_hint: str) -> dict:
    """Find the most relevant section in full_spec['main_content'] for component_hint.
    Returns the section dict (or {} if nothing matches)."""
    sections = full_spec.get("main_content", [])
    if not sections or not component_hint:
        return {}

    hint_words = set(component_hint.lower().split())

    def _score(sec: dict) -> int:
        target = (
            sec.get("section_name", "") + " " +
            sec.get("description", "") + " " +
            sec.get("component_type", "") + " " +
            " ".join(sec.get("sub_components", []))
        ).lower()
        return sum(1 for w in hint_words if w in target)

    best = max(sections, key=_score, default={})
    return best if _score(best) > 0 else {}


# ── Gap 2: merge page colors into design_context when tokens are sparse ───────

def _enrich_design_context(ctx: dict, page_spec: dict) -> dict:
    """If design_context has no color tokens, pull colors from the page's
    color_scheme (from vision_indexer). This ensures generate_spec always has
    real hex values to work with even before generate_design_context.py is run."""
    if ctx.get("colors", {}).get("tokens"):
        return ctx   # already has tokens — leave it alone

    color_scheme = page_spec.get("color_scheme", {})
    if not color_scheme:
        return ctx

    # Build a minimal token map from the vision-observed color_scheme.
    tokens: dict[str, str] = {}
    for role in ("primary", "background", "text", "accent"):
        val = color_scheme.get(role)
        if val and str(val).startswith("#"):
            tokens[role] = val
    for i, extra in enumerate(color_scheme.get("other", []) or []):
        if str(extra).startswith("#"):
            tokens[f"extra_{i+1}"] = extra

    if not tokens:
        return ctx

    enriched = json.loads(json.dumps(ctx))   # deep copy
    enriched.setdefault("colors", {})
    enriched["colors"]["tokens"] = tokens
    enriched["colors"].setdefault("palette", list(tokens.values()))

    # Typography
    typo = page_spec.get("typography", {})
    if typo and not enriched.get("fonts", {}).get("primary"):
        enriched.setdefault("fonts", {})
        enriched["fonts"]["primary"] = typo.get("font_family", "Inter")

    return enriched


# ── System prompt ────────────────────────────────────────────────────────────

FIGMA_SYSTEM_PROMPT = """You are a senior product designer producing Figma frames for a
data-dense React/TypeScript dashboard application.

## Your output contract
You will ALWAYS reply with a single fenced ```json block containing a DesignSpec
object. No prose, no explanation outside the block.

## DesignSpec schema
{
  "ticket_id":   "T-XXX",
  "title":       "Short screen name",
  "description": "One-sentence description",
  "canvas": {
    "type": "FRAME",
    "name": "Root",
    "width": 1440, "height": 900,
    "layout": "VERTICAL",
    "padding": 0, "gap": 0,
    "fill": "#ffffff",
    "children": [ <DesignNode>, ... ]
  },
  "notes": ["free-form design note", ...]
}

## DesignNode — allowed types
  FRAME               — container, must have children; supports layout VERTICAL/HORIZONTAL.
  TEXT                — text node; requires `text`, `fontSize`, `fontFamily`.
  RECT                — solid/stroked rectangle (dividers, cards, badges, rows, cells).
  IMAGE_PLACEHOLDER   — ONLY for charts and data-visualisations. Label it clearly.
  COMPONENT_REF       — LAST RESORT ONLY. Use only when you truly cannot represent
                        the element with FRAME/RECT/TEXT (e.g. a complex date-range
                        picker). Never use COMPONENT_REF for tables, buttons, tags,
                        badges, nav tabs, cards, or progress bars — build those from
                        FRAME + RECT + TEXT so they are visually filled.

## Rules
1. Use ONLY fonts, colors, and component names from the supplied design_context.
2. Root canvas is ALWAYS 1440x900 — full page, not just a card.
3. Every TEXT node MUST set fontFamily, fontSize, and text (never leave text empty).
4. Colors MUST be hex from design_context.colors.tokens or .colors.palette.
5. BUILD REAL VISUAL STRUCTURE — every element must have actual text content.

## MANDATORY: How to build a nav bar
```json
{"type":"FRAME","name":"NavBar","layout":"HORIZONTAL","fill":"#ffffff","height":48,"children":[
  {"type":"FRAME","name":"Tab-MyExperiments","layout":"HORIZONTAL","children":[
    {"type":"TEXT","text":"My Experiments","fontSize":14,"fontFamily":"Poppins","fontWeight":600},
    {"type":"RECT","name":"ActiveUnderline","fill":"#F5E003","height":3,"width":120}
  ]},
  {"type":"FRAME","name":"Tab-DataOnboarding","layout":"HORIZONTAL","children":[
    {"type":"TEXT","text":"Data Onboarding","fontSize":14,"fontFamily":"Poppins"}
  ]},
  {"type":"FRAME","name":"Tab-ExecutiveDashboard","layout":"HORIZONTAL","children":[
    {"type":"TEXT","text":"Executive Dashboard","fontSize":14,"fontFamily":"Poppins"}
  ]}
]}
```

## MANDATORY: How to build a table (use REAL column names and data from the page screenshot)
```json
{"type":"FRAME","name":"IncompleteExperimentsTable","layout":"VERTICAL","children":[
  {"type":"FRAME","name":"TableHeaderRow","layout":"HORIZONTAL","fill":"#F5F5F5","height":40,"children":[
    {"type":"TEXT","text":"[col1 name from screenshot]","fontSize":13,"fontFamily":"Poppins","fontWeight":600,"width":220},
    {"type":"TEXT","text":"[col2 name from screenshot]","fontSize":13,"fontFamily":"Poppins","fontWeight":600,"width":160},
    {"type":"TEXT","text":"[col3 name from screenshot]","fontSize":13,"fontFamily":"Poppins","fontWeight":600,"width":120},
    {"type":"TEXT","text":"[col4 name from screenshot]","fontSize":13,"fontFamily":"Poppins","fontWeight":600,"width":140},
    {"type":"TEXT","text":"[col5 name from screenshot]","fontSize":13,"fontFamily":"Poppins","fontWeight":600,"width":120}
  ]},
  {"type":"FRAME","name":"Row1","layout":"HORIZONTAL","height":48,"children":[
    {"type":"TEXT","text":"[experiment name from screenshot]","fontSize":13,"fontFamily":"Poppins","width":220},
    {"type":"TEXT","text":"[date range from screenshot]","fontSize":13,"fontFamily":"Poppins","width":160},
    {"type":"TEXT","text":"[use case from screenshot]","fontSize":13,"fontFamily":"Poppins","width":120},
    {"type":"RECT","name":"StatusBadge","fill":"#FFF3CD","width":100,"height":28,"cornerRadius":4},
    {"type":"TEXT","text":"[status text from screenshot]","fontSize":11,"fontFamily":"Poppins","width":100}
  ]},
  {"type":"FRAME","name":"Row2","layout":"HORIZONTAL","height":48,"children":[
    {"type":"TEXT","text":"[experiment name from screenshot]","fontSize":13,"fontFamily":"Poppins","width":220},
    {"type":"TEXT","text":"[date range from screenshot]","fontSize":13,"fontFamily":"Poppins","width":160},
    {"type":"TEXT","text":"[use case from screenshot]","fontSize":13,"fontFamily":"Poppins","width":120},
    {"type":"RECT","name":"StatusBadge","fill":"#FFF3CD","width":100,"height":28,"cornerRadius":4},
    {"type":"TEXT","text":"[status text from screenshot]","fontSize":11,"fontFamily":"Poppins","width":100}
  ]}
]}
```

## MANDATORY: How to build a KPI card
```json
{"type":"FRAME","name":"TotalExperimentsCard","fill":"#F9F9F9","width":200,"height":80,"cornerRadius":8,"children":[
  {"type":"TEXT","text":"Total Experiments","fontSize":12,"fontFamily":"Poppins","textColor":"#666666"},
  {"type":"TEXT","text":"24","fontSize":28,"fontFamily":"Poppins","fontWeight":700,"textColor":"#000000"}
]}
```

6. WHEN AN EXISTING PAGE LAYOUT IS PROVIDED:
   - Reproduce the COMPLETE PAGE — header, nav bar, ALL sections, footer.
   - Only modify the specific component(s) the ticket asks to change.
   - The user must see the full page when they open the Figma frame.
7. AIM FOR 80-150 nodes. Every section MUST have TEXT nodes with real content.
   A spec with zero TEXT nodes inside a table is WRONG — rebuild it.
8. Cover every acceptance criterion with actual nodes, not placeholder labels.
9. Add notes[] for anything a developer needs to know beyond the visual.
"""


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: pick_ticket
# ═══════════════════════════════════════════════════════════════════════════════

def pick_ticket_node(state: dict) -> dict:
    from tools import get_next_figma_ticket, update_figma_ticket_status

    planning_file = state.get("planning_file", "")
    if not planning_file:
        return {"error": "No planning file specified.", "done": True}

    result = json.loads(get_next_figma_ticket.invoke({"filename": planning_file}))
    if "message" in result:
        return {"done": True, "error": result["message"]}

    ticket = TicketSlim(**result)

    if not ticket_needs_figma(ticket.labels):
        # Shouldn't happen because get_next_figma_ticket filters, but belt-and-braces.
        return {"done": True, "error": f"Ticket {ticket.id} has no figma/design label."}

    update_figma_ticket_status.invoke({
        "filename": planning_file,
        "ticket_id": ticket.id,
        "status": "In Progress",
    })

    log = [_log("pick_ticket", "selected", f"{ticket.id}: {ticket.title}")]
    return {
        "ticket": ticket,
        "current_node": "pick_ticket",
        "error": "",
        "run_log": log,
        # reset per-run fields
        "design_spec": None, "spec_id": "", "figma_url": "",
        "plugin_ack": False, "plugin_output": {}, "spec_retries": 0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: explore_design_system
# ═══════════════════════════════════════════════════════════════════════════════

def explore_design_system_node(state: dict) -> dict:
    """Full 4-layer context gathering.

    Layer 3  — LLM routes ticket → (page_name, component) before touching ChromaDB.
    Gap 2    — Merges observed color/font tokens from the page screenshot into
               design_context so generate_spec always has real hex values.
    Layer 2  — Extracts the specific section from main_content[] matching the
               target component for a focused sub-context.
    Gap 1    — Captures the screenshot PNG path for the matched page; generate_spec
               will send it directly to the vision LLM for pixel-accurate reproduction.
    """
    from tools import load_design_context, query_page_context, figma_list_existing_frames, figma_get_variables

    ticket = _ticket_from_state(state)
    log = state.get("run_log", [])

    # ── 1. Design tokens (Gap 2 base) ───────────────────────────────────────
    ctx = json.loads(load_design_context.invoke({}))
    log.append(_log("explore", "design_context",
                    f"{len(ctx.get('components', []))} components, "
                    f"{len(ctx.get('colors', {}).get('tokens', {}))} color tokens, "
                    f"primary font: {ctx.get('fonts', {}).get('primary', '?')}"))

    # ── 2. Layer 3 — LLM routes ticket to page + component ──────────────────
    available_pages = _load_page_names()
    routing = _route_ticket_to_page(ticket, available_pages)
    target_page      = routing.get("page", "")
    target_component = routing.get("component", "")
    change_type      = routing.get("change_type", "")

    if routing.get("error"):
        log.append(_log("explore", "routing_failed", routing["error"], success=False))
    else:
        log.append(_log("explore", "routing",
                        f"page='{target_page}'  component='{target_component}'  "
                        f"change='{change_type}'"))

    # ── 3. ChromaDB lookup — direct by page_name first, semantic fallback ────
    page_context: dict         = {}
    page_layout_text: str      = ""
    page_screenshot_path: str  = ""
    section_context: dict      = {}

    best_page: dict = {}

    # Try direct lookup by exact name (fastest, most reliable after routing).
    if target_page:
        try:
            import chromadb
            chroma_dir = Path(__file__).parent / "chromadb_store"
            client     = chromadb.PersistentClient(path=str(chroma_dir))
            collection = client.get_collection("testops_pages")
            res = collection.get(ids=[target_page], include=["documents", "metadatas"])
            if res["metadatas"] and res["metadatas"][0]:
                meta = res["metadatas"][0]
                best_page = {
                    "page_name":  meta.get("page_name", target_page),
                    "page_title": meta.get("page_title", target_page),
                    "layout":     meta.get("layout", ""),
                    "url_path":   meta.get("url_path", ""),
                    "screenshot": meta.get("screenshot", ""),
                    "description": res["documents"][0] if res["documents"] else "",
                    "full_spec":  json.loads(meta.get("full_json", "{}")),
                    "relevance":  1.0,  # direct hit
                }
                log.append(_log("explore", "direct_lookup",
                                f"Direct ChromaDB hit for '{target_page}'"))
        except Exception as e:
            log.append(_log("explore", "direct_lookup_miss",
                            f"'{target_page}' not in ChromaDB ({e}) — falling back to semantic",
                            success=False))

    # Semantic fallback when direct lookup missed or routing gave no page.
    if not best_page:
        rag_query = (
            f"{target_component} {ticket.title}. {ticket.description[:300]}"
            if target_component else
            f"{ticket.title}. {ticket.description[:300]}"
        )
        rag_result = json.loads(query_page_context.invoke({
            "query": rag_query, "n_results": 2
        }))

        if "skipped" in rag_result:
            log.append(_log("explore", "page_rag_skipped", rag_result["skipped"]))
        else:
            pages = rag_result.get("pages", [])
            if pages:
                best_page = pages[0]
                log.append(_log("explore", "semantic_rag",
                                f"Semantic match: '{best_page.get('page_name')}' "
                                f"(relevance {best_page.get('relevance', 0):.2f})"))
            else:
                log.append(_log("explore", "page_rag",
                                "No matching page found — run vision_indexer.py first.",
                                success=False))

    # ── 4. Extract context from best page ────────────────────────────────────
    if best_page:
        full_spec = best_page.get("full_spec", {})
        page_context = full_spec

        # Gap 1 — screenshot path for vision input in generate_spec
        page_screenshot_path = best_page.get("screenshot", "")

        # Layer 2 — pinpoint the matching section inside main_content[]
        section_context = _extract_section(full_spec, target_component)
        if section_context:
            log.append(_log("explore", "section_match",
                            f"Section: '{section_context.get('section_name', '?')}' "
                            f"({section_context.get('component_type', '?')})"))

        # Gap 2 — enrich design_context with real observed colors/fonts
        ctx = _enrich_design_context(ctx, full_spec)
        if ctx.get("colors", {}).get("tokens"):
            log.append(_log("explore", "color_tokens",
                            f"tokens: {list(ctx['colors']['tokens'].keys())}"))

        # Build rich page_layout_text for the generate_spec prompt.
        lines = [
            f"## Page: {best_page.get('page_title', best_page.get('page_name', '?'))}",
            f"URL: {best_page.get('url_path', '')}",
            f"Layout: {best_page.get('layout', '')}",
            "",
            best_page.get("description", ""),
        ]
        # Append all sections so the LLM sees the full structure.
        for sec in full_spec.get("main_content", []):
            lines.append(
                f"\n### Section: {sec.get('section_name', '?')}  "
                f"[{sec.get('component_type', '?')} | {sec.get('position', '?')}]"
            )
            lines.append(sec.get("description", ""))
            subs = sec.get("sub_components", [])
            if subs:
                lines.append("  Sub-components: " + ", ".join(str(s) for s in subs))
        page_layout_text = "\n".join(lines)

    # ── 5. Figma MCP (optional) ──────────────────────────────────────────────
    existing_frames: list[dict] = []
    existing_styles: dict = {}
    file_key = os.getenv("FIGMA_FILE_KEY", "")

    if file_key:
        frames_res = json.loads(figma_list_existing_frames.invoke({"file_key": file_key}))
        if "skipped" in frames_res:
            log.append(_log("explore", "mcp_skipped", frames_res["skipped"]))
        else:
            existing_frames = frames_res.get("frames", [])
            log.append(_log("explore", "mcp_frames", f"{len(existing_frames)} existing frames"))
            vars_res = json.loads(figma_get_variables.invoke({"file_key": file_key}))
            if "skipped" not in vars_res:
                existing_styles = vars_res
                log.append(_log("explore", "mcp_variables", "fetched"))
    else:
        log.append(_log("explore", "mcp_skipped",
                        "FIGMA_FILE_KEY not set — designing on a fresh file."))

    return {
        "design_context":       ctx,
        "page_context":         page_context,
        "page_layout_text":     page_layout_text,
        "target_page":          target_page,
        "target_component":     target_component,
        "page_screenshot_path": page_screenshot_path,
        "section_context":      section_context,
        "figma_file_key":       file_key,
        "existing_frames":      existing_frames,
        "existing_styles":      existing_styles,
        "current_node":         "explore_design_system",
        "run_log":              log,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: generate_spec
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_json_block(text: str) -> str:
    """Pull the first ```json ... ``` block out of an LLM response.
    Falls back to the whole text if no fence is present."""
    m = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    return (m.group(1) if m else text).strip()


# ── Section-by-section generation ─────────────────────────────────────────────

_SECTION_EXTRACT_SYSTEM = (
    "You analyze web application screenshots and extract their complete visual "
    "structure as structured JSON. Output ONLY a ```json block — no prose."
)

_SECTION_FIGMA_SYSTEM = """You generate Figma JSON for a single UI section of a dashboard.
Output ONLY a ```json block containing ONE FRAME DesignNode (width=1440).

Rules:
- TEXT nodes MUST have: text (non-empty string), fontSize (int), fontFamily (string)
- RECT for backgrounds, dividers, badges, colored cells, row separators
- IMAGE_PLACEHOLDER ONLY for actual charts/data-visualisations
- COMPONENT_REF is FORBIDDEN — build everything with FRAME/RECT/TEXT
- Use ALL text strings provided in the section — never skip any
- Tables: header FRAME with TEXT per column + one child FRAME per data row with TEXT per cell
- Nav bars: one child FRAME per tab, TEXT for label, RECT for active underline
- Metric cards: one child FRAME per card with label TEXT + value TEXT
- Buttons: FRAME with TEXT label + RECT background
"""


def _crop_screenshot_strips(png_path: Path, strip_height: int = 900) -> list[bytes]:
    """Cut a tall full-page screenshot into 900px strips.
    Returns list of PNG bytes, one per strip. Falls back to the full image if
    Pillow is not installed."""
    try:
        from PIL import Image
        import io
        img = Image.open(png_path)
        w, h = img.size
        strips: list[bytes] = []
        for top in range(0, h, strip_height):
            box = (0, top, w, min(top + strip_height, h))
            crop = img.crop(box)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            strips.append(buf.getvalue())
        return strips
    except Exception:
        # Pillow not available — return the full image as one strip
        return [png_path.read_bytes()]


def _extract_strip(strip_bytes: bytes, strip_index: int,
                   page_description: str, position_offset: int,
                   page_name: str = "") -> list[dict]:
    """Run the vision extraction on one screenshot strip.
    Returns a (possibly empty) list of section dicts."""
    try:
        b64 = base64.b64encode(strip_bytes).decode("utf-8")
    except Exception:
        return []

    page_hint = f'This is the "{page_name}" page. ' if page_name else ""
    ctx_line = f"Page context: {page_description[:200]}\n" if page_description else ""
    prompt = (
        f"{page_hint}{ctx_line}"
        f"This is strip {strip_index + 1} of a tall dashboard screenshot "
        f"(vertical slice starting ~{position_offset}px from the top of the page).\n\n"
        "Extract EVERY UI section visible in THIS strip.\n"
        "Output ONLY a ```json block — an ARRAY of section objects:\n"
        "[\n"
        "  {\n"
        '    "name": "UniqueSectionNamePascalCase",\n'
        '    "type": "nav_bar|header|metric_cards|tab_bar|data_table|toolbar|footer|other",\n'
        f'    "position": {position_offset + 1},\n'
        '    "height_px": 80,\n'
        '    "all_text": ["every", "visible", "text", "string", "verbatim"],\n'
        '    "background_color": "#ffffff",\n'
        '    "structure_notes": "brief layout note"\n'
        "  }\n"
        "]\n\n"
        "CRITICAL:\n"
        "- Copy EVERY visible text exactly — column headers, ALL cell values, "
        "button labels, badge text, numbers, dates, names, status labels.\n"
        "- For data tables: all_text MUST list ALL column header names AND "
        "every visible cell value in every row.\n"
        "- For nav bars: list every tab name; mark the active one with '(active)'.\n"
        "- height_px = estimated pixel height of this section in this strip.\n"
        "- Output an empty array [] if this strip is blank/empty.\n"
        "- IMPORTANT: describe what you SEE — do not infer page type from "
        "labels like 'Create Experiment'. A button saying 'Create Experiment' "
        "is just a BUTTON inside a header, not a wizard step.\n"
        "- Do NOT paraphrase — exact text only."
    )

    human_content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {
            "url": f"data:image/png;base64,{b64}", "detail": "high"}},
    ]
    try:
        r = _get_vision_llm(temperature=0.0).invoke(
            [SystemMessage(content=_SECTION_EXTRACT_SYSTEM),
             HumanMessage(content=human_content)]
        )
        raw = _extract_json_block(r.content).strip()
        # The prompt asks for an array at the top level.
        data = json.loads(raw)
        if isinstance(data, dict):
            data = data.get("sections", [])
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _extract_page_content(png_path: Path, page_description: str = "") -> dict:
    """Vision pass 1: extract every section + verbatim text from screenshot.

    Cuts full-page screenshots into 900px strips so the vision model sees
    every section clearly, including tables below the fold.

    Returns {"page_title": str, "sections": [{name, type, position, height_px,
    all_text, background_color, structure_notes}]}
    """
    strips = _crop_screenshot_strips(png_path)

    all_sections: list[dict] = []
    page_title = png_path.stem.replace("_", " ").title()
    page_name  = page_title   # human-readable hint for the vision model
    position_offset = 0

    for i, strip_bytes in enumerate(strips):
        sections = _extract_strip(strip_bytes, i, page_description,
                                  position_offset, page_name=page_name)
        for sec in sections:
            sec["position"] = position_offset + sec.get("position", i + 1)
        all_sections.extend(sections)
        position_offset += 900   # each strip is 900px

    # Deduplicate sections with identical names (same section can span strip boundary)
    seen: set[str] = set()
    unique: list[dict] = []
    for sec in all_sections:
        key = sec.get("name", "")
        if key and key in seen:
            # Merge all_text into the first occurrence
            for prev in unique:
                if prev.get("name") == key:
                    prev_texts = set(prev.get("all_text", []))
                    for t in sec.get("all_text", []):
                        if t not in prev_texts:
                            prev.setdefault("all_text", []).append(t)
                            prev_texts.add(t)
                    break
            continue
        seen.add(key)
        unique.append(sec)

    return {"page_title": page_title, "sections": unique}


def _is_target_section(section: dict, target_component: str) -> bool:
    """True if this section is the one the ticket changes."""
    if not target_component:
        return False
    blob = " ".join([
        section.get("name", ""),
        section.get("type", ""),
        section.get("structure_notes", ""),
        " ".join(section.get("all_text", [])[:10]),
    ]).lower()
    words = [w for w in target_component.lower().split() if len(w) > 2]
    return bool(words) and sum(1 for w in words if w in blob) >= max(1, len(words) // 2)


def _generate_section_figma(
    section: dict,
    ticket: "TicketSlim",
    design_ctx: dict,
    is_target: bool,
) -> dict | None:
    """Pass 2: generate one Figma FRAME node for a single section."""
    llm = _AsimovChat(temperature=0.1, max_tokens=3000)

    color_tokens = design_ctx.get("colors", {}).get("tokens", {})
    palette      = design_ctx.get("colors", {}).get("palette", [])[:8]
    primary_font = design_ctx.get("fonts", {}).get("primary", "Poppins")

    # Fallback: if no tokens in design_context, use known TestOps brand colors.
    if not color_tokens:
        color_tokens = {
            "primary":    "#F5E003",   # TestOps yellow
            "background": "#ffffff",
            "surface":    "#F5F5F5",
            "text":       "#1A1A1A",
            "border":     "#E0E0E0",
            "badge_warn": "#FFF3CD",
            "success":    "#28A745",
        }
    if not palette:
        palette = list(color_tokens.values())

    change_block = ""
    if is_target:
        acs = "\n".join(f"  - {a}" for a in ticket.acceptance_criteria)
        change_block = (
            "\n## TICKET CHANGE — apply to THIS section only\n"
            f"**{ticket.id}: {ticket.title}**\n"
            f"{ticket.description}\n\n"
            f"Acceptance criteria:\n{acs}\n"
            "Add the new element(s) described above into this section's Figma nodes.\n"
        )

    all_text = section.get("all_text", [])
    height   = section.get("height_px", 100)
    prompt = (
        f"Section name  : {section.get('name', 'Section')}\n"
        f"Section type  : {section.get('type', 'other')}\n"
        f"Width         : 1440px\n"
        f"Height        : {height}px\n"
        f"Background    : {section.get('background_color', '#ffffff')}\n"
        f"Layout notes  : {section.get('structure_notes', '')}\n\n"
        f"ALL TEXT VISIBLE IN THIS SECTION (include every string — zero omissions):\n"
        f"{json.dumps(all_text, indent=2)}\n\n"
        f"Design tokens:\n"
        f"  Color tokens : {json.dumps(color_tokens)}\n"
        f"  Palette      : {palette}\n"
        f"  Primary font : {primary_font}\n"
        f"{change_block}\n"
        f"Output ONE ```json FRAME node. width=1440, height={height}.\n"
        f"Include every text string listed above. COMPONENT_REF is forbidden."
    )

    try:
        r = llm.invoke([SystemMessage(content=_SECTION_FIGMA_SYSTEM),
                        HumanMessage(content=prompt)])
        node = json.loads(_extract_json_block(r.content))
        node["width"]  = 1440
        node.setdefault("height", height)
        node.setdefault("name", section.get("name", "Section"))
        return node
    except Exception:
        return None


def _generate_spec_single_shot(state: dict) -> dict:
    """Fallback: single LLM call for the whole page (no screenshot available)."""
    llm = _get_llm()
    ticket               = _ticket_from_state(state)
    ctx                  = state.get("design_context", {})
    existing             = state.get("existing_frames", [])
    page_layout_text     = state.get("page_layout_text", "")
    target_component     = state.get("target_component", "")
    page_screenshot_path = state.get("page_screenshot_path", "")
    section_context      = state.get("section_context", {})
    retries              = state.get("spec_retries", 0)
    log                  = state.get("run_log", [])

    compact_ctx = {
        "colors":         ctx.get("colors", {}),
        "fonts":          ctx.get("fonts", {}),
        "components":     ctx.get("components", [])[:40],
        "elements":       ctx.get("elements", [])[:20],
        "layout_pattern": ctx.get("layout_pattern", ""),
        "ui_libraries":   ctx.get("ui_libraries", []),
        "conventions":    ctx.get("conventions", {}),
    }

    existing_section = ""
    if existing:
        existing_section = (
            "\n## Existing frames in this Figma file (do NOT duplicate):\n"
            + "\n".join(f"- {f.get('name', '?')}" for f in existing[:20])
        )

    # ── Layer 2: pinpoint the target component ────────────────────────────────
    section_block = ""
    if section_context:
        section_block = f"""
## TARGET COMPONENT (the ONLY thing you are changing)
Section: {section_context.get('section_name', target_component)}
Type:     {section_context.get('component_type', '?')}
Position: {section_context.get('position', '?')}
Current description: {section_context.get('description', '')}
Sub-components: {', '.join(str(s) for s in section_context.get('sub_components', []))}
Approximate size: {section_context.get('approximate_size', '?')}

Apply ONLY the ticket changes to this section. All other sections stay identical.
"""
    elif target_component:
        section_block = (
            f"\n## TARGET COMPONENT: {target_component}\n"
            "Apply ONLY the ticket changes to this component. "
            "All other sections stay identical.\n"
        )

    # ── Page context block ────────────────────────────────────────────────────
    if page_layout_text:
        page_section = f"""
## EXISTING PAGE LAYOUT (from live TestOps screenshot)
{page_layout_text[:4000]}
{section_block}
CRITICAL RULES:
1. Reproduce the FULL PAGE — every section listed above must appear.
2. Keep everything NOT in the ticket IDENTICAL to the existing layout.
3. Apply ticket changes ONLY to the TARGET COMPONENT above.
4. Canvas must be 1440x900.
"""
    else:
        page_section = (
            "\n## Page context\nNo existing layout in ChromaDB. "
            "Designing from scratch using design system tokens only.\n"
            + section_block
        )

    prompt = f"""Design this screen.

**{ticket.id}: {ticket.title}**
{ticket.description}

**Acceptance Criteria:**
{chr(10).join(f'- {ac}' for ac in ticket.acceptance_criteria)}
{page_section}
## Design system tokens (use ONLY these):
```json
{json.dumps(compact_ctx, indent=2)[:2500]}
```
{existing_section}

Emit one ```json fenced block with a single DesignSpec object. No prose.
"""

    # ── Gap 1: build vision message — attach screenshot PNG if available ───────
    png_path = Path(page_screenshot_path) if page_screenshot_path else None
    if png_path and png_path.exists():
        try:
            b64 = base64.b64encode(png_path.read_bytes()).decode("utf-8")
            human_content = [
                {"type": "text",      "text": prompt},
                {"type": "image_url", "image_url": {
                    "url":    f"data:image/png;base64,{b64}",
                    "detail": "high",
                }},
            ]
            human_msg = HumanMessage(content=human_content)
            log.append(_log("generate_spec", "vision_image",
                            f"Attached screenshot: {png_path.name}"))
        except Exception as e:
            log.append(_log("generate_spec", "vision_image_failed", str(e), success=False))
            human_msg = HumanMessage(content=prompt)
    else:
        if page_screenshot_path:
            log.append(_log("generate_spec", "vision_image_missing",
                            f"PNG not found: {page_screenshot_path}", success=False))
        human_msg = HumanMessage(content=prompt)

    # Use vision LLM when image is attached, regular LLM otherwise.
    active_llm = _get_vision_llm() if isinstance(human_msg.content, list) else llm
    messages = [SystemMessage(content=FIGMA_SYSTEM_PROMPT), human_msg]
    response = active_llm.invoke(messages)
    raw = response.content

    # Dump raw for diagnostics (matches dev-agent's pattern)
    try:
        (Path(__file__).parent / "_last_spec_output.txt").write_text(raw, encoding="utf-8")
    except Exception:
        pass

    spec_json_text = _extract_json_block(raw)

    try:
        spec_dict = json.loads(spec_json_text)
    except json.JSONDecodeError as e:
        log.append(_log("generate_spec", "parse_failed", str(e), success=False))
        return {
            "design_spec": None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log": log,
        }

    # Backfill required fields — spec_id is our internal hash, the LLM never
    # emits it so we always generate it here.
    raw = json.dumps(spec_dict, sort_keys=True).encode("utf-8")
    generated_id = hashlib.sha1(raw).hexdigest()[:12]
    spec_dict["spec_id"] = generated_id
    spec_dict.setdefault("ticket_id", ticket.id)
    spec_dict.setdefault("title", ticket.title)
    spec_dict.setdefault("description", ticket.description[:200])
    spec_dict.setdefault("notes", [])

    try:
        spec = DesignSpec(**spec_dict)
    except Exception as e:
        log.append(_log("generate_spec", "schema_invalid", str(e)[:200], success=False))
        return {
            "design_spec": None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log": log,
        }

    # Enforce 1440×900 canvas — LLM sometimes uses screenshot dimensions instead.
    canvas = spec.canvas
    if canvas.width != 1440 or canvas.height != 900:
        log.append(_log("generate_spec", "canvas_fixed",
                        f"Corrected canvas from {canvas.width}x{canvas.height} → 1440x900"))
        spec_dict["canvas"]["width"]  = 1440
        spec_dict["canvas"]["height"] = 900
        spec = DesignSpec(**spec_dict)

    total_nodes = _count_nodes(spec.canvas)
    text_nodes  = _count_text_nodes(spec.canvas)

    # Reject specs that are too sparse — LLM built skeletons without content.
    if text_nodes < 10:
        msg = (f"Spec rejected: only {text_nodes} TEXT nodes (need ≥10). "
               f"LLM built empty skeleton — retrying.")
        log.append(_log("generate_spec", "sparse_rejected", msg, success=False))
        return {
            "design_spec":  None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log":      log,
        }

    log.append(_log("generate_spec", "ok",
                    f"{total_nodes} node(s), {text_nodes} TEXT, "
                    f"canvas={spec.canvas.width}x{spec.canvas.height}"))
    return {
        "design_spec": spec.model_dump(),
        "current_node": "generate_spec",
        "run_log": log,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: generate_spec  (section-by-section)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_spec_node(state: dict) -> dict:
    """Three-pass section-by-section page generation.

    Pass 1 — vision LLM reads the screenshot and extracts every section with
             verbatim text content (column names, cell values, labels, etc.)
    Pass 2 — for each section a focused LLM call builds its Figma FRAME JSON,
             applying the ticket change only to the matching section.
    Pass 3 — all section FRAMEs are assembled into one 1440-wide DesignSpec.

    Falls back to single-shot generation when no screenshot is available.
    """
    ticket               = _ticket_from_state(state)
    page_screenshot_path = state.get("page_screenshot_path", "")
    page_layout_text     = state.get("page_layout_text", "")
    target_component     = state.get("target_component", "")
    ctx                  = state.get("design_context", {})
    retries              = state.get("spec_retries", 0)
    log                  = state.get("run_log", [])

    png_path = Path(page_screenshot_path) if page_screenshot_path else None

    # ── Pass 1: extract page structure from screenshot ─────────────────────────
    if not (png_path and png_path.exists()):
        if page_screenshot_path:
            log.append(_log("generate_spec", "screenshot_missing",
                            f"Not found: {page_screenshot_path}", success=False))
        log.append(_log("generate_spec", "fallback",
                        "No screenshot — using single-shot generation"))
        return _generate_spec_single_shot(state)

    log.append(_log("generate_spec", "extracting",
                    f"Vision pass 1 — {png_path.name}"))
    extracted = _extract_page_content(png_path, page_layout_text)

    if extracted.get("error"):
        log.append(_log("generate_spec", "extract_error",
                        extracted["error"], success=False))

    sections = extracted.get("sections", [])
    if not sections:
        log.append(_log("generate_spec", "extract_empty",
                        "No sections returned — falling back to single-shot",
                        success=False))
        return _generate_spec_single_shot(state)

    names_preview = ", ".join(s.get("name", "?") for s in sections[:8])
    log.append(_log("generate_spec", "extracted",
                    f"{len(sections)} sections: {names_preview}"))

    # ── Pass 2: generate each section individually ─────────────────────────────
    section_nodes: list[dict] = []
    target_hit = False

    for i, section in enumerate(sections):
        is_target = _is_target_section(section, target_component)
        if is_target:
            target_hit = True

        node = _generate_section_figma(section, ticket, ctx, is_target)

        flag = " [MODIFIED]" if is_target else ""
        if node:
            section_nodes.append(node)
            log.append(_log("generate_spec", f"section_{i+1}",
                            f"{section.get('name','?')} "
                            f"({section.get('type','?')}){flag}"))
        else:
            log.append(_log("generate_spec", f"section_{i+1}_failed",
                            f"{section.get('name','?')} failed — skipped",
                            success=False))

    if not target_hit and target_component:
        log.append(_log("generate_spec", "target_miss",
                        f"No section matched '{target_component}' — "
                        "ticket change may not be visible", success=False))

    if not section_nodes:
        log.append(_log("generate_spec", "all_sections_failed",
                        "All sections failed", success=False))
        return {
            "design_spec":  None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log":      log,
        }

    # ── Pass 3: assemble — stamp explicit x/y on every section ───────────────
    # Do NOT rely on layout=VERTICAL (plugin may not honour auto-layout).
    # Give each section an absolute Y position so nothing overlaps.
    y_offset = 0
    for node in section_nodes:
        node["x"] = 0
        node["y"] = y_offset
        y_offset += node.get("height", 100)

    total_height = y_offset
    canvas = {
        "type":     "FRAME",
        "name":     f"{extracted.get('page_title', ticket.title)} — {ticket.id}",
        "width":    1440,
        "height":   max(total_height, 900),
        "layout":   "NONE",
        "padding":  0,
        "gap":      0,
        "fill":     "#ffffff",
        "children": section_nodes,
    }

    raw_bytes = json.dumps(canvas, sort_keys=True).encode("utf-8")
    spec_dict = {
        "spec_id":     hashlib.sha1(raw_bytes).hexdigest()[:12],
        "ticket_id":   ticket.id,
        "title":       ticket.title,
        "description": ticket.description[:200],
        "notes": [
            f"Section-by-section: {len(section_nodes)}/{len(sections)} sections",
            f"Target component: {target_component or 'not specified'}",
            f"Screenshot: {png_path.name}",
        ],
        "canvas": canvas,
    }

    try:
        spec = DesignSpec(**spec_dict)
    except Exception as e:
        log.append(_log("generate_spec", "schema_invalid",
                        str(e)[:200], success=False))
        return {
            "design_spec":  None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log":      log,
        }

    total_nodes = _count_nodes(spec.canvas)
    text_nodes  = _count_text_nodes(spec.canvas)

    if text_nodes < 10:
        log.append(_log("generate_spec", "sparse_rejected",
                        f"Only {text_nodes} TEXT nodes across {len(section_nodes)} sections — "
                        "retrying", success=False))
        return {
            "design_spec":  None,
            "spec_retries": retries + 1,
            "current_node": "generate_spec",
            "run_log":      log,
        }

    try:
        (Path(__file__).parent / "_last_spec_output.txt").write_text(
            json.dumps(spec_dict, indent=2), encoding="utf-8")
    except Exception:
        pass

    log.append(_log("generate_spec", "ok",
                    f"{total_nodes} nodes, {text_nodes} TEXT, "
                    f"{len(section_nodes)} sections, "
                    f"canvas={spec.canvas.width}x{spec.canvas.height}"))
    return {
        "design_spec":  spec.model_dump(),
        "current_node": "generate_spec",
        "run_log":      log,
    }


def _count_nodes(node: DesignNode | dict) -> int:
    if isinstance(node, dict):
        n = 1
        for c in node.get("children", []) or []:
            n += _count_nodes(c)
        return n
    n = 1
    for c in node.children or []:
        n += _count_nodes(c)
    return n


def _count_text_nodes(node: DesignNode | dict) -> int:
    if isinstance(node, dict):
        n = 1 if node.get("type") == "TEXT" else 0
        for c in node.get("children", []) or []:
            n += _count_text_nodes(c)
        return n
    n = 1 if node.type == "TEXT" else 0
    for c in node.children or []:
        n += _count_text_nodes(c)
    return n


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: submit_to_plugin
# ═══════════════════════════════════════════════════════════════════════════════

def submit_to_plugin_node(state: dict) -> dict:
    from tools import submit_spec_to_plugin

    spec = state.get("design_spec")
    log = state.get("run_log", [])

    if not spec:
        log.append(_log("submit_to_plugin", "skip",
                        "No spec to submit (generate_spec failed).", success=False))
        return {"current_node": "submit_to_plugin", "run_log": log}

    res = json.loads(submit_spec_to_plugin.invoke({"spec_json": json.dumps(spec)}))
    if res.get("error"):
        log.append(_log("submit_to_plugin", "error", res["error"], success=False))
        return {
            "error": res["error"],
            "current_node": "submit_to_plugin",
            "run_log": log,
        }

    sid = res.get("spec_id", "")
    log.append(_log("submit_to_plugin", "submitted", f"spec_id={sid}"))
    return {
        "spec_id": sid,
        "current_node": "submit_to_plugin",
        "run_log": log,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: verify_and_attach_url
# ═══════════════════════════════════════════════════════════════════════════════

def verify_and_attach_url_node(state: dict) -> dict:
    """Wait for the plugin to ack, then patch the Figma URL onto the ticket."""
    from tools import wait_for_plugin_ack, update_figma_ticket_status

    sid = state.get("spec_id", "")
    ticket = _ticket_from_state(state)
    planning_file = state.get("planning_file", "")
    log = state.get("run_log", [])

    if not sid:
        log.append(_log("verify", "skip", "No spec_id (submit failed).", success=False))
        return {"current_node": "verify_and_attach_url", "run_log": log}

    timeout = int(os.getenv("FIGMA_PLUGIN_TIMEOUT", "180"))
    res = json.loads(wait_for_plugin_ack.invoke({
        "spec_id": sid, "timeout_seconds": timeout,
    }))

    if res.get("error"):
        log.append(_log("verify", "timeout", res["error"], success=False))
        return {
            "plugin_ack": False,
            "error": res["error"],
            "current_node": "verify_and_attach_url",
            "run_log": log,
        }

    url = res.get("figma_url", "")
    # Patch URL onto the ticket so the Dev Agent can read it later.
    if url:
        update_figma_ticket_status.invoke({
            "filename": planning_file,
            "ticket_id": ticket.id,
            "status": "In Progress",   # leave In Progress; close_ticket marks Done
            "figma_url": url,
        })

    log.append(_log("verify", "ack", f"url={url[:80] or 'none'}", success=bool(url)))
    return {
        "figma_url": url,
        "plugin_ack": bool(url),
        "plugin_output": res,
        "current_node": "verify_and_attach_url",
        "run_log": log,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: close_ticket
# ═══════════════════════════════════════════════════════════════════════════════

def close_ticket_node(state: dict) -> dict:
    from tools import update_figma_ticket_status, save_figma_run_log

    ticket = _ticket_from_state(state)
    planning_file = state.get("planning_file", "")
    figma_url = state.get("figma_url", "")
    plugin_ack = state.get("plugin_ack", False)
    log = state.get("run_log", [])

    # Only mark Done if the plugin actually produced a frame.
    new_status = "Done" if plugin_ack else "In Progress"
    update_figma_ticket_status.invoke({
        "filename": planning_file,
        "ticket_id": ticket.id,
        "status": new_status,
        "figma_url": figma_url,
    })
    log.append(_log("close_ticket", "status", f"{ticket.id} → {new_status}"))

    summary = {
        "ticket_id": ticket.id,
        "ticket_title": ticket.title,
        "figma_url": figma_url,
        "plugin_ack": plugin_ack,
        "spec_retries": state.get("spec_retries", 0),
        "final_status": new_status,
    }
    save_res = json.loads(save_figma_run_log.invoke({
        "ticket_id": ticket.id,
        "run_log": [e if isinstance(e, dict) else e.model_dump() for e in log],
        "summary": summary,
    }))
    log.append(_log("close_ticket", "audit_log", f"Saved {save_res.get('file', '?')}"))

    return {"done": True, "current_node": "close_ticket", "run_log": log}
