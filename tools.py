"""Tools for the Figma Agent.

Four categories:
  1. Planning IO         — read tickets from the shared planning JSON and
                           update their status (same schema as dev-agent).
  2. Screenshot RAG      — query the ChromaDB collection of page descriptions
                           built by vision_indexer.py. Returns the full layout
                           description of the most relevant page for a ticket.
  3. Figma READ (MCP)    — pull existing frames/styles/variables from a
                           Figma file via the official Dev Mode MCP. Used
                           only when FIGMA_FILE_KEY is set. Gracefully
                           no-ops if MCP is unreachable.
  4. Plugin bridge       — submit a DesignSpec to the local spec_queue
                           HTTP server, and poll for the plugin's ack +
                           resulting Figma URL.

Kept small on purpose. The LLM lives in nodes.py; here we only do IO.
"""

from __future__ import annotations
import os
import json
import time
import hashlib
import httpx
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from langchain_core.tools import tool

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

BRIDGE_URL          = os.getenv("FIGMA_BRIDGE_URL", "http://127.0.0.1:7878")
PLANNING_DIR        = Path(os.getenv("PLANNING_DIR", Path(__file__).parent.parent / "planning-agent" / "output"))
DESIGN_CONTEXT_PATH = Path(__file__).parent / "design_context.json"
CHROMA_DIR          = Path(__file__).parent / "chromadb_store"
CHROMA_COLLECTION   = "testops_pages"


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Planning IO — identical contract to dev-agent/tools.py so a hybrid
#    figma+dev ticket looks the same to both agents.
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def get_next_figma_ticket(filename: str) -> str:
    """Return the next ticket from `planning-agent/output/<filename>` that
    has a figma/design label and status 'To Do'. Returns {"message": ...}
    if none is available."""
    path = PLANNING_DIR / filename
    if not path.exists():
        return json.dumps({"message": f"Planning file not found: {path}"})

    data = json.loads(path.read_text(encoding="utf-8"))
    tickets = data.get("tickets", data) if isinstance(data, dict) else data

    design_labels = {"figma", "design", "ux"}
    for t in tickets:
        status = t.get("status", "To Do")
        labels = {l.lower() for l in t.get("labels", [])}
        if status == "To Do" and labels & design_labels:
            return json.dumps(t)

    return json.dumps({"message": "No design-labelled 'To Do' tickets left."})


@tool
def update_figma_ticket_status(filename: str, ticket_id: str, status: str,
                                figma_url: str = "") -> str:
    """Patch a ticket's status (and optional figma_url) in-place."""
    path = PLANNING_DIR / filename
    if not path.exists():
        return json.dumps({"error": f"Planning file not found: {path}"})

    data = json.loads(path.read_text(encoding="utf-8"))
    tickets = data.get("tickets", data) if isinstance(data, dict) else data

    for t in tickets:
        if t.get("id") == ticket_id:
            t["status"] = status
            if figma_url:
                t["figma_url"] = figma_url
            break
    else:
        return json.dumps({"error": f"Ticket {ticket_id} not found."})

    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return json.dumps({"updated": True, "ticket_id": ticket_id, "status": status})


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Design context loader
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def load_design_context() -> str:
    """Return the auto-extracted UI design context (colors, fonts, components, layout).
    If the file is missing, return a minimal fallback so the agent still runs."""
    if DESIGN_CONTEXT_PATH.exists():
        return DESIGN_CONTEXT_PATH.read_text(encoding="utf-8")
    return json.dumps({
        "meta": {"generated_from": "fallback"},
        "colors":  {"tokens": {}, "palette": []},
        "fonts":   {"primary": "Inter", "all": ["Inter"]},
        "components": [], "elements": [],
        "layout_pattern": "Header + Main content + Footer",
        "locales": [],
        "conventions": {},
    })


# ═══════════════════════════════════════════════════════════════════════════════
# 2b. Screenshot RAG — query ChromaDB for the most relevant page description.
#
# Built by vision_indexer.py. If the collection doesn't exist yet (indexer
# hasn't been run), returns a graceful "not indexed" message so the agent
# still runs — it just won't have page context.
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def query_page_context(query: str, n_results: int = 2) -> str:
    """Semantic search over the TestOps page layout descriptions indexed by
    vision_indexer.py. Returns the best-matching page(s) as JSON so the
    Figma Agent's generate_spec node can use the real page layout.

    Args:
        query: natural-language description of what page/component to find
               (e.g. "experiment results page with Average Metric card")
        n_results: how many pages to return (1-3, default 2)
    """
    try:
        import chromadb
    except ImportError:
        return json.dumps({"skipped": "chromadb not installed — run: pip install chromadb"})

    if not CHROMA_DIR.exists():
        return json.dumps({
            "skipped": "ChromaDB not found. Run vision_indexer.py first to index page screenshots."
        })

    try:
        client     = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(CHROMA_COLLECTION)
    except Exception as e:
        return json.dumps({"skipped": f"Collection '{CHROMA_COLLECTION}' not found: {e}. "
                                       "Run vision_indexer.py first."})

    try:
        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count()),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        return json.dumps({"skipped": f"Query failed: {e}"})

    pages = []
    for i, meta in enumerate(results["metadatas"][0]):
        full_json_str = meta.get("full_json", "{}")
        try:
            full_desc = json.loads(full_json_str)
        except Exception:
            full_desc = {}
        pages.append({
            "page_name":     meta.get("page_name", "?"),
            "page_title":    meta.get("page_title", "?"),
            "layout":        meta.get("layout", ""),
            "url_path":      meta.get("url_path", ""),
            "screenshot":    meta.get("screenshot", ""),
            "relevance":     round(1 - results["distances"][0][i], 3),
            "description":   results["documents"][0][i],
            "full_spec":     full_desc,
        })

    return json.dumps({"pages": pages, "query": query})


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Figma READ via Dev Mode MCP (optional — only if FIGMA_FILE_KEY is set).
#
# The official Figma Dev Mode MCP runs on http://127.0.0.1:3845/mcp when the
# user clicks "Enable Dev Mode MCP Server" in Figma desktop. We hit it via a
# plain JSON-RPC POST — no fancy MCP client needed.
# ═══════════════════════════════════════════════════════════════════════════════

FIGMA_MCP_URL = os.getenv("FIGMA_MCP_URL", "http://127.0.0.1:3845/mcp")


def _call_mcp(method: str, params: dict) -> dict:
    """Best-effort MCP JSON-RPC call. Returns {} on any failure so the
    calling node can log 'skipped' and keep going."""
    try:
        with httpx.Client(timeout=10) as c:
            r = c.post(FIGMA_MCP_URL, json={
                "jsonrpc": "2.0", "id": 1, "method": method, "params": params,
            })
        if r.status_code != 200:
            return {"error": f"MCP HTTP {r.status_code}"}
        return r.json().get("result") or {}
    except Exception as e:
        return {"error": f"MCP unreachable: {e}"}


@tool
def figma_list_existing_frames(file_key: str) -> str:
    """List top-level frames in the given Figma file via the Dev Mode MCP.
    Returns [{name, node_id}] or {"skipped": reason} if MCP is not running."""
    if not file_key:
        return json.dumps({"skipped": "No FIGMA_FILE_KEY configured — assuming fresh file."})

    result = _call_mcp("tools/call", {
        "name": "get_file",
        "arguments": {"file_key": file_key},
    })
    if "error" in result:
        return json.dumps({"skipped": result["error"]})

    # Result shape varies by MCP version; we normalise to a flat list.
    content = result.get("content") or result
    frames: list[dict] = []
    for page in (content.get("document", {}).get("children") or []):
        for node in (page.get("children") or []):
            if node.get("type") in ("FRAME", "COMPONENT"):
                frames.append({"name": node.get("name", "?"), "node_id": node.get("id", "?")})
    return json.dumps({"frames": frames[:50], "file_key": file_key})


@tool
def figma_get_variables(file_key: str) -> str:
    """Pull design variables (color/typography tokens) from an existing Figma file."""
    if not file_key:
        return json.dumps({"skipped": "No FIGMA_FILE_KEY configured."})
    result = _call_mcp("tools/call", {
        "name": "get_variables",
        "arguments": {"file_key": file_key},
    })
    if "error" in result:
        return json.dumps({"skipped": result["error"]})
    return json.dumps(result)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Plugin bridge — submit spec, poll for ack + URL.
# ═══════════════════════════════════════════════════════════════════════════════

def _spec_id(spec: dict) -> str:
    """Stable 12-char hash of the spec JSON so the plugin can ack by id."""
    raw = json.dumps(spec, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


@tool
def submit_spec_to_plugin(spec_json: str) -> str:
    """POST the design spec to the local bridge. The Figma plugin polls the
    bridge and materialises the spec as real Figma nodes. Returns {spec_id}."""
    try:
        spec = json.loads(spec_json)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid spec JSON: {e}"})

    sid = spec.get("spec_id") or _spec_id(spec)
    spec["spec_id"] = sid

    try:
        with httpx.Client(timeout=10) as c:
            r = c.post(f"{BRIDGE_URL}/spec", json=spec)
        if r.status_code != 200:
            return json.dumps({"error": f"Bridge HTTP {r.status_code}: {r.text[:200]}"})
    except Exception as e:
        return json.dumps({"error": f"Bridge unreachable at {BRIDGE_URL}: {e}. "
                                     "Run: python spec_queue.py"})

    return json.dumps({"submitted": True, "spec_id": sid})


@tool
def wait_for_plugin_ack(spec_id: str, timeout_seconds: int = 120) -> str:
    """Poll the bridge every 2s until the plugin posts an ack for this spec
    (i.e. it finished materialising the frame and reported back a URL).
    Times out with {"error": "timeout"} if the plugin isn't running."""
    deadline = time.time() + timeout_seconds
    last_err = "unknown"
    while time.time() < deadline:
        try:
            with httpx.Client(timeout=5) as c:
                r = c.get(f"{BRIDGE_URL}/result/{spec_id}")
            if r.status_code == 200:
                payload = r.json()
                if payload.get("ready"):
                    return json.dumps(payload)
            else:
                last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)
        time.sleep(2)
    return json.dumps({
        "error": f"timeout after {timeout_seconds}s (last: {last_err}). "
                 "Is the Figma plugin running in your Figma desktop?",
    })


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Audit log save
# ═══════════════════════════════════════════════════════════════════════════════

@tool
def save_figma_run_log(ticket_id: str, run_log: list, summary: dict) -> str:
    """Write the per-ticket audit log to figma-agent/output/."""
    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{ticket_id}_figma_run.json"
    out_file.write_text(
        json.dumps({"summary": summary, "log": run_log}, indent=2),
        encoding="utf-8",
    )
    return json.dumps({"saved": True, "file": str(out_file)})


TOOLS = [
    get_next_figma_ticket,
    update_figma_ticket_status,
    load_design_context,
    query_page_context,
    figma_list_existing_frames,
    figma_get_variables,
    submit_spec_to_plugin,
    wait_for_plugin_ack,
    save_figma_run_log,
]
