"""LangGraph state schema for the Figma Agent.

Mirrors dev-agent/schemas.py in shape so the two agents feel like siblings,
but the fields are design-oriented (frame spec, figma_url) instead of
code-oriented (file_changes, lint_passed).
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Optional, Literal, Any
from datetime import datetime


# ── Ticket (identical shape to dev-agent's TicketSlim) ────────────────────────

class TicketSlim(BaseModel):
    id:                  str
    type:                str
    title:               str
    description:         str
    acceptance_criteria: list[str] = Field(default_factory=list)
    labels:              list[str] = Field(default_factory=list)
    parent_id:           Optional[str] = None
    dependencies:        list[str]     = Field(default_factory=list)
    sprint:              Optional[int] = None
    status:              str           = "To Do"


# ── Ticket routing ────────────────────────────────────────────────────────────
#
# A ticket is "design-only" if it has a figma/design label but no ui/api
# label. A ticket is "hybrid" if it has both — we run the Figma Agent first,
# attach the resulting URL to the ticket, then the Dev Agent picks it up.

DESIGN_LABELS  = {"figma", "design", "ux"}
FRONTEND_LABELS = {"ui", "frontend", "react"}
BACKEND_LABELS  = {"api", "backend", "fastapi"}


def ticket_needs_figma(labels: list[str]) -> bool:
    return bool({l.lower() for l in labels} & DESIGN_LABELS)


def ticket_needs_dev(labels: list[str]) -> bool:
    lower = {l.lower() for l in labels}
    return bool(lower & (FRONTEND_LABELS | BACKEND_LABELS)) or "fullstack" in lower


# ── Design spec — what the LLM emits and the plugin consumes ──────────────────
#
# Kept intentionally narrow. Every field here must be something the Figma
# Plugin API can materialise with a single call. If the LLM wants to express
# something richer (a chart, a map), it falls back to a PLACEHOLDER rect
# with a label — we don't try to reproduce every possible UI on day one.

class DesignNode(BaseModel):
    """One node in the Figma tree. Recursive via `children`."""
    type:       Literal["FRAME", "TEXT", "RECT", "IMAGE_PLACEHOLDER", "COMPONENT_REF"]
    name:       str = ""
    # Layout
    width:      Optional[float] = None
    height:     Optional[float] = None
    x:          Optional[float] = None
    y:          Optional[float] = None
    layout:     Optional[Literal["VERTICAL", "HORIZONTAL", "NONE"]] = None
    padding:    Optional[float] = None
    gap:        Optional[float] = None
    # Visual
    fill:       Optional[str] = None    # hex, e.g. "#F5E003"
    stroke:     Optional[str] = None
    cornerRadius: Optional[float] = None
    # Text (only for type=TEXT)
    text:       Optional[str] = None
    fontSize:   Optional[float] = None
    fontWeight: Optional[int] = None
    fontFamily: Optional[str] = None
    textColor:  Optional[str] = None
    # Component reference (only for type=COMPONENT_REF)
    componentName: Optional[str] = None   # e.g. "Button", "AntD-Table"
    # Children (only for type=FRAME)
    children:   list["DesignNode"] = Field(default_factory=list)


class DesignSpec(BaseModel):
    """Top-level spec — the whole thing the plugin materialises as one frame."""
    spec_id:     str                                       # short hash, used by plugin to ack
    ticket_id:   str
    title:       str                                       # page/screen name
    description: str = ""
    canvas:      DesignNode                                # root FRAME
    notes:       list[str] = Field(default_factory=list)   # human-readable design notes


# ── Audit log entry ──────────────────────────────────────────────────────────

class LogEntry(BaseModel):
    timestamp: str   = Field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    node:      str   = ""
    action:    str   = ""
    detail:    str   = ""
    success:   bool  = True


# ── LangGraph agent state ─────────────────────────────────────────────────────

class FigmaAgentState(BaseModel):
    """Full state carried through every node."""

    # Ticket
    planning_file:     str                  = ""
    ticket:            Optional[TicketSlim] = None

    # Design context (loaded once from design_context.json)
    design_context:    dict                 = Field(default_factory=dict)

    # Screenshot RAG — page layout knowledge from vision_indexer.py
    # Populated by explore_design_system when a relevant page is found.
    page_context:      dict                 = Field(default_factory=dict)
    # Raw full-page description string fed directly into generate_spec prompt.
    page_layout_text:  str                  = ""

    # Layer 3 routing — LLM resolves ticket → (page, component) before RAG
    target_page:       str                  = ""   # exact page_name from pages.json / ChromaDB
    target_component:  str                  = ""   # e.g. "metric cards", "filter bar"

    # Gap 1 — path to matched screenshot PNG, fed as vision image to spec LLM
    page_screenshot_path: str               = ""

    # Layer 2 — section from full_spec.main_content matching target_component
    section_context:   dict                 = Field(default_factory=dict)

    # Existing-figma exploration (only if user configured FIGMA_FILE_KEY)
    figma_file_key:    str                  = ""
    existing_frames:   list[dict]           = Field(default_factory=list)   # {name, node_id, url}
    existing_styles:   dict                 = Field(default_factory=dict)   # tokens pulled via MCP

    # Spec
    design_spec:       Optional[DesignSpec] = None
    spec_id:           str                  = ""

    # Plugin result
    figma_url:         str                  = ""
    plugin_ack:        bool                 = False
    plugin_output:     dict                 = Field(default_factory=dict)

    # Retries
    spec_retries:      int                  = 0
    max_retries:       int                  = 2

    # Audit
    run_log:           list[LogEntry]       = Field(default_factory=list)
    messages:          list                 = Field(default_factory=list)

    # Human approval
    human_approved_spec: bool               = False

    # Status
    error:             str = ""
    current_node:      str = ""
    done:              bool = False
