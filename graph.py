"""LangGraph state machine for the Figma Agent.

Flow:
    pick_ticket
        → explore_design_system
        → generate_spec ⇄ (retry on parse/schema failure, up to max_retries)
        → submit_to_plugin
        → verify_and_attach_url
        → close_ticket → END

TypedDict state (same reasoning as dev-agent: bare dict schemas use a
single LastValue channel that silently drops keys a node didn't re-emit).

Human approval checkpoint (handled in main.py):
  - After generate_spec: user sees a summary of the spec before it's
    submitted to the Figma plugin.
"""

from __future__ import annotations
from typing import Any, Optional, TypedDict
from langgraph.graph import StateGraph, END

from nodes import (
    pick_ticket_node,
    explore_design_system_node,
    generate_spec_node,
    submit_to_plugin_node,
    verify_and_attach_url_node,
    close_ticket_node,
)


class FigmaState(TypedDict, total=False):
    planning_file:    str
    ticket:           Optional[Any]
    design_context:   dict
    page_context:         dict   # vision RAG result for the relevant page
    page_layout_text:     str    # plain-text page description fed to LLM
    target_page:          str    # Layer 3: LLM-resolved page name
    target_component:     str    # Layer 3: LLM-resolved component name
    page_screenshot_path: str    # Gap 1: path to matched screenshot PNG
    section_context:      dict   # Layer 2: matched section from main_content
    figma_file_key:   str
    existing_frames:  list[Any]
    existing_styles:  dict
    design_spec:      Optional[Any]
    spec_id:          str
    figma_url:        str
    plugin_ack:       bool
    plugin_output:    dict
    spec_retries:     int
    max_retries:      int
    messages:         list[Any]
    run_log:          list[Any]
    human_approved_spec: bool
    error:            str
    current_node:     str
    done:             bool


def _default_state() -> dict:
    return {
        "planning_file":    "",
        "ticket":           None,
        "design_context":   {},
        "page_context":         {},
        "page_layout_text":     "",
        "target_page":          "",
        "target_component":     "",
        "page_screenshot_path": "",
        "section_context":      {},
        "figma_file_key":   "",
        "existing_frames":  [],
        "existing_styles":  {},
        "design_spec":      None,
        "spec_id":          "",
        "figma_url":        "",
        "plugin_ack":       False,
        "plugin_output":    {},
        "spec_retries":     0,
        "max_retries":      2,
        "messages":         [],
        "run_log":          [],
        "human_approved_spec": False,
        "error":            "",
        "current_node":     "",
        "done":             False,
    }


# ── Conditional edges ─────────────────────────────────────────────────────────

def after_pick_ticket(state: dict) -> str:
    if state.get("done") or state.get("error"):
        return "end"
    return "explore"


def after_generate_spec(state: dict) -> str:
    """If spec is valid → submit. If invalid and retries left → regen.
    Out of retries → still go to close_ticket so we leave the ticket In Progress
    with a clear audit log (never silently mark Done)."""
    if state.get("design_spec"):
        return "submit"
    if state.get("spec_retries", 0) < state.get("max_retries", 2):
        return "retry"
    return "close"


def after_submit(state: dict) -> str:
    # If submit failed (no spec_id + error set), skip the wait-ack step.
    if not state.get("spec_id"):
        return "close"
    return "verify"


def build_graph() -> StateGraph:
    graph = StateGraph(FigmaState)

    graph.add_node("pick_ticket", pick_ticket_node)
    graph.add_node("explore",     explore_design_system_node)
    graph.add_node("generate",    generate_spec_node)
    graph.add_node("submit",      submit_to_plugin_node)
    graph.add_node("verify",      verify_and_attach_url_node)
    graph.add_node("close",       close_ticket_node)

    graph.set_entry_point("pick_ticket")

    graph.add_conditional_edges("pick_ticket", after_pick_ticket, {
        "explore": "explore", "end": END,
    })
    graph.add_edge("explore", "generate")

    graph.add_conditional_edges("generate", after_generate_spec, {
        "submit": "submit",
        "retry":  "generate",
        "close":  "close",
    })

    graph.add_conditional_edges("submit", after_submit, {
        "verify": "verify",
        "close":  "close",
    })

    graph.add_edge("verify", "close")
    graph.add_edge("close",  END)

    return graph


def compile_graph():
    return build_graph().compile()
