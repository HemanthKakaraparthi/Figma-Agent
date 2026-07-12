"""Tiny FastAPI bridge between the Figma Agent (Python) and the Figma
Plugin (TypeScript, running inside Figma desktop/web).

Contract
--------
POST /spec                   Agent submits a DesignSpec. Body is the spec JSON.
                             Returns {"spec_id": "..."}.
GET  /next                   Plugin polls for the next pending spec.
                             Returns the full spec JSON, or {"spec_id": null}.
POST /ack                    Plugin reports completion. Body:
                             {"spec_id": "...", "figma_url": "https://..."}
GET  /result/<spec_id>       Agent polls for the plugin's ack.
                             Returns {"ready": true, "figma_url": "..."} when done,
                             {"ready": false} while waiting.
GET  /health                 Liveness.

State is in-memory (a dict). This is a single-user local tool — no need
for Redis. If the process dies mid-run, re-run the agent.

Run: python spec_queue.py
    (or: uvicorn spec_queue:app --host 127.0.0.1 --port 7878)
"""

from __future__ import annotations
import os
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

app = FastAPI(title="Figma Agent Bridge")

# Figma plugins run inside the Figma origin and iframe-sandbox their UI
# iframe on `null`. Allow any origin for this local-only bridge.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# In-memory queues
_pending:     dict[str, dict[str, Any]] = {}   # spec_id → spec (waiting for plugin to pick up)
_in_progress: dict[str, dict[str, Any]] = {}   # spec_id → spec (plugin picked up, not yet acked)
_results:     dict[str, dict[str, Any]] = {}   # spec_id → {figma_url, ...}


@app.get("/health")
def health() -> dict:
    return {"ok": True, "pending": len(_pending), "in_progress": len(_in_progress), "results": len(_results)}


@app.post("/spec")
def submit_spec(spec: dict) -> dict:
    sid = spec.get("spec_id")
    if not sid:
        raise HTTPException(400, "spec must include spec_id")
    _pending[sid] = spec
    _results.pop(sid, None)
    return {"accepted": True, "spec_id": sid}


@app.get("/next")
def next_spec() -> dict:
    """Plugin polls here. Returns the oldest pending spec (FIFO).
    Moves it to _in_progress so a second poll doesn't re-materialise."""
    if not _pending:
        return {"spec_id": None}
    sid = next(iter(_pending))
    spec = _pending.pop(sid)
    _in_progress[sid] = spec
    return spec


@app.post("/ack")
def ack(payload: dict) -> dict:
    sid = payload.get("spec_id")
    if not sid:
        raise HTTPException(400, "ack must include spec_id")
    if sid not in _in_progress and sid not in _pending:
        # Plugin double-acked or acked something we never queued — harmless.
        return {"accepted": False, "reason": "unknown spec_id"}
    _results[sid] = {
        "ready":     True,
        "figma_url": payload.get("figma_url", ""),
        "node_id":   payload.get("node_id", ""),
        "file_key":  payload.get("file_key", ""),
        "error":     payload.get("error", ""),
    }
    _in_progress.pop(sid, None)
    _pending.pop(sid, None)
    return {"accepted": True}


@app.get("/result/{spec_id}")
def result(spec_id: str) -> dict:
    r = _results.get(spec_id)
    if r:
        return r
    return {"ready": False}


@app.delete("/clear")
def clear() -> dict:
    """Dev helper — wipe both queues."""
    _pending.clear()
    _in_progress.clear()
    _results.clear()
    return {"cleared": True}


if __name__ == "__main__":
    host = os.getenv("FIGMA_BRIDGE_HOST", "127.0.0.1")
    port = int(os.getenv("FIGMA_BRIDGE_PORT", "7878"))
    print(f"Figma bridge listening on http://{host}:{port}")
    print("Endpoints: POST /spec | GET /next | POST /ack | GET /result/<id> | GET /health")
    uvicorn.run(app, host=host, port=port, log_level="info")
