# Figma Agent

Third agent in the SDLC pipeline. Turns `figma`/`design`-labelled tickets
into real Figma frames by pairing an LLM with a small custom Figma plugin.

```
Requirement Agent → Planning Agent → Router
                                       ├─ figma-only label  → Figma Agent
                                       ├─ ui/api label      → Dev Agent
                                       └─ figma + ui labels → Figma Agent → Dev Agent
```

## Why a plugin, not just the MCP?

The official Figma Dev Mode MCP is **read-only** — it can browse frames, pull
tokens, and generate code from existing designs, but it cannot create
frames. The only surface that writes to Figma is the Plugin API, so we ship
a tiny plugin (`figma-plugin/`) that polls a local HTTP bridge for
`DesignSpec` JSON and materialises the nodes.

## Files

| File | Purpose |
|---|---|
| `schemas.py` | Pydantic models — `TicketSlim`, `DesignSpec`, `DesignNode`, `FigmaAgentState`. |
| `generate_design_context.py` | Extracts colors, fonts, components from the UI repo. Output: `design_context.json`. Re-run after big UI changes. |
| `design_context.json` | Auto-generated design system snapshot fed into the LLM prompt. |
| `tools.py` | LangChain tools — planning IO, read-only Figma MCP calls, plugin bridge client. |
| `nodes.py` | 6 nodes: `pick_ticket`, `explore_design_system`, `generate_spec`, `submit_to_plugin`, `verify_and_attach_url`, `close_ticket`. |
| `graph.py` | LangGraph state machine. |
| `spec_queue.py` | FastAPI bridge between Python agent and Figma plugin (`/spec`, `/next`, `/ack`, `/result/<id>`). Specs move through three states: `_pending` → `_in_progress` (picked by plugin) → `_results` (acked). |
| `main.py` | CLI. Runs preflight checks, streams the graph, prompts for approval. |
| `figma-plugin/manifest.json` | Plugin manifest (allowed domain: `http://127.0.0.1:7878`). |
| `figma-plugin/code.ts` | Plugin sandbox source — creates nodes via the Figma Plugin API. Compile with `tsc` to get `code.js`. |
| `figma-plugin/code.js` | Compiled output of `code.ts`. |
| `figma-plugin/tsconfig.json` | TypeScript config for compiling the plugin. |
| `figma-plugin/ui.html` | Plugin iframe — has network access, polls the bridge, relays specs. |

## Setup (one time)

### 1. Python deps

Add to the shared venv (same one dev-agent uses):

```
pip install fastapi uvicorn httpx
```

### 2. Environment (`SDLC/.env`)

```
ASIMOV_BASE_URL=https://...
ASIMOV_API_KEY=...
ASIMOV_MODEL=openai/gpt-5-chat

UI_REPO_PATH=C:/Users/heman/testops-2026/test-and-learn-v2-UI
PLANNING_DIR=C:/Users/heman/testops-2026/SDLC/planning-agent/output

# Optional — if you have an existing Figma file to read via MCP
FIGMA_FILE_KEY=

# Bridge (defaults are fine)
FIGMA_BRIDGE_URL=http://127.0.0.1:7878
FIGMA_PLUGIN_TIMEOUT=180
```

### 3. Generate the design context (once; regenerate after UI refactors)

```
python generate_design_context.py
```

Writes `design_context.json`. Check the output summary — you should see
non-zero counts for colors, components, fonts.

### 4. Install the Figma plugin

1. Open Figma desktop.
2. Menu → `Plugins` → `Development` → `Import plugin from manifest…`
3. Pick `SDLC/figma-agent/figma-plugin/manifest.json`.
4. Open any Figma file, run `Plugins → Development → TestOps Design Agent Bridge`.
5. The plugin UI shows a small window with "Bridge: http://127.0.0.1:7878" and will
   poll every 3 seconds for pending specs.

### 5. Start the bridge (separate terminal)

```
python spec_queue.py
```

Listens on `127.0.0.1:7878`. Leave it running.

## Running a ticket

```
python main.py                    # pick planning file interactively
python main.py sprint_1.json      # specify file
```

You'll see:
1. Preflight ✓ checks
2. Ticket pick + design-system load (counts from `design_context.json`)
3. LLM emits a spec — CLI renders a tree preview
4. Approve (y) → spec is queued on the bridge
5. Plugin picks it up, creates nodes in the currently-open Figma file
6. Plugin acks with the Figma URL
7. URL is patched onto the ticket (`figma_url` field) so the Dev Agent can use it later
8. Ticket marked `Done`

## Hybrid tickets (figma + ui)

If a ticket has both `figma` and `ui` labels:
1. Run Figma Agent first — produces `figma_url` on the ticket.
2. Then run Dev Agent — it can read the URL (via Dev Mode MCP's `get_code`)
   and use the actual designed frame as layout context for `make_plan` /
   `write_code`.

The Dev Agent currently ignores `figma_url` — wiring that consumption into
its `explore_codebase` node is the next step on the roadmap.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "Bridge unreachable" | Start `python spec_queue.py`. |
| Plugin never acks | Make sure the plugin is *running* in Figma (not just imported). The UI window must be visible. |
| Duplicate frames appear | Should not happen — `GET /next` moves specs from `_pending` to `_in_progress` so the plugin won't fetch the same spec twice. If it does, restart the bridge (`python spec_queue.py`). |
| "No design-labelled tickets" | Check your planning file — tickets need `figma`, `design`, or `ux` in `labels`. |
| Spec parse failure | See `_last_spec_output.txt` for the raw LLM response. Usually a missing fenced block. |
| Colors look wrong | Regenerate: `python generate_design_context.py`. |
| Plugin code.js out of date | Recompile: `cd figma-plugin && tsc` (needs `@figma/plugin-typings` installed globally or in node_modules). |
