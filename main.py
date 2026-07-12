"""CLI entrypoint for the Figma Agent.

Usage:
    python main.py                    # interactive — prompts for planning file
    python main.py sprint_1.json      # run against specific planning file

Approval gates (human in the loop):
    1. After generate_spec: shows the spec summary before it's sent to
       the Figma plugin. y/n to submit.
    2. On plugin timeout: lets you retry without restarting.

Preflight:
    - Verifies the bridge is reachable at FIGMA_BRIDGE_URL (http://127.0.0.1:7878).
      Tells you to run `python spec_queue.py` if not.
    - Verifies ASIMOV_BASE_URL and ASIMOV_API_KEY are set.
"""

from __future__ import annotations
import os
import sys
import json
import httpx
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env", override=True)

from graph import compile_graph, _default_state
from tools import update_figma_ticket_status, PLANNING_DIR
from schemas import TicketSlim

console = Console()


def preflight() -> bool:
    """Check env + bridge liveness. Returns True if all good."""
    ok = True
    if not os.getenv("ASIMOV_API_KEY") or not os.getenv("ASIMOV_BASE_URL"):
        console.print("[red]✗ ASIMOV_API_KEY / ASIMOV_BASE_URL missing in .env[/red]")
        ok = False

    bridge = os.getenv("FIGMA_BRIDGE_URL", "http://127.0.0.1:7878")
    try:
        with httpx.Client(timeout=2) as c:
            r = c.get(f"{bridge}/health")
        if r.status_code != 200:
            console.print(f"[yellow]⚠ Bridge at {bridge} returned HTTP {r.status_code}[/yellow]")
            ok = False
        else:
            console.print(f"[green]✓ Bridge healthy at {bridge}[/green]")
    except Exception as e:
        console.print(f"[red]✗ Bridge unreachable at {bridge} ({e}).[/red]")
        console.print("  Run: [bold]python spec_queue.py[/bold] in a separate terminal")
        ok = False

    # Design context
    ctx_path = Path(__file__).parent / "design_context.json"
    if not ctx_path.exists():
        console.print("[yellow]⚠ design_context.json missing.[/yellow]")
        console.print("  Run: [bold]python generate_design_context.py[/bold]")
        ok = False
    else:
        console.print(f"[green]✓ design_context.json present[/green]")

    return ok


def list_planning_files() -> list[Path]:
    if not PLANNING_DIR.exists():
        return []
    return sorted(PLANNING_DIR.glob("*.json"))


def pick_planning_file(arg: str | None) -> str | None:
    if arg:
        return arg
    files = list_planning_files()
    if not files:
        console.print(f"[red]No planning files in {PLANNING_DIR}[/red]")
        return None
    console.print("\n[bold]Available planning files:[/bold]")
    for i, f in enumerate(files, 1):
        console.print(f"  {i}. {f.name}")
    choice = console.input("Pick one (number or filename): ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(files):
        return files[int(choice) - 1].name
    return choice


def render_spec_preview(spec: dict) -> None:
    """Show a tree summary of the spec so the user can eyeball before submit."""
    title = f"[{spec.get('ticket_id', '?')}] {spec.get('title', '?')}"
    canvas = spec.get("canvas", {})
    w, h = canvas.get("width", "?"), canvas.get("height", "?")

    def walk(node: dict, depth: int = 0) -> list[str]:
        ind = "  " * depth
        kind = node.get("type", "?")
        name = node.get("name") or node.get("componentName") or node.get("text") or ""
        lines = [f"{ind}• {kind} — {name[:50]}"]
        for c in node.get("children", []) or []:
            lines.extend(walk(c, depth + 1))
        return lines

    tree = "\n".join(walk(canvas))
    notes = spec.get("notes") or []
    notes_section = ("\n\n[dim]Notes:[/dim]\n" + "\n".join(f"  - {n}" for n in notes)) if notes else ""

    console.print(Panel(
        f"[bold]{title}[/bold]\nCanvas: {w}x{h}\n\n{tree}{notes_section}",
        title="Design Spec Preview", border_style="cyan",
    ))


def render_log_line(entry: dict) -> None:
    mark = "✓" if entry.get("success", True) else "✗"
    style = "green" if entry.get("success", True) else "red"
    console.print(
        f"  [{style}]{mark}[/{style}] "
        f"[dim]{entry.get('timestamp','')}[/dim] "
        f"[bold]{entry.get('node','?')}[/bold]:{entry.get('action','?')} — {entry.get('detail','')}"
    )


def rollback_ticket(planning_file: str, ticket_id: str) -> None:
    try:
        update_figma_ticket_status.invoke({
            "filename": planning_file,
            "ticket_id": ticket_id,
            "status": "To Do",
        })
        console.print(f"[yellow]↶ Rolled back {ticket_id} → To Do[/yellow]")
    except Exception as e:
        console.print(f"[red]Rollback failed: {e}[/red]")


def main(argv: list[str]) -> int:
    console.rule("[bold cyan]Figma Agent[/bold cyan]")

    if not preflight():
        console.print("\n[red]Preflight failed. Fix the above and retry.[/red]")
        return 1

    planning_file = pick_planning_file(argv[1] if len(argv) > 1 else None)
    if not planning_file:
        return 1

    console.print(f"\n[bold]Planning file:[/bold] {planning_file}\n")

    app = compile_graph()
    state = _default_state()
    state["planning_file"] = planning_file

    ticket_id: str | None = None
    spec_approved = False
    cancelled = False
    last_output: dict = {}

    try:
        for step in app.stream(state):
            # step is {node_name: partial_state_update}
            for node_name, node_output in step.items():
                last_output = node_output
                # Pretty-print newest log entries
                for entry in node_output.get("run_log", [])[-3:]:
                    if isinstance(entry, dict):
                        render_log_line(entry)

                # Capture ticket_id for possible rollback
                t = node_output.get("ticket")
                if t is not None:
                    if isinstance(t, dict):
                        ticket_id = t.get("id", ticket_id)
                    elif isinstance(t, TicketSlim):
                        ticket_id = t.id

                # Human approval after spec generation
                if node_name == "generate" and node_output.get("design_spec"):
                    spec = node_output["design_spec"]
                    render_spec_preview(spec)
                    choice = console.input(
                        "\nSubmit this spec to the Figma plugin? (y/n/regen): "
                    ).strip().lower()
                    if choice == "n":
                        console.print("[yellow]Cancelled by user.[/yellow]")
                        if ticket_id and planning_file:
                            rollback_ticket(planning_file, ticket_id)
                        cancelled = True
                        break
                    elif choice == "regen":
                        # We can't easily re-enter the generate node from here in
                        # a streaming session. Simplest path: abort and re-run.
                        console.print("[yellow]Aborting so you can re-run.[/yellow]")
                        if ticket_id and planning_file:
                            rollback_ticket(planning_file, ticket_id)
                        cancelled = True
                        break
                    else:
                        spec_approved = True

                if node_name == "verify":
                    url = node_output.get("figma_url", "")
                    if url:
                        console.print(Panel(
                            f"[bold green]✓ Figma URL:[/bold green]\n{url}",
                            border_style="green",
                        ))
                    elif node_output.get("error"):
                        console.print(f"[red]Plugin didn't ack: {node_output['error']}[/red]")

            if cancelled:
                break
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
        if ticket_id and planning_file:
            rollback_ticket(planning_file, ticket_id)
        return 130
    except Exception as e:
        console.print(f"\n[red]Pipeline crashed: {e}[/red]")
        if ticket_id and planning_file:
            rollback_ticket(planning_file, ticket_id)
        return 1

    if cancelled:
        return 1

    # Final summary
    console.rule("[bold]Summary[/bold]")
    tbl = Table(show_header=False, box=None)
    tbl.add_row("Ticket:",    ticket_id or "?")
    tbl.add_row("Submitted:", "yes" if spec_approved else "no")
    tbl.add_row("Plugin ack:", "yes" if last_output.get("plugin_ack") else "no")
    tbl.add_row("Figma URL:", last_output.get("figma_url", "") or "—")
    console.print(tbl)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
