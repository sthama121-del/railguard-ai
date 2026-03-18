"""
scripts/agent_cli.py
RailGuard AI — Interactive Agent Command Line Interface

Usage:
    python scripts/agent_cli.py
"""

import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config
from src.agent.graph import build_agent

cfg = load_config()
console = Console()

BANNER = """
╔══════════════════════════════════════════════════════════╗
║          🚂  RailGuard AI — Maintenance Assistant         ║
║         Powered by LangGraph + Ollama (Local LLM)         ║
╚══════════════════════════════════════════════════════════╝

Type your question below. Type 'quit' or 'exit' to stop.

Example queries:
  • Which locomotives are at highest risk in the next 7 days?
  • Why is locomotive L-204 considered high risk?
  • Show maintenance evidence for L-117's bearing issues.
  • Which routes are associated with repeated overheating?
  • Summarize all inspection reports for L-389.
"""

SAMPLE_QUERIES = [
    "Which locomotives are at highest risk in the next 7 days?",
    "Why is locomotive L-204 considered high risk?",
    "Show maintenance evidence for traction motor issues on L-204.",
    "Which routes are associated with repeated overheating events?",
    "What do the inspection reports say about L-117?",
]


def main():
    console.print(BANNER, style="bold cyan")

    # Build agent
    console.print("Loading agent (first load may take 10-20s for model warmup)...", style="yellow")
    agent = build_agent(
        db_path=cfg["etl"]["db_path"],
        chroma_dir=cfg["paths"]["chromadb_dir"],
        collection=cfg["agent"]["rag"]["collection_name"],
        llm_model=cfg["llm"]["primary_model"],
        system_prompt=cfg["agent"]["system_prompt"],
    )
    console.print("✅ Agent ready.\n", style="green bold")

    while True:
        try:
            query = console.input("[bold yellow]RailGuard AI >[/bold yellow] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\nGoodbye!", style="cyan")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            console.print("Goodbye!", style="cyan")
            break

        console.print("\n[bold blue]⟳ Thinking...[/bold blue]")

        try:
            result = agent.invoke({
                "query": query,
                "intent": "unknown",
                "sql_results": "",
                "rag_results": "",
                "combined_evidence": "",
                "response": "",
                "citations": [],
                "tools_used": [],
                "confidence": "",
                "error": None,
            })

            # Show tools used
            tools = result.get("tools_used", [])
            tools_str = " + ".join(tools) if tools else "none"
            console.print(f"[dim]Tools used: {tools_str} | Intent: {result.get('intent')}[/dim]\n")

            # Show response
            response_text = result.get("response", "No response generated.")
            panel = Panel(
                response_text,
                title="[bold green]RailGuard AI Response[/bold green]",
                border_style="green",
                padding=(1, 2),
            )
            console.print(panel)

            # Show citations
            citations = result.get("citations", [])
            if citations:
                console.print(f"\n[dim]📎 Sources: {len(citations)} document(s) retrieved[/dim]")

        except Exception as e:
            console.print(f"[bold red]Error: {e}[/bold red]")
            console.print("[dim]Is Ollama running? Try: ollama serve[/dim]")

        console.print()


if __name__ == "__main__":
    main()
