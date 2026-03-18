"""
scripts/test_agent.py
RailGuard AI — Agent Smoke Tests

Runs 6 pre-defined queries through the full agent and prints results.

Usage:
    python scripts/test_agent.py
"""

import sys
import time
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config
from src.agent.graph import build_agent

cfg = load_config()
console = Console()

TEST_QUERIES = [
    {
        "name": "Fleet Risk Overview",
        "query": "Which locomotives are at highest risk of failure in the next 7 days?",
        "expected_tools": ["sql_tool"],
    },
    {
        "name": "Single Loco Risk Explanation",
        "query": "Why is locomotive L-204 considered high risk?",
        "expected_tools": ["sql_tool", "rag_tool"],
    },
    {
        "name": "Maintenance Document Retrieval",
        "query": "What do the inspection reports say about bearing issues on L-117?",
        "expected_tools": ["rag_tool"],
    },
    {
        "name": "Route Overheating Analysis",
        "query": "Which routes are associated with repeated overheating events?",
        "expected_tools": ["sql_tool"],
    },
    {
        "name": "Hybrid Evidence Query",
        "query": "Summarize all maintenance evidence and sensor anomalies for locomotive L-204.",
        "expected_tools": ["sql_tool", "rag_tool"],
    },
    {
        "name": "Fleet Statistics",
        "query": "How many locomotives currently have a risk score above 0.75?",
        "expected_tools": ["sql_tool"],
    },
]


def main():
    console.print("\n[bold cyan]RailGuard AI — Agent Smoke Tests[/bold cyan]\n")

    try:
        agent = build_agent(
            db_path=cfg["etl"]["db_path"],
            chroma_dir=cfg["paths"]["chromadb_dir"],
            collection=cfg["agent"]["rag"]["collection_name"],
            llm_model=cfg["llm"]["primary_model"],
            system_prompt=cfg["agent"]["system_prompt"],
        )
        console.print("✅ Agent loaded\n")
    except Exception as e:
        console.print(f"[red]❌ Failed to load agent: {e}[/red]")
        console.print("[yellow]Is Ollama running? Run: ollama serve[/yellow]")
        return 1

    results = []
    for test in TEST_QUERIES:
        console.print(f"[yellow]▶ {test['name']}[/yellow]")
        console.print(f"  Query: {test['query'][:80]}...")

        start = time.time()
        try:
            result = agent.invoke({
                "query": test["query"],
                "intent": "unknown", "sql_results": "", "rag_results": "",
                "combined_evidence": "", "response": "", "citations": [],
                "tools_used": [], "confidence": "", "error": None,
            })
            elapsed = time.time() - start
            tools = result.get("tools_used", [])
            response_len = len(result.get("response", ""))
            passed = response_len > 50  # Basic: got a non-trivial response

            status = "✅ PASS" if passed else "⚠️  WARN"
            console.print(f"  {status} | {elapsed:.1f}s | Tools: {tools} | Response: {response_len} chars\n")
            results.append({"name": test["name"], "passed": passed, "latency": round(elapsed, 1)})

        except Exception as e:
            console.print(f"  [red]❌ FAIL: {e}[/red]\n")
            results.append({"name": test["name"], "passed": False, "latency": 0})

    # Summary table
    table = Table(title="Smoke Test Results")
    table.add_column("Test")
    table.add_column("Status")
    table.add_column("Latency (s)")
    for r in results:
        status = "[green]✅ PASS[/green]" if r["passed"] else "[red]❌ FAIL[/red]"
        table.add_row(r["name"], status, str(r["latency"]))
    console.print(table)

    passed = sum(r["passed"] for r in results)
    console.print(f"\n[bold]{passed}/{len(results)} tests passed[/bold]")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
