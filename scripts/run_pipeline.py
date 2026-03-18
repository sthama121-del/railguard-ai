"""
scripts/run_pipeline.py
RailGuard AI — Master Pipeline Orchestrator

Runs the full end-to-end pipeline in sequence.

Usage:
    python scripts/run_pipeline.py --full
    python scripts/run_pipeline.py --skip-simulation
    python scripts/run_pipeline.py --ml-only
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from loguru import logger
from rich.console import Console
from rich.table import Table

console = Console()

STEPS = [
    ("simulate",    "python scripts/simulate_data.py --locomotives 150 --days 365",
     "Simulating 150 locomotives × 365 days of data"),
    ("etl",         "python scripts/run_etl.py",
     "Running ETL pipeline → DuckDB feature store"),
    ("train",       "python scripts/train_model.py --model xgboost --experiment railguard_v1",
     "Training XGBoost failure predictor"),
    ("inference",   "python scripts/run_inference.py --as-of today",
     "Running batch inference → risk scores"),
    ("rag_ingest",  "python scripts/ingest_rag.py --collection railguard_docs",
     "Ingesting maintenance docs → ChromaDB"),
    ("agent_test",  "python scripts/test_agent.py",
     "Running agent smoke tests"),
]


def run_step(name: str, command: str, description: str) -> bool:
    """Run a pipeline step and return success status."""
    console.print(f"\n[bold cyan]▶ {description}[/bold cyan]")
    console.print(f"[dim]  Command: {command}[/dim]")

    start = time.time()
    result = subprocess.run(
        command, shell=True, capture_output=False,
        text=True, cwd=str(Path(__file__).parent.parent)
    )
    elapsed = time.time() - start

    if result.returncode == 0:
        console.print(f"[bold green]  ✅ {name} complete ({elapsed:.1f}s)[/bold green]")
        return True
    else:
        console.print(f"[bold red]  ❌ {name} FAILED (exit code {result.returncode})[/bold red]")
        return False


def main():
    parser = argparse.ArgumentParser(description="RailGuard AI Pipeline Orchestrator")
    parser.add_argument("--full", action="store_true", help="Run full pipeline from scratch")
    parser.add_argument("--skip-simulation", action="store_true", help="Skip data simulation step")
    parser.add_argument("--ml-only", action="store_true", help="Only run ML training + inference")
    parser.add_argument("--rag-only", action="store_true", help="Only run RAG ingestion")
    args = parser.parse_args()

    console.print("""
[bold yellow]╔══════════════════════════════════════════════════════════╗
║          🚂  RailGuard AI — Pipeline Orchestrator            ║
╚══════════════════════════════════════════════════════════╝[/bold yellow]
""")

    # Determine which steps to run
    steps_to_run = []
    if args.ml_only:
        steps_to_run = [s for s in STEPS if s[0] in ("train", "inference")]
    elif args.rag_only:
        steps_to_run = [s for s in STEPS if s[0] == "rag_ingest"]
    elif args.skip_simulation:
        steps_to_run = [s for s in STEPS if s[0] != "simulate"]
    else:
        steps_to_run = STEPS  # --full or default

    total_start = time.time()
    results = {}

    for name, command, description in steps_to_run:
        success = run_step(name, command, description)
        results[name] = success
        if not success and name in ("etl", "train"):
            console.print(f"[bold red]Critical step '{name}' failed. Stopping pipeline.[/bold red]")
            break

    # Summary table
    total_elapsed = time.time() - total_start
    console.print("\n")
    table = Table(title="Pipeline Summary", show_header=True, header_style="bold magenta")
    table.add_column("Step", style="cyan")
    table.add_column("Status")

    for name, _, desc in steps_to_run:
        status = "✅ Passed" if results.get(name) else "❌ Failed"
        style = "green" if results.get(name) else "red"
        table.add_row(name, f"[{style}]{status}[/{style}]")

    console.print(table)
    console.print(f"\n[bold]Total time: {total_elapsed/60:.1f} minutes[/bold]")

    all_passed = all(results.values())
    if all_passed:
        console.print("""
[bold green]✅ All pipeline steps complete![/bold green]

Next steps:
  View MLflow results:     [cyan]mlflow ui --port 5000[/cyan]
  Launch dashboard:        [cyan]streamlit run app/dashboard.py[/cyan]
  Interactive agent:       [cyan]python scripts/agent_cli.py[/cyan]
  Launch API server:       [cyan]uvicorn app.api:app --reload --port 8000[/cyan]
""")
    else:
        console.print("""
[bold red]⚠ Some steps failed. Check logs above for details.[/bold red]
See RUNBOOK.md Section 12 for troubleshooting.
""")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
