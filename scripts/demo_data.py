"""
scripts/demo_data.py
RailGuard AI — Interview Demo Data Preview

Shows sample rows and stats from each table.
Great for walking through in an interview.

Usage:
    python scripts/demo_data.py
"""

import sys
from pathlib import Path

import duckdb
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.etl.utils import load_config

cfg = load_config()
DB_PATH = cfg["etl"]["db_path"]
console = Console()


def show_table(con, table_name: str, limit: int = 3):
    try:
        count = con.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
        df = con.execute(f"SELECT * FROM {table_name} LIMIT {limit}").df()
        console.print(f"\n[bold cyan]{table_name}[/bold cyan] — {count:,} rows")
        console.print(df.to_string(index=False))
    except Exception as e:
        console.print(f"[yellow]{table_name}: not yet created ({e})[/yellow]")


def main():
    console.print("""
[bold yellow]╔══════════════════════════════════════════╗
║    RailGuard AI — Data Preview           ║
╚══════════════════════════════════════════╝[/bold yellow]
""")

    if not Path(DB_PATH).exists():
        console.print(f"[red]Database not found at {DB_PATH}[/red]")
        console.print("Run: python scripts/run_pipeline.py --full")
        return

    con = duckdb.connect(DB_PATH, read_only=True)

    # Show all tables
    tables = [row[0] for row in con.execute("SHOW TABLES").fetchall()]
    console.print(f"[green]DuckDB tables found: {', '.join(tables)}[/green]")

    for t in tables:
        show_table(con, t, limit=2)

    # Fleet statistics summary
    console.print("\n[bold cyan]═══ Fleet Statistics ═══[/bold cyan]")
    try:
        stats = con.execute("""
            SELECT
                COUNT(*) as total_locos,
                COUNT(CASE WHEN current_status = 'active' THEN 1 END) as active,
                COUNT(CASE WHEN current_status = 'shop' THEN 1 END) as in_shop,
                ROUND(AVG(age_years), 1) as avg_age_years,
                ROUND(AVG(total_miles), 0) as avg_total_miles
            FROM locomotive_master
        """).df()
        console.print(stats.to_string(index=False))
    except Exception:
        pass

    # Risk distribution
    console.print("\n[bold cyan]═══ Current Risk Distribution ═══[/bold cyan]")
    try:
        risk = con.execute("""
            SELECT risk_level, COUNT(*) as count,
                   ROUND(AVG(risk_score), 3) as avg_score,
                   ROUND(MAX(risk_score), 3) as max_score
            FROM locomotive_risk_scores
            GROUP BY risk_level
            ORDER BY max_score DESC
        """).df()
        console.print(risk.to_string(index=False))
    except Exception:
        console.print("[yellow]Risk scores not yet generated. Run run_inference.py first.[/yellow]")

    con.close()
    console.print("\n[green]✅ Data preview complete.[/green]")


if __name__ == "__main__":
    main()
