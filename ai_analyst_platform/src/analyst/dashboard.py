"""
Analyst Dashboard (CLI)
------------------------
Uses the `rich` library to render an interactive terminal UI:
  - Query interface with streaming responses
  - Token usage tracker
  - Agent step traces
  - Report previews

Usage:
    dashboard = Dashboard()
    dashboard.show_welcome()
    dashboard.show_response("Here is your analysis…")
    dashboard.show_agent_trace(agent_result)
    dashboard.show_report(report)
"""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.syntax import Syntax
from rich import box
import time

console = Console()


class Dashboard:
    """Rich-based CLI dashboard for the AI Analyst Platform."""

    # ------------------------------------------------------------------
    # Welcome / branding
    # ------------------------------------------------------------------

    def show_welcome(self):
        console.print(
            Panel.fit(
                "[bold cyan]AI Analyst Platform[/bold cyan]\n"
                "[dim]Model Serving · RAG · Agentic · Analyst Reports[/dim]",
                border_style="cyan",
                padding=(1, 4),
            )
        )
        console.print()

    # ------------------------------------------------------------------
    # Status messages
    # ------------------------------------------------------------------

    def info(self, msg: str):
        console.print(f"[bold blue]ℹ[/bold blue]  {msg}")

    def success(self, msg: str):
        console.print(f"[bold green]✓[/bold green]  {msg}")

    def warning(self, msg: str):
        console.print(f"[bold yellow]⚠[/bold yellow]  {msg}")

    def error(self, msg: str):
        console.print(f"[bold red]✗[/bold red]  {msg}")

    # ------------------------------------------------------------------
    # Spinner (for long-running ops)
    # ------------------------------------------------------------------

    def spinner(self, label: str = "Thinking…"):
        return Progress(
            SpinnerColumn(),
            TextColumn(f"[cyan]{label}[/cyan]"),
            transient=True,
            console=console,
        )

    # ------------------------------------------------------------------
    # Response rendering
    # ------------------------------------------------------------------

    def show_response(self, text: str, title: str = "Assistant"):
        console.print(
            Panel(
                Markdown(text),
                title=f"[bold cyan]{title}[/bold cyan]",
                border_style="cyan",
                padding=(0, 1),
            )
        )

    def stream_response(self, generator, title: str = "Assistant"):
        """
        Stream text tokens from a generator and render them live.
        """
        console.print(f"\n[bold cyan]{title}[/bold cyan]")
        console.print("─" * 60)
        full_text = ""
        for token in generator:
            console.print(token, end="")
            full_text += token
        console.print("\n" + "─" * 60 + "\n")
        return full_text

    # ------------------------------------------------------------------
    # Agent traces
    # ------------------------------------------------------------------

    def show_agent_trace(self, result):
        """Display the agent's ReAct trace in a formatted table."""
        table = Table(
            title="[bold]Agent Reasoning Trace[/bold]",
            box=box.ROUNDED,
            show_lines=True,
            border_style="blue",
        )
        table.add_column("Step", style="bold", width=5)
        table.add_column("Action", style="cyan", width=20)
        table.add_column("Details", width=55)

        for step in result.steps:
            action = step.tool_name or "Final Answer"
            if step.tool_name:
                details = f"Input: {str(step.tool_input)[:100]}\nResult: {str(step.observation)[:150]}"
            else:
                details = (step.thought or "")[:200]
            table.add_row(str(step.step_num), action, details)

        console.print(table)
        console.print(
            Panel(
                Markdown(result.final_answer),
                title="[bold green]Final Answer[/bold green]",
                border_style="green",
            )
        )

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def show_report(self, report):
        console.print(
            Panel(
                Markdown(report.markdown),
                title=f"[bold yellow]📊 {report.title}[/bold yellow]",
                border_style="yellow",
                padding=(0, 1),
            )
        )

    # ------------------------------------------------------------------
    # Data summary
    # ------------------------------------------------------------------

    def show_stats(self, stats: dict, title: str = "Dataset Statistics"):
        table = Table(title=title, box=box.SIMPLE_HEAVY, border_style="magenta")
        table.add_column("Column", style="bold")
        table.add_column("Mean")
        table.add_column("Std")
        table.add_column("Min")
        table.add_column("Max")

        for col, s in stats.items():
            if isinstance(s, dict):
                table.add_row(
                    col,
                    str(round(s.get("mean", 0), 2)),
                    str(round(s.get("std", 0), 2)),
                    str(round(s.get("min", 0), 2)),
                    str(round(s.get("max", 0), 2)),
                )
        console.print(table)

    # ------------------------------------------------------------------
    # Token usage
    # ------------------------------------------------------------------

    def show_token_usage(self, total_tokens: int):
        console.print(
            f"\n[dim]Tokens used this session: [bold]{total_tokens:,}[/bold][/dim]\n"
        )

    # ------------------------------------------------------------------
    # Interactive prompt
    # ------------------------------------------------------------------

    def prompt(self, label: str = "You") -> str:
        return console.input(f"\n[bold green]{label}>[/bold green] ").strip()
