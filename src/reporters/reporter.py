"""Rich terminal reporter for validation results."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box
from src.models import Status, ValidationSuite, RegressionResult

console = Console()

STATUS_STYLE = {
    Status.PASS: "bold green",
    Status.FAIL: "bold red",
    Status.WARN: "bold yellow",
    Status.SKIP: "dim",
}
STATUS_ICON = {Status.PASS: "✅", Status.FAIL: "❌", Status.WARN: "⚠️", Status.SKIP: "⏭️"}


def print_suite_header(suite: ValidationSuite):
    console.print()
    console.print(Panel(
        f"[bold cyan]AI Infrastructure Validation[/bold cyan]\n"
        f"Backend: [yellow]{suite.backend.value}[/yellow]  "
        f"Model: [cyan]{suite.model}[/cyan]  "
        f"Started: [dim]{suite.started_at}[/dim]",
        title=f"[bold]{suite.name}[/bold]",
        border_style="blue",
    ))


def print_results_table(suite: ValidationSuite):
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold blue",
                  title="Validation Results")
    table.add_column("Test", style="cyan", width=28)
    table.add_column("Status", justify="center", width=8)
    table.add_column("Duration", justify="right", width=10)
    table.add_column("Details", width=60)

    for r in suite.results:
        icon = STATUS_ICON.get(r.status, "?")
        style = STATUS_STYLE.get(r.status, "")
        dur = f"{r.duration_ms:.0f}ms"
        table.add_row(r.name, f"[{style}]{icon} {r.status.value}[/{style}]", dur, r.message)

        if r.latency:
            table.add_row("  ↳ latency", "", "",
                f"P50={r.latency.p50_ms:.0f}ms P90={r.latency.p90_ms:.0f}ms "
                f"P95={r.latency.p95_ms:.0f}ms P99={r.latency.p99_ms:.0f}ms",
            )
        if r.throughput:
            table.add_row("  ↳ throughput", "", "",
                f"{r.throughput.requests_per_second:.2f} req/s | "
                f"{r.throughput.tokens_per_second:.1f} tok/s | "
                f"{r.throughput.error_rate*100:.1f}% errors",
            )
        if r.streaming:
            table.add_row("  ↳ streaming", "", "",
                f"TTFB={r.streaming.ttfb_ms:.0f}ms | "
                f"{r.streaming.tokens_per_second:.1f} tok/s | "
                f"{r.streaming.chunks} chunks",
            )

    console.print(table)


def print_regression_table(regressions: list[RegressionResult]):
    if not regressions:
        return
    table = Table(box=box.ROUNDED, title="Regression Analysis", header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", justify="right")
    table.add_column("Current", justify="right")
    table.add_column("Δ%", justify="right")
    table.add_column("Threshold", justify="right")
    table.add_column("Status", justify="center")

    for r in regressions:
        delta_style = "red" if r.delta_pct > 0 else "green"
        status_style = STATUS_STYLE.get(r.status, "")
        icon = STATUS_ICON.get(r.status, "")
        table.add_row(
            r.metric,
            f"{r.baseline_value:.2f}",
            f"{r.current_value:.2f}",
            f"[{delta_style}]{r.delta_pct:+.1f}%[/{delta_style}]",
            f"±{r.threshold_pct:.0f}%",
            f"[{status_style}]{icon} {r.status.value}[/{status_style}]",
        )
    console.print(table)


def print_summary(suite: ValidationSuite):
    overall = suite.overall_status
    style = STATUS_STYLE.get(overall, "")
    icon = STATUS_ICON.get(overall, "")

    regressions_failed = sum(1 for r in suite.regressions if r.regressed)

    console.print(Panel(
        f"[bold]Overall: [{style}]{icon} {overall.value}[/{style}][/bold]\n"
        f"Passed: [green]{suite.passed}[/green]  "
        f"Failed: [red]{suite.failed}[/red]  "
        f"Warned: [yellow]{suite.warned}[/yellow]  "
        f"Regressions: [{'red' if regressions_failed else 'green'}]{regressions_failed}[/{'red' if regressions_failed else 'green'}]",
        border_style=style.split()[-1] if style else "white",
    ))


def export_json(suite: ValidationSuite, path: str):
    """Export full results as JSON for CI artifact ingestion."""
    import dataclasses

    def _serial(obj):
        if dataclasses.is_dataclass(obj):
            return dataclasses.asdict(obj)
        if hasattr(obj, "value"):
            return obj.value
        return str(obj)

    out = {
        "suite": suite.name,
        "backend": suite.backend.value,
        "model": suite.model,
        "overall_status": suite.overall_status.value,
        "started_at": suite.started_at,
        "finished_at": suite.finished_at,
        "summary": {
            "passed": suite.passed, "failed": suite.failed, "warned": suite.warned,
        },
        "results": [_serial(r) for r in suite.results],
        "regressions": [_serial(r) for r in suite.regressions],
    }
    Path(path).write_text(json.dumps(out, indent=2, default=str))
    console.print(f"[dim]JSON report → {path}[/dim]")
