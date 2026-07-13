#!/usr/bin/env python3
"""
AI Infrastructure Validation Framework — CLI

Usage:
  python validate.py --backend mock
  python validate.py --backend ollama --url http://localhost:11434 --model llama3
  python validate.py --backend vllm   --url http://localhost:8000  --model mistral
  python validate.py --backend openai --url https://api.openai.com --model gpt-4o-mini --api-key sk-...
"""
import asyncio
from typing import Optional
import typer
from src.backends import create_backend
from src.models import BackendType
from src.runners.runner import run_validation_suite

app = typer.Typer(help="AI Infrastructure Validation Framework", add_completion=False)


@app.command()
def main(
    backend: BackendType = typer.Option(BackendType.MOCK, "--backend", "-b", help="Backend type"),
    url: str = typer.Option("http://localhost:8000", "--url", "-u", help="Backend base URL"),
    model: str = typer.Option("mock-model-v1", "--model", "-m", help="Model name"),
    api_key: str = typer.Option("none", "--api-key", "-k", help="API key"),
    latency_samples: int = typer.Option(10, "--samples", help="Latency probe count"),
    concurrent_users: int = typer.Option(5, "--concurrent", "-c", help="Concurrent users for throughput test"),
    p99_threshold: float = typer.Option(2000.0, "--p99", help="P99 latency threshold (ms)"),
    p50_threshold: float = typer.Option(500.0, "--p50", help="P50 latency threshold (ms)"),
    ttfb_threshold: float = typer.Option(500.0, "--ttfb", help="Streaming TTFB threshold (ms)"),
    min_rps: float = typer.Option(1.0, "--min-rps", help="Minimum required requests/sec"),
    export: Optional[str] = typer.Option(None, "--export", help="Export JSON results to file"),
    latency_ms: float = typer.Option(80.0, "--mock-latency", help="Mock backend latency (ms)"),
):
    """Validate an AI inference backend comprehensively."""
    kwargs: dict = {}
    if backend == BackendType.MOCK:
        kwargs = {"latency_ms": latency_ms}
    elif backend == BackendType.OLLAMA:
        kwargs = {"base_url": url, "model": model}
    else:
        kwargs = {"base_url": url, "api_key": api_key, "model": model}

    backend_instance = create_backend(backend, **kwargs)

    asyncio.run(run_validation_suite(
        backend=backend_instance,
        backend_type=backend,
        model=model,
        latency_samples=latency_samples,
        concurrent_users=concurrent_users,
        p99_threshold_ms=p99_threshold,
        p50_threshold_ms=p50_threshold,
        ttfb_threshold_ms=ttfb_threshold,
        min_rps=min_rps,
        export_path=export,
    ))


if __name__ == "__main__":
    app()
