"""
Validator suite: health, latency, concurrent throughput, streaming, regression.
Each validator is async, takes a backend, returns a ValidationResult.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from src.backends import InferenceBackend
from src.models import (
    BackendType, LatencyStats, RegressionResult, Status,
    StreamingResult, ThroughputStats, ValidationResult,
)

PROBE_PROMPT = "Explain what a neural network is in one sentence."
STREAM_PROMPT = "Count from 1 to 10, one number per line."


# ── Health validator ──────────────────────────────────────────────────────────

async def validate_health(backend: InferenceBackend, backend_type: BackendType) -> ValidationResult:
    t0 = time.perf_counter()
    try:
        ok = await asyncio.wait_for(backend.health(), timeout=10.0)
        elapsed = (time.perf_counter() - t0) * 1000
        return ValidationResult(
            name="health_check",
            backend=backend_type,
            status=Status.PASS if ok else Status.FAIL,
            message="Backend is healthy" if ok else "Health check returned False",
            duration_ms=elapsed,
        )
    except asyncio.TimeoutError:
        return ValidationResult(
            name="health_check", backend=backend_type,
            status=Status.FAIL, message="Health check timed out (>10s)",
            duration_ms=10_000,
        )
    except Exception as e:
        return ValidationResult(
            name="health_check", backend=backend_type,
            status=Status.FAIL, message=f"Health check error: {e}",
            duration_ms=(time.perf_counter() - t0) * 1000, error=str(e),
        )


# ── Latency validator ─────────────────────────────────────────────────────────

async def validate_latency(
    backend: InferenceBackend,
    backend_type: BackendType,
    samples: int = 10,
    p99_threshold_ms: float = 2000.0,
    p50_threshold_ms: float = 500.0,
) -> ValidationResult:
    latencies: list[float] = []
    errors = 0
    t0 = time.perf_counter()

    for _ in range(samples):
        try:
            s = time.perf_counter()
            await backend.complete(PROBE_PROMPT, max_tokens=64)
            latencies.append((time.perf_counter() - s) * 1000)
        except Exception:
            errors += 1

    elapsed = (time.perf_counter() - t0) * 1000

    if not latencies:
        return ValidationResult(
            name="latency", backend=backend_type, status=Status.FAIL,
            message=f"All {samples} requests failed", duration_ms=elapsed,
        )

    stats = LatencyStats.from_samples(latencies)
    breaches = []
    if stats.p99_ms > p99_threshold_ms:
        breaches.append(f"P99 {stats.p99_ms:.0f}ms > threshold {p99_threshold_ms:.0f}ms")
    if stats.p50_ms > p50_threshold_ms:
        breaches.append(f"P50 {stats.p50_ms:.0f}ms > threshold {p50_threshold_ms:.0f}ms")

    status = Status.FAIL if breaches else (Status.WARN if errors else Status.PASS)
    msg = f"P50={stats.p50_ms:.0f}ms P95={stats.p95_ms:.0f}ms P99={stats.p99_ms:.0f}ms"
    if breaches:
        msg += " | BREACHED: " + "; ".join(breaches)
    if errors:
        msg += f" | {errors}/{samples} errors"

    return ValidationResult(
        name="latency", backend=backend_type, status=status,
        message=msg, duration_ms=elapsed, latency=stats,
        metadata={"samples": samples, "errors": errors,
                  "p99_threshold_ms": p99_threshold_ms},
    )


# ── Streaming validator ───────────────────────────────────────────────────────

async def validate_streaming(
    backend: InferenceBackend,
    backend_type: BackendType,
    ttfb_threshold_ms: float = 500.0,
) -> ValidationResult:
    t0 = time.perf_counter()
    ttfb_ms: Optional[float] = None
    chunks = 0
    total_text = ""
    first_chunk_time: Optional[float] = None

    try:
        async for chunk in backend.stream(STREAM_PROMPT, max_tokens=128):
            if first_chunk_time is None:
                first_chunk_time = time.perf_counter()
                ttfb_ms = (first_chunk_time - t0) * 1000
            chunks += 1
            total_text += chunk

        total_ms = (time.perf_counter() - t0) * 1000
        tokens = len(total_text.split())
        tps = tokens / (total_ms / 1000) if total_ms > 0 else 0

        if ttfb_ms is None:
            return ValidationResult(
                name="streaming", backend=backend_type, status=Status.FAIL,
                message="Stream returned no chunks", duration_ms=total_ms,
            )

        status = Status.FAIL if ttfb_ms > ttfb_threshold_ms else Status.PASS
        result = StreamingResult(
            ttfb_ms=ttfb_ms, total_ms=total_ms,
            chunks=chunks, tokens=tokens, tokens_per_second=tps, complete=True,
        )
        return ValidationResult(
            name="streaming", backend=backend_type, status=status,
            message=f"TTFB={ttfb_ms:.0f}ms chunks={chunks} {tps:.1f}tok/s",
            duration_ms=total_ms, streaming=result,
            metadata={"ttfb_threshold_ms": ttfb_threshold_ms},
        )
    except Exception as e:
        return ValidationResult(
            name="streaming", backend=backend_type, status=Status.FAIL,
            message=f"Streaming failed: {e}",
            duration_ms=(time.perf_counter() - t0) * 1000, error=str(e),
        )


# ── Concurrent throughput validator ───────────────────────────────────────────

async def validate_concurrent_throughput(
    backend: InferenceBackend,
    backend_type: BackendType,
    concurrent_users: int = 5,
    requests_per_user: int = 4,
    min_rps: float = 1.0,
) -> ValidationResult:
    total_requests = concurrent_users * requests_per_user
    errors = 0
    total_tokens = 0
    latencies: list[float] = []
    lock = asyncio.Lock()

    async def worker():
        nonlocal errors, total_tokens
        for _ in range(requests_per_user):
            t = time.perf_counter()
            try:
                _, toks = await backend.complete(PROBE_PROMPT, max_tokens=64)
                async with lock:
                    latencies.append((time.perf_counter() - t) * 1000)
                    total_tokens += toks
            except Exception:
                async with lock:
                    errors += 1

    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(concurrent_users)])
    duration = time.perf_counter() - t0

    rps = (total_requests - errors) / duration
    tps = total_tokens / duration if total_tokens else 0
    error_rate = errors / total_requests

    stats = LatencyStats.from_samples(latencies) if latencies else None
    throughput = ThroughputStats(
        requests_per_second=rps, tokens_per_second=tps,
        total_requests=total_requests, total_tokens=total_tokens,
        duration_seconds=duration, concurrent_users=concurrent_users,
        error_rate=error_rate,
    )

    status = Status.FAIL if rps < min_rps or error_rate > 0.1 else (
        Status.WARN if error_rate > 0 else Status.PASS
    )
    msg = (f"{concurrent_users} users | {rps:.2f} req/s | {tps:.1f} tok/s"
           f" | {error_rate*100:.1f}% errors")

    return ValidationResult(
        name="concurrent_throughput", backend=backend_type,
        status=status, message=msg, duration_ms=duration * 1000,
        throughput=throughput, latency=stats,
        metadata={"concurrent_users": concurrent_users,
                  "requests_per_user": requests_per_user, "min_rps": min_rps},
    )


# ── Model listing validator ───────────────────────────────────────────────────

async def validate_model_listing(
    backend: InferenceBackend, backend_type: BackendType,
    expected_models: Optional[list[str]] = None,
) -> ValidationResult:
    t0 = time.perf_counter()
    try:
        models = await backend.list_models()
        elapsed = (time.perf_counter() - t0) * 1000
        missing = [m for m in (expected_models or []) if m not in models]
        status = Status.FAIL if missing else Status.PASS
        msg = f"Found {len(models)} model(s): {', '.join(models[:5])}"
        if missing:
            msg += f" | MISSING: {', '.join(missing)}"
        return ValidationResult(
            name="model_listing", backend=backend_type,
            status=status, message=msg, duration_ms=elapsed,
            metadata={"models": models},
        )
    except Exception as e:
        return ValidationResult(
            name="model_listing", backend=backend_type,
            status=Status.FAIL, message=f"Failed: {e}",
            duration_ms=(time.perf_counter() - t0) * 1000, error=str(e),
        )


# ── Regression detector ───────────────────────────────────────────────────────

def detect_regression(
    baseline: ValidationResult,
    current: ValidationResult,
    latency_threshold_pct: float = 20.0,
    throughput_threshold_pct: float = 15.0,
    model_version_baseline: str = "v1",
    model_version_current: str = "v2",
) -> list[RegressionResult]:
    results = []

    def _reg(metric, base_val, curr_val, threshold, higher_is_better=False):
        if base_val == 0:
            return
        delta = ((curr_val - base_val) / base_val) * 100
        # For latency: increase is bad. For throughput: decrease is bad.
        regressed = (delta > threshold) if not higher_is_better else (delta < -threshold)
        results.append(RegressionResult(
            metric=metric, baseline_value=base_val, current_value=curr_val,
            delta_pct=delta, threshold_pct=threshold,
            status=Status.FAIL if regressed else Status.PASS,
            model_version_baseline=model_version_baseline,
            model_version_current=model_version_current,
        ))

    if baseline.latency and current.latency:
        _reg("p50_latency_ms", baseline.latency.p50_ms, current.latency.p50_ms, latency_threshold_pct)
        _reg("p95_latency_ms", baseline.latency.p95_ms, current.latency.p95_ms, latency_threshold_pct)
        _reg("p99_latency_ms", baseline.latency.p99_ms, current.latency.p99_ms, latency_threshold_pct)

    if baseline.throughput and current.throughput:
        _reg("rps", baseline.throughput.requests_per_second,
             current.throughput.requests_per_second, throughput_threshold_pct, higher_is_better=True)
        _reg("tokens_per_sec", baseline.throughput.tokens_per_second,
             current.throughput.tokens_per_second, throughput_threshold_pct, higher_is_better=True)

    if baseline.streaming and current.streaming:
        _reg("ttfb_ms", baseline.streaming.ttfb_ms, current.streaming.ttfb_ms, latency_threshold_pct)

    return results
