"""pytest test suite for the validation framework."""
import asyncio
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.backends import MockBackend
from src.models import BackendType, Status
from src.validators.validators import (
    detect_regression, validate_concurrent_throughput,
    validate_health, validate_latency, validate_model_listing, validate_streaming,
)


@pytest.fixture
def backend():
    return MockBackend(latency_ms=50.0)

@pytest.fixture
def slow_backend():
    return MockBackend(latency_ms=600.0)

@pytest.fixture
def flaky_backend():
    return MockBackend(latency_ms=50.0, fail_rate=0.3)


@pytest.mark.asyncio
async def test_health_pass(backend):
    r = await validate_health(backend, BackendType.MOCK)
    assert r.status == Status.PASS

@pytest.mark.asyncio
async def test_latency_pass(backend):
    r = await validate_latency(backend, BackendType.MOCK, samples=5,
                               p99_threshold_ms=5000, p50_threshold_ms=2000)
    assert r.status == Status.PASS
    assert r.latency is not None
    assert r.latency.p50_ms < 2000

@pytest.mark.asyncio
async def test_latency_fail_on_slow_backend(slow_backend):
    r = await validate_latency(slow_backend, BackendType.MOCK, samples=5,
                               p50_threshold_ms=100.0, p99_threshold_ms=200.0)
    assert r.status == Status.FAIL

@pytest.mark.asyncio
async def test_streaming_pass(backend):
    r = await validate_streaming(backend, BackendType.MOCK, ttfb_threshold_ms=5000)
    assert r.status == Status.PASS
    assert r.streaming is not None
    assert r.streaming.chunks > 0
    assert r.streaming.ttfb_ms > 0

@pytest.mark.asyncio
async def test_concurrent_throughput_pass(backend):
    r = await validate_concurrent_throughput(
        backend, BackendType.MOCK, concurrent_users=3,
        requests_per_user=2, min_rps=0.1,
    )
    assert r.status in (Status.PASS, Status.WARN)
    assert r.throughput is not None
    assert r.throughput.requests_per_second > 0

@pytest.mark.asyncio
async def test_concurrent_with_errors(flaky_backend):
    r = await validate_concurrent_throughput(
        flaky_backend, BackendType.MOCK, concurrent_users=3,
        requests_per_user=3, min_rps=0.1,
    )
    # Should WARN or FAIL due to errors, not crash
    assert r.status in (Status.PASS, Status.WARN, Status.FAIL)

@pytest.mark.asyncio
async def test_model_listing(backend):
    r = await validate_model_listing(backend, BackendType.MOCK)
    assert r.status == Status.PASS
    assert "mock-model-v1" in r.metadata["models"]

@pytest.mark.asyncio
async def test_regression_detection(backend, slow_backend):
    baseline = await validate_latency(backend, BackendType.MOCK, samples=5,
                                      p99_threshold_ms=9999, p50_threshold_ms=9999)
    current = await validate_latency(slow_backend, BackendType.MOCK, samples=5,
                                     p99_threshold_ms=9999, p50_threshold_ms=9999)
    regressions = detect_regression(baseline, current, latency_threshold_pct=10.0)
    failed = [r for r in regressions if r.regressed]
    assert len(failed) > 0, "Should detect latency regression when backend is 10x slower"

def test_latency_stats_percentiles():
    from src.models import LatencyStats
    samples = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    stats = LatencyStats.from_samples(samples)
    assert stats.p50_ms == pytest.approx(55.0, abs=1)
    assert stats.p99_ms > stats.p95_ms > stats.p90_ms > stats.p50_ms
    assert stats.min_ms == 10
    assert stats.max_ms == 100
