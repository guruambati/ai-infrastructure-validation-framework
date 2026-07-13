"""
Main validation runner. Orchestrates all validators for a given backend.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Optional

from src.backends import InferenceBackend, create_backend
from src.models import BackendType, ValidationSuite
from src.validators.validators import (
    detect_regression,
    validate_concurrent_throughput,
    validate_health,
    validate_latency,
    validate_model_listing,
    validate_streaming,
)
from src.reporters.reporter import (
    export_json, print_regression_table,
    print_results_table, print_suite_header, print_summary,
)


async def run_validation_suite(
    backend: InferenceBackend,
    backend_type: BackendType,
    model: str = "unknown",
    suite_name: str = "AI Infrastructure Validation",
    latency_samples: int = 10,
    concurrent_users: int = 5,
    p99_threshold_ms: float = 2000.0,
    p50_threshold_ms: float = 500.0,
    ttfb_threshold_ms: float = 500.0,
    min_rps: float = 1.0,
    baseline_suite: Optional[ValidationSuite] = None,
    export_path: Optional[str] = None,
) -> ValidationSuite:

    suite = ValidationSuite(name=suite_name, backend=backend_type, model=model)

    # 1. Health
    suite.results.append(await validate_health(backend, backend_type))

    # 2. Model listing
    suite.results.append(await validate_model_listing(backend, backend_type))

    # 3. Latency
    latency_result = await validate_latency(
        backend, backend_type,
        samples=latency_samples,
        p99_threshold_ms=p99_threshold_ms,
        p50_threshold_ms=p50_threshold_ms,
    )
    suite.results.append(latency_result)

    # 4. Streaming
    suite.results.append(await validate_streaming(backend, backend_type, ttfb_threshold_ms))

    # 5. Concurrent throughput
    throughput_result = await validate_concurrent_throughput(
        backend, backend_type,
        concurrent_users=concurrent_users,
        min_rps=min_rps,
    )
    suite.results.append(throughput_result)

    # 6. Regression detection (if baseline provided)
    if baseline_suite:
        baseline_latency = next((r for r in baseline_suite.results if r.name == "latency"), None)
        baseline_throughput = next((r for r in baseline_suite.results if r.name == "concurrent_throughput"), None)

        if baseline_latency and latency_result:
            suite.regressions.extend(detect_regression(
                baseline_latency, latency_result,
                model_version_baseline=f"{baseline_suite.model}",
                model_version_current=model,
            ))
        if baseline_throughput and throughput_result:
            suite.regressions.extend(detect_regression(
                baseline_throughput, throughput_result,
                model_version_baseline=f"{baseline_suite.model}",
                model_version_current=model,
            ))

    suite.finished_at = datetime.now(timezone.utc).isoformat()

    # Report
    print_suite_header(suite)
    print_results_table(suite)
    if suite.regressions:
        print_regression_table(suite.regressions)
    print_summary(suite)

    if export_path:
        export_json(suite, export_path)

    return suite
