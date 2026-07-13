"""Core data models for the AI Infrastructure Validation Framework."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    SKIP = "SKIP"
    WARN = "WARN"


class BackendType(str, Enum):
    VLLM = "vllm"
    OLLAMA = "ollama"
    OPENAI = "openai"
    OPENAI_COMPATIBLE = "openai_compatible"
    MOCK = "mock"


@dataclass
class LatencyStats:
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    samples: int

    @classmethod
    def from_samples(cls, samples_ms: list[float]) -> "LatencyStats":
        import numpy as np
        arr = np.array(samples_ms)
        return cls(
            p50_ms=float(np.percentile(arr, 50)),
            p90_ms=float(np.percentile(arr, 90)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            mean_ms=float(np.mean(arr)),
            min_ms=float(np.min(arr)),
            max_ms=float(np.max(arr)),
            samples=len(samples_ms),
        )


@dataclass
class ThroughputStats:
    requests_per_second: float
    tokens_per_second: float
    total_requests: int
    total_tokens: int
    duration_seconds: float
    concurrent_users: int
    error_rate: float


@dataclass
class StreamingResult:
    ttfb_ms: float          # Time to first byte
    total_ms: float
    chunks: int
    tokens: int
    tokens_per_second: float
    complete: bool


@dataclass
class ValidationResult:
    name: str
    backend: BackendType
    status: Status
    message: str
    duration_ms: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    latency: Optional[LatencyStats] = None
    throughput: Optional[ThroughputStats] = None
    streaming: Optional[StreamingResult] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class RegressionResult:
    metric: str
    baseline_value: float
    current_value: float
    delta_pct: float
    threshold_pct: float
    status: Status
    model_version_baseline: str
    model_version_current: str

    @property
    def regressed(self) -> bool:
        return self.status == Status.FAIL


@dataclass
class ValidationSuite:
    name: str
    backend: BackendType
    model: str
    results: list[ValidationResult] = field(default_factory=list)
    regressions: list[RegressionResult] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: Optional[str] = None

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.status == Status.PASS)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == Status.FAIL)

    @property
    def warned(self) -> int:
        return sum(1 for r in self.results if r.status == Status.WARN)

    @property
    def overall_status(self) -> Status:
        if any(r.status == Status.FAIL for r in self.results):
            return Status.FAIL
        if any(r.status == Status.WARN for r in self.results):
            return Status.WARN
        return Status.PASS
