# Interview Notes — AI Infrastructure Validation Framework

## What this project demonstrates

**Core skill:** Designing validation suites for AI inference infrastructure — exactly what ML platform and AI QA engineers do in production.

## Key talking points

### "Walk me through this project"
"I built a validation framework that can test any OpenAI-compatible inference backend — vLLM, Ollama, or cloud APIs — through a unified interface. It measures health, latency percentiles (P50 through P99), streaming TTFB, concurrent throughput, and can detect regressions between model versions. The backends are abstracted behind an `InferenceBackend` ABC so adding a new server takes about 30 lines."

### On the architecture decision
"I used an ABC rather than duck typing so that adding a new backend is forced to implement all required methods — health, complete, stream, list_models. This makes it impossible to ship a half-implemented backend."

### On regression detection
"The regression detector takes two `ValidationResult` objects and computes percentage deltas on latency and throughput metrics. Each metric has a configurable threshold — default 20% for P99 latency. This can gate deployments in CI."

### On async design
"`validate_concurrent_throughput` launches N coroutines via `asyncio.gather` — no threading, no multiprocessing. Each worker shares a lock only when writing to shared counters. This is how production load generators work."

## Questions they might ask

**Q: How would you extend this for a production environment?**
Replace MockBackend with real backends. Add Redis for result persistence. Add Prometheus metrics export. Wire to alerting (PagerDuty) when thresholds breach.

**Q: How is this different from just running locust or k6?**
locust/k6 test HTTP endpoints generically. This framework understands LLM-specific metrics: TTFB vs total latency, token throughput, streaming chunk rate, model availability by name.

**Q: What would you add next?**
- Model accuracy benchmarking (MMLU, HellaSwag) alongside latency
- Canary comparison: route 5% of traffic to new model, compare distributions
- Alerting on P99 SLA breach

## Technical depth questions

**Q: Why numpy for percentiles rather than statistics module?**
`statistics.quantiles` exists but numpy is ~50x faster on large arrays and already a transitive dependency through most ML stacks.

**Q: How would regression detection work across time, not just two snapshots?**
Store results in a time-series DB (InfluxDB or TimescaleDB), compute rolling baseline as 7-day P95, flag when current run exceeds baseline + threshold.
