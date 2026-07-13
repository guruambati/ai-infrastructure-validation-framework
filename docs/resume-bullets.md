# Resume Bullets — AI Infrastructure Validation Framework

## Senior/Lead level

- Built async AI infrastructure validation framework in Python supporting vLLM, Ollama, and OpenAI-compatible APIs; measures P50–P99 latency, streaming TTFB, and concurrent throughput across configurable SLA thresholds
- Implemented regression detection engine comparing latency/throughput deltas between model versions with configurable thresholds; integrated into GitHub Actions CI pipeline with JSON artifact export
- Designed unified `InferenceBackend` abstraction over heterogeneous inference servers; supports hot-swap between mock, Ollama, vLLM, and cloud endpoints with zero caller-side changes

## Mid level

- Developed Python validation suite for AI inference backends validating health, P99 latency, streaming TTFB, and concurrent throughput with Rich terminal reporting and JSON CI export
- Built async concurrent throughput validator using asyncio.gather achieving realistic multi-user load simulation; captures per-request latency distribution and error rates

## Technical summary line

**AI Infrastructure Validation:** Python · asyncio · httpx · numpy · Rich · pytest · GitHub Actions · vLLM · Ollama · OpenAI API
