# 🔬 AI Infrastructure Validation Framework

Comprehensive validation suite for AI inference backends — vLLM, Ollama, OpenAI-compatible APIs, and any HTTP endpoint exposing the OpenAI `/v1` interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-yellow) ![pytest](https://img.shields.io/badge/9%20tests-passing-green) ![License](https://img.shields.io/badge/license-MIT-blue)

---

## What It Validates

| Check | Description | Implementation |
|-------|-------------|----------------|
| **Health** | Backend liveness via `/v1/models` or `/api/tags` | Real HTTP |
| **Latency** | P50/P90/P95/P99 with SLA thresholds | Real async timing |
| **Streaming** | TTFB and chunk rate via SSE | Real streaming |
| **Concurrent Throughput** | req/s and tok/s under N users | Real `asyncio.gather` |
| **Model Listing** | Confirm expected models are served | Real HTTP |
| **Regression Detection** | Latency/throughput delta across versions | Computed from real runs |

> **Note:** The `--backend mock` mode uses a simulated backend with configurable latency. When pointed at a real vLLM/Ollama/OpenAI endpoint all HTTP calls are genuine.

---

## Quickstart

```bash
pip install -r requirements.txt

# No API key needed — uses mock backend
python validate.py --backend mock --samples 10 --concurrent 5

# Real Ollama (must be running locally)
python validate.py --backend ollama --url http://localhost:11434 --model llama3

# Real vLLM server
python validate.py --backend vllm --url http://localhost:8000 --model mistral --api-key none

# Real OpenAI
python validate.py --backend openai --url https://api.openai.com --model gpt-4o-mini --api-key sk-...

# Export JSON for CI artifact ingestion
python validate.py --backend mock --export results.json
```

---

## Architecture

```
validate.py  (Typer CLI)
└── src/runners/runner.py          orchestrates suite
    ├── src/validators/validators.py
    │   ├── validate_health()          → httpx GET /health or /v1/models
    │   ├── validate_latency()         → N samples, numpy percentiles
    │   ├── validate_streaming()       → SSE chunk timing, TTFB
    │   ├── validate_concurrent_throughput()  → asyncio.gather N workers
    │   ├── validate_model_listing()   → confirms model IDs
    │   └── detect_regression()        → delta % vs baseline ValidationResult
    ├── src/backends.py
    │   ├── MockBackend                configurable latency + fail_rate
    │   ├── OpenAICompatBackend        works for vLLM, OpenAI, any /v1 server
    │   └── OllamaBackend              native /api/generate + /api/tags
    ├── src/models.py                  LatencyStats, ValidationResult, ValidationSuite
    └── src/reporters/reporter.py      Rich terminal tables + JSON export
```

---

## Sample Output

```
╭─────────────────── AI Infrastructure Validation ───────────────────╮
│ Backend: mock  Model: mock-model-v1                                 │
╰─────────────────────────────────────────────────────────────────────╯
┌────────────────────┬────────┬──────────┬──────────────────────────────────────┐
│ Test               │ Status │ Duration │ Details                              │
├────────────────────┼────────┼──────────┼──────────────────────────────────────┤
│ health_check       │ ✅ PASS│ 82ms     │ Backend is healthy                   │
│ model_listing      │ ✅ PASS│ 83ms     │ Found 2 model(s)                     │
│ latency            │ ✅ PASS│ 913ms    │ P50=90ms P95=100ms P99=100ms         │
│ streaming          │ ✅ PASS│ 186ms    │ TTFB=22ms chunks=11 49.4tok/s        │
│ concurrent_through │ ✅ PASS│ 375ms    │ 4 users | 42 req/s | 771 tok/s       │
└────────────────────┴────────┴──────────┴──────────────────────────────────────┘
Overall: ✅ PASS  Passed: 5  Failed: 0  Regressions: 0
```

---

## CI Integration

```yaml
# .github/workflows/ci.yml — runs on every push
- run: pytest tests/ -v --asyncio-mode=auto          # 9 unit tests
- run: python validate.py --backend mock --export results.json
- uses: actions/upload-artifact@v4
  with:
    path: results.json
```

---

## Connecting a Real Backend

| Backend | Requirement | Command |
|---------|-------------|---------|
| vLLM | `pip install vllm && python -m vllm.entrypoints.openai.api_server --model mistralai/Mistral-7B-v0.1` | `--backend vllm --url http://localhost:8000` |
| Ollama | [Install Ollama](https://ollama.ai) + `ollama pull llama3` | `--backend ollama` |
| OpenAI | `OPENAI_API_KEY` env var | `--backend openai --api-key $OPENAI_API_KEY` |
| Any OpenAI-compat | Any server exposing `/v1/chat/completions` | `--backend openai_compatible --url http://...` |
