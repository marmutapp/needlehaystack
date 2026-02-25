# HaystackBench — Product Requirements Document

**Version:** 1.0
**Status:** Draft
**Last Updated:** 2025-01-01

---

## 1. Project Overview

### 1.1 Summary

HaystackBench is a professional, open-source evaluation framework for testing and benchmarking the long-context retrieval and reasoning capabilities of large language models (LLMs). It implements the "Needle in a Haystack" (NIAH) test family and extends it with a comprehensive suite of task types covering retrieval, reasoning, and logical inference.

### 1.2 Problem Statement

As LLMs increasingly claim to support context windows of 128K, 200K, and even 1M tokens, there is a critical need for rigorous, reproducible tooling to evaluate whether models actually *use* this context effectively. Existing tools (gkamradt's original NIAH script, NeedleBench) are either:

- Too narrow (only S-RT single-needle retrieval)
- Poorly documented (no methodology papers)
- Not easily extensible (hard to add new models or task types)
- Missing a professional UI for non-CLI users
- Not designed for multi-model comparison

HaystackBench solves all of these problems.

### 1.3 Goals

1. Provide a comprehensive, reproducible NIAH evaluation suite covering 8+ task types
2. Support 7+ LLM providers with a clean extensibility model
3. Offer both a professional CLI and a web UI
4. Produce publication-quality visualizations (heatmaps, radar charts)
5. Enable multi-model comparison in a single run
6. Be fully self-contained (no mandatory cloud services, no telemetry)
7. Be easy to install and use in 5 minutes

### 1.4 Non-Goals

- Training or fine-tuning models
- General-purpose LLM benchmarking beyond long-context tasks
- Automatic prompt optimization
- Cloud hosting or SaaS platform (self-hosted only)

---

## 2. Target Users

### Primary Users

| User Type | Description | Key Needs |
|-----------|-------------|-----------|
| ML Researchers | Academic/industry researchers studying long-context behavior | Reproducibility, methodology docs, export formats, citation support |
| ML Engineers | Engineers selecting or evaluating models for production use | Quick comparison, cost estimation, CSV/JSON export |
| LLM Developers | Teams building or fine-tuning long-context models | Continuous evaluation, checkpoint comparison, per-task granularity |
| AI Product Managers | Decision-makers evaluating model capabilities | Web UI, visual reports, no-code operation |

### Secondary Users

- Open-source contributors adding new providers or task types
- Educators teaching about LLM evaluation methodology

---

## 3. Feature List

### P0 — Must Have (MVP)

| Feature | Description |
|---------|-------------|
| S-RT Task | Single-needle retrieval with 2D heatmap output |
| M-RT Task | Multi-needle retrieval with per-needle scoring |
| M-RS Task | Multi-needle reasoning with numeric/logical synthesis |
| ATC Task | Ancestral trace challenge (chain, tree, graph) |
| Synthetic Needles | Programmatic needle generation (no model knowledge contamination) |
| Paul Graham Haystack | Standard NIAH haystack source |
| Anthropic Provider | Claude family (haiku, sonnet, opus) |
| OpenAI Provider | GPT-4o, GPT-4o-mini, GPT-4-turbo |
| Exact/Substring Scoring | For retrieval tasks |
| SQLite Storage | Persist all results locally |
| Keyring Credentials | Secure API key storage |
| 2D Heatmap Chart | Primary visualization output |
| CLI Interface | Full `haystackbench` CLI with typer |
| YAML Config | Define experiments as YAML files |
| Checkpoint/Resume | Resume interrupted runs |
| Response Caching | Avoid re-running identical cells |
| Cost Estimation | Estimate API cost before running |
| Export: JSON/CSV | Standard data export |
| HTML Report | Self-contained single-file report |

### P1 — Should Have

| Feature | Description |
|---------|-------------|
| Counting Task | Count needle occurrences |
| Key-Value Task | Retrieve value for a given key |
| Conflicting Needles | Primacy/recency bias measurement |
| Distractor Needles | Precision testing with near-miss facts |
| Google Provider | Gemini 1.5 Pro/Flash, 2.0 Flash |
| Mistral Provider | Mistral Large/Medium |
| Cohere Provider | Command-R, Command-R+ |
| Groq Provider | Llama 3.1, Mixtral via Groq API |
| Ollama Provider | Any locally running model |
| Semantic Scoring | Cosine similarity via sentence-transformers |
| LLM Judge Scoring | Model-based correctness assessment |
| Wikipedia Haystack | Fetch Wikipedia articles as haystack |
| arXiv Haystack | Fetch arXiv paper abstracts |
| Web UI (FastAPI) | FastAPI backend + REST API |
| Web UI (SvelteKit) | SvelteKit frontend with wizard |
| Radar Chart | Multi-task performance radar |
| Line Chart | Accuracy vs. context length |
| Multi-Model Comparison | Side-by-side heatmaps, difference heatmap |
| WebSocket Progress | Real-time progress streaming to UI |
| Async Concurrent Runner | Configurable concurrency with rate limiting |

### P2 — Nice to Have

| Feature | Description |
|---------|-------------|
| PDF/DOCX Haystack Upload | User-provided haystack documents |
| LLM-Generated Haystacks | Domain-specific synthetic haystacks |
| Bar Chart | Task comparison bar chart |
| Depth Profile Chart | Accuracy vs. depth line chart |
| Dark Mode UI | Light/dark theme toggle |
| Per-Cell Drill-Down | Click heatmap cell to see prompt/response |
| Colorblind Mode | Viridis/magma color schemes |
| PNG/SVG Chart Export | Export individual charts |
| CI/CD Integration | GitHub Actions, GitLab CI |
| PyPI Package | `pip install haystackbench` |
| Docker Image | One-command containerized run |

---

## 4. Technical Architecture Decisions

### 4.1 Language & Runtime

- **Python 3.10+**: Required for modern type hints (`match` statements, `ParamSpec`, etc.)
- **asyncio**: All I/O operations are async using `asyncio` and `aiohttp`
- **Pydantic v2**: Config validation and serialization

### 4.2 Database

- **SQLite** (via `aiosqlite`): Zero-setup persistence, sufficient for single-user workloads
- Schema migrations handled via simple versioned SQL scripts (no ORM overhead for MVP)

### 4.3 Web Framework

- **FastAPI**: Async-native, excellent OpenAPI docs generation, WebSocket support
- **SvelteKit**: Lightweight, fast compilation, excellent for data-heavy dashboards

### 4.4 Credential Storage

- **keyring** library: OS-native secure storage (Keychain/CredMan/Secret Service)
- Fallback: environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, etc.)
- Never store credentials in SQLite or plain files

### 4.5 Tokenization

- **tiktoken** (OpenAI's tokenizer): Used for all context length calculations as the lingua franca
- Per-provider tokenizer support: use provider-native tokenizers when available for accurate billing estimates

### 4.6 Visualization

- **matplotlib + seaborn**: Python-side heatmap and chart generation (CLI + export)
- **Apache ECharts** (via JavaScript): Interactive charts in web UI

### 4.7 Scoring

| Method | Library | Notes |
|--------|---------|-------|
| Exact match | stdlib | String normalization (lowercase, strip) |
| Substring | stdlib | Check if expected is in response |
| Semantic | `sentence-transformers` | Local model, no API needed |
| LLM Judge | provider SDK | Use cheapest model (claude-3-haiku) |
| Numeric | stdlib | Parse float/int, compare with tolerance |

---

## 5. API Provider Support Matrix

| Provider | Models | Context Window | Cost (1M in/out tokens) |
|----------|--------|---------------|------------------------|
| Anthropic | claude-3-5-haiku, claude-3-5-sonnet, claude-3-opus, claude-3-7-sonnet | 200K | $0.80/$4 to $15/$75 |
| OpenAI | gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-4.1, o3-mini | 128K | $2.50/$10 to $30/$60 |
| Google | gemini-1.5-pro, gemini-1.5-flash, gemini-2.0-flash | 1M-2M | $1.25/$5 to $3.50/$10.50 |
| Mistral | mistral-large, mistral-medium | 128K | $2/$6 to $3/$9 |
| Cohere | command-r, command-r-plus | 128K | $0.15/$0.60 to $2.50/$10 |
| Groq | llama-3.1-70b, llama-3.1-8b, mixtral-8x7b | 128K | $0.59/$0.79 (very fast) |
| Ollama | any local model | varies | Free (local compute) |

---

## 6. UI/UX Requirements

### 6.1 Web UI

- **Wizard-style** experiment creation with 6 steps
- **Real-time** progress updates via WebSocket (no polling)
- **Interactive heatmaps** with click-through to raw data
- **Cost estimation** displayed before running (with user confirmation)
- **Responsive** at 1280px minimum width
- **No external CDN dependencies** in production build

### 6.2 CLI

- **Friendly error messages** with remediation hints
- **Progress bars** using `rich` library
- **Cost estimation** shown before running, with `--yes` flag to skip confirmation
- **Colorized output** with `--no-color` override

### 6.3 Visual Design System

| Token | Value |
|-------|-------|
| Background | `#1a1f36` (deep navy) |
| Accent | `#4361ee` (electric blue) |
| Success | `#2dc653` (green) |
| Error | `#e63946` (red) |
| Warning | `#f4a261` (amber) |
| Text | `#e8ecf0` (near-white) |
| Card bg | `#252b48` |
| Font | Inter, system-ui, sans-serif |

---

## 7. Data Model

### 7.1 Experiment Configuration

An `ExperimentConfig` encodes everything needed to reproduce a run:
- Task type and task-specific parameters
- Grid dimensions (context lengths × depths × num_needles)
- Needle configuration (type, template, domain)
- Haystack configuration (source, language, padding strategy)
- Model list with provider and model ID
- Scoring configuration
- Execution constraints (concurrency, timeout, retries)

### 7.2 Result Record

Each grid cell produces one `ResultRecord`:
- Experiment ID + cell coordinates (context_length, depth, num_needles, trial)
- Model identifier
- Prompt tokens + completion tokens (for cost calculation)
- Latency in milliseconds
- Score (0.0–1.0)
- Raw response text
- Boolean `is_correct`
- Task-specific metadata (e.g., per-needle scores for M-RT)

### 7.3 Export Formats

| Format | Use Case |
|--------|----------|
| JSON | Full fidelity, programmatic consumption |
| CSV | Spreadsheet analysis, R/Python import |
| HTML | Self-contained shareable report |
| PNG | Chart images for papers/slides |
| SVG | Scalable charts for web embedding |

---

## 8. Performance & Scalability

- **Concurrency**: Up to 50 concurrent API calls (configurable, provider-dependent)
- **Caching**: Identical (model, full_prompt) pairs are cached in SQLite; second run is near-instant
- **Memory**: Haystack content is stored once; injected documents are generated on-demand
- **Large experiments**: A "full" grid (8 lengths × 20 depths × 3 trials × 2 models = 960 cells) should complete in under 4 hours with default concurrency
- **Checkpoint granularity**: Results are persisted after each cell; no work is lost on interruption

---

## 9. Security Considerations

- **Credential storage**: API keys stored via OS keyring only, never in SQLite or files
- **Environment variable fallback**: `PROVIDER_API_KEY` env vars supported for CI/CD
- **No telemetry**: Zero data sent to any external service except the user-specified LLM providers
- **Local-first**: All data stays on the user's machine
- **Input validation**: All user inputs validated via Pydantic before execution
- **YAML safety**: Use `yaml.safe_load` only (no arbitrary Python object deserialization)
- **SQL injection**: Use parameterized queries throughout (no string interpolation in SQL)

---

## 10. Open-Source Licensing

- **License**: MIT License
- **Contribution model**: GitHub PRs with required review
- **Code of Conduct**: Contributor Covenant 2.1
- **CLA**: None required (MIT is permissive)
- **CI requirements for PRs**: All tests pass, coverage ≥80%, ruff + mypy clean

---

## 11. Success Metrics

| Metric | Target |
|--------|--------|
| Time to first result | < 5 minutes from `pip install` |
| CLI usability | Complete S-RT test with one command |
| Code coverage | ≥ 80% |
| Type coverage | 100% public API has type hints |
| Documentation completeness | All public classes/functions have docstrings |
| Provider support | 7 providers at launch |
| Task type support | 8 task types at launch |
