# Changelog

All notable changes to HaystackBench will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added
- Initial project scaffold
- Complete documentation (PRD, METHODOLOGY, ARCHITECTURE, ROADMAP)
- Core engine: needle generation, haystack building, injection, evaluation, runner
- Task implementations: S-RT, M-RT, M-RS, ATC, Counting, Key-Value, Conflicting
- Provider support: Anthropic, OpenAI, Google, Mistral, Cohere, Groq, Ollama
- Pydantic config schema with YAML support
- SQLite storage with checkpoint/resume
- OS keyring credential management
- Visualization: heatmap, radar, line chart, HTML report
- CLI interface (typer + rich)
- Web UI: FastAPI backend + SvelteKit frontend
- Unit and integration tests

### Added (post-v0.1.0 enhancements)

**Large context support**
- `large_context` preset: 128K–1M tokens × 11 depths
- `needlebench_1m` preset: replicates NeedleBench evaluation up to 1M-token windows
- "1M" context length now consistently uses 1,000,000 tokens (decimal, not the 1,048,576 binary approximation) for compatibility with Gemini and other providers that advertise exactly 1M

**Context window guardrails**
- Pre-flight check in `_run_cell()` skips cells that exceed a model's advertised `max_context_tokens` rather than failing mid-run
- `estimate_cost()` now returns a `skipped_by_model` dict listing context lengths that would be skipped for each model, so users know before running
- Non-transient error detection extended to cover `context_length_exceeded`, `prompt is too long`, and related patterns across all providers

**Custom models**
- `CustomModelStore` (SQLite-backed): persist user-defined models beyond the built-in provider lists
- `/api/settings/models` REST CRUD: list, add/update, delete custom models
- Settings UI (`/settings`): form to register any provider/model ID with context window and pricing

**Custom needle library**
- `CustomNeedleStore` (SQLite-backed): persist reusable needle/expected-answer pairs with optional labels and custom question text
- `/api/settings/needles` REST CRUD: list, add, update, delete custom needles
- Settings UI: needle library management panel
- Experiment wizard: optional step to select custom needles from the library; selected needles are embedded into the experiment config (self-contained even if library entries are later deleted), cycled across cells
- `CustomNeedleSpec` added to `ExperimentConfig` schema

**Multi-needle improvements**
- `depth_distribution` config field with four strategies: `uniform`, `centered`, `random`, `bookends`
- Experiment wizard exposes distribution selector when a multi-needle task type is chosen
- **Depth-sweep deduplication**: for `uniform` and `bookends` distributions, needle placement is independent of `base_depth`. `_build_cells()` now collapses the depth sweep to a single representative value (0.5) when `num_needles > 1`, eliminating redundant identical tests and reducing cell count accordingly

**Scoring**
- `SingleRetrievalTask.default_scoring_method` changed to `"auto"`: numeric values are scored with 1% relative tolerance (handles model rounding/formatting), falling back to substring for non-numeric needles

**Results & visualization**
- `GET /api/results/{id}/cells` endpoint returns per-cell detail including full needle text, expected answer, model response, evaluation explanation, and actual injection depths
- Results page: summary panel (accuracy, cost, elapsed time, model/task metadata) and click-to-expand cell detail panel
- Runner saves `needle_texts`, `expected_answer`, `actual_depths`, `question`, and truncated `haystack_text` in cell metadata for inspection without re-running
- `update_experiment_summary()` persists `accuracy`, `cells_correct`, `elapsed_seconds`, `cost_usd` to the `experiments` table after a run completes
- `heatmap_to_echarts()` now returns `{context_lengths, depth_percents, data}` — the format the frontend `initHeatmap()` expects — rather than the internal ECharts option dict

---

## [0.1.0] - 2025-01-01

### Added
- Initial release
- S-RT single-needle retrieval task
- Anthropic and OpenAI provider support
- Paul Graham haystack source
- 2D heatmap visualization
- JSON/CSV/HTML export
- CLI with `run`, `results`, `setup`, `serve` commands
- Web UI with experiment wizard and results dashboard
- SQLite persistence with checkpoint/resume
- Response caching

[Unreleased]: https://github.com/marmutapp/needlehaystack/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/marmutapp/needlehaystack/releases/tag/v0.1.0
