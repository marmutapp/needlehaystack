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

[Unreleased]: https://github.com/YOUR_ORG/haystackbench/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/YOUR_ORG/haystackbench/releases/tag/v0.1.0
