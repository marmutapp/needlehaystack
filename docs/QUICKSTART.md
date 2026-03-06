# HaystackBench Quick Start

Get your first NIAH evaluation running in 5 minutes.

## 1. Install

```bash
pip install haystackbench

# Or with all provider SDKs and optional features:
pip install "haystackbench[all]"
```

Requires Python 3.10+.

## 2. Add API Keys

### Option A: Interactive setup (stores in OS keyring — recommended)
```bash
haystackbench setup
```

### Option B: Environment variables (good for CI/CD)
```bash
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...
```

### Verify connectivity
```bash
haystackbench models list
haystackbench models test anthropic
```

## 3. Run Your First Test

### Quickest option — use a preset
```bash
haystackbench run s-rt \
  --provider anthropic \
  --model claude-3-5-haiku-20241022 \
  --preset quick
```

This runs ~15 API calls (3 context lengths × 5 depths × 1 trial) and takes about 2-5 minutes.

### With custom grid
```bash
haystackbench run s-rt \
  --provider openai \
  --model gpt-4o-mini \
  --context-lengths 4096,16384,65536 \
  --depths 0,25,50,75,100 \
  --output my_results/
```

## 4. View Results

```bash
# List all experiments
haystackbench results list

# Summary table
haystackbench results show <experiment_id>

# Generate heatmap PNG
haystackbench results plot <experiment_id>

# Export full HTML report
haystackbench results export <experiment_id> --format html

# Export raw data as CSV for analysis
haystackbench results export <experiment_id> --format csv
```

## 5. Try Multi-Model Comparison

Create a YAML config:

```yaml
# experiments/comparison.yaml
name: "Claude vs GPT-4o"
task_type: s_rt
context_lengths: [4096, 16384, 65536, 131072]
depth_percents: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
trials_per_cell: 1
models:
  - provider: anthropic
    model: claude-3-5-sonnet-20241022
  - provider: openai
    model: gpt-4o
scoring:
  method: substring
```

Run it:
```bash
haystackbench run --config experiments/comparison.yaml
```

## 6. Use the Web UI

```bash
haystackbench serve
```

Open http://localhost:8080 in your browser for:
- Experiment creation wizard (task type, haystack, models, custom needles)
- Real-time progress tracking with live cell grid
- Interactive heatmap visualization
- Cell-level drill-down (click any result row to see needle, expected answer, full response, and evaluation explanation)
- Result comparison across models

### Settings

Visit **Settings** (http://localhost:8080/settings) to:

- **Register custom models** — add any provider/model ID not in the built-in list, with its context window size and pricing for cost estimation
- **Manage your needle library** — create reusable needle/expected-answer pairs that can be selected in the experiment wizard for domain-specific evaluations

## Common Patterns

### Test a model's maximum effective context
```bash
haystackbench run s-rt \
  --provider anthropic \
  --model claude-3-7-sonnet-20250219 \
  --preset large_context   # 128K, 256K, 512K, 1M × 11 depths
```

### Large-context sweep up to 1M tokens (Gemini)
```bash
haystackbench run s-rt \
  --provider google \
  --model gemini-2.5-flash \
  --preset needlebench_1m
```
Cells that exceed a model's advertised context window are skipped automatically — run `haystackbench run --dry-run` first to see which cells will be skipped before spending budget.

### Multi-needle reasoning test
```bash
haystackbench run m-rs \
  --provider anthropic \
  --model claude-sonnet-4-6 \
  --num-needles 5 \
  --depth-distribution centered \  # cluster needles around each depth sweep point
  --context-lengths 32768,131072
```

> **Tip:** For `uniform` or `bookends` distributions the depth axis is meaningless (all depths produce identical placement). HaystackBench collapses the depth sweep to a single cell automatically, so you won't pay for redundant API calls.

### Local models with Ollama
```bash
# First, start Ollama and pull a model:
# ollama pull llama3.1:8b

haystackbench run s-rt \
  --provider ollama \
  --model llama3.1:8b \
  --preset quick
```

## Next Steps

- Read the [Methodology](METHODOLOGY.md) to understand how scoring works
- Browse [examples/](../examples/) for Python API usage
- See [ARCHITECTURE.md](ARCHITECTURE.md) to understand the codebase
- Check [ROADMAP.md](ROADMAP.md) for upcoming features
