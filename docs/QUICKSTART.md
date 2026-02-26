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
- Experiment creation wizard
- Real-time progress tracking
- Interactive heatmap visualization
- Result comparison across models

## Common Patterns

### Test a model's maximum effective context
```bash
haystackbench run s-rt \
  --provider anthropic \
  --model claude-3-5-sonnet-20241022 \
  --context-lengths 4096,16384,32768,65536,131072,200000 \
  --depths 0,50,100 \
  --preset standard
```

### Multi-needle reasoning test
```bash
haystackbench run m-rs \
  --provider anthropic \
  --model claude-3-5-sonnet-20241022 \
  --num-needles 5 \
  --context-lengths 32768,131072
```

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
