# Deep Research Agent Harness

> Multi-agent deep research system — web dashboard, CLI, Python API. Built on Anthropic Agent SDK + DSPy optimization.

## Quick Start

```bash
pip install -e .
export ANTHROPIC_API_KEY="sk-ant-..."
python3 server.py                      # Web dashboard → http://localhost:8777
# or
deep-research "What is the market for AI code assistants?"
```

## Architecture

```
                         ┌──────────────────────┐
                         │  Web Dashboard       │  ← http://localhost:8777
                         │  (local HTML/JS)     │     live progress, TOC, history
                         └──────────┬───────────┘
                                    │
                         ┌──────────┴───────────┐
                         │  Orchestrator Agent  │  ← BetaToolRunner
                         │  (decision-making)   │     coordinates subagents
                         └──────┬───────────────┘
                                │ delegates via @beta_tool
         ┌──────────────────────┼──────────────────────┬──────────────────────┐
         ▼                      ▼                      ▼                      ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│   Researcher    │  │    Analyst      │  │  Fact-Checker   │  │    Reporter     │
│  web_search     │  │  synthesize     │  │  cross-ref      │  │  format         │
│  web_fetch      │  │  pattern_detect │  │  verify         │  │  cite           │
│  source_eval    │  │  memory_recall  │  │  hallucination  │  │  structure      │
└─────────────────┘  └─────────────────┘  └─────────────────┘  └─────────────────┘
         │                      │                      │                      │
         └──────────────────────┴──────────────────────┴──────────────────────┘
                                    │
                         ┌──────────┴───────────┐
                         │    Guardrails        │
                         │  credibility · consis-│
                         │  tency · hallucination│
                         │  bias detection       │
                         └──────────┬───────────┘
                                    │
                         ┌──────────┴───────────┐
                         │    Memory + DSPy     │
                         │  JSON keyword store  │
                         │  BootstrapFewShot    │
                         │  MIPRO optimization  │
                         └──────────────────────┘
```

Each subagent is a **BetaToolRunner** (Anthropic SDK) with specialized tools. The orchestrator delegates via `@beta_tool` functions.

## Interfaces

| Interface | Command | Description |
|-----------|---------|-------------|
| **Web Dashboard** | `python3 server.py` | Full web UI at `http://localhost:8777` — live activity feed, collapsible sections, TOC, theme toggle, report history |
| **CLI** | `deep-research "topic"` | Terminal research with multiple modes |
| **Python API** | `from deep_research.orchestrator import ...` | Programmatic research invocation |

## Features

### Research Pipeline
- **Query Decomposition** — Breaks complex topics into targeted search queries
- **Multi-Source Web Search** — DuckDuckGo, Wikipedia, Hacker News, Semantic Scholar, Brave (optional). Zero API keys required for search — works with just the Anthropic key
- **Hermes Bridge** — Browser-based search fallback for rich results via file-based IPC
- **Web Fetch** — HTML text extraction with intelligent stripping of scripts, nav, and ads
- **Source Evaluation** — Domain authority + content signals + recency scoring (0–1)
- **Insight Synthesis** — Pattern detection, theme identification, contradiction flagging
- **Fact Verification** — Cross-reference claims against web sources; VERIFIED / LIKELY / UNVERIFIED / DISPUTED verdicts
- **Report Generation** — Polished markdown reports with auto-save to A4-printable HTML

### Business Validation Suite
- **PMF Analysis** — Product-Market Fit signals across 5 dimensions (pain point intensity, existing demand, retention/WOM, willingness to pay, market pull vs push)
- **TAM/SAM/SOM** — Top-down, bottom-up, and comparables-based market sizing
- **Competitive Landscape** — Direct/indirect/entrant/substitute mapping, moats, blue ocean
- **Business Model** — Revenue models, pricing, unit economics, GTM strategy, 3-year projections

### Guardrails
- **Source Credibility** — Domain authority + content signals + recency scoring
- **Cross-Consistency** — Minimum 2 independent sources per major claim
- **Hallucination Detection** — Unsupported stats, absolute language, low citation coverage
- **Bias Detection** — Loaded language, missing counterpoints, echo chamber detection

### Memory
- Persistent JSON-backed knowledge store at `~/.deep-research/memory/`
- Deterministic keyword search — no vector DB, no embedding model
- Auto-save after every research run for cross-session recall
- Citation tracking for provenance

### DSPy Optimization
- Automatic prompt optimization via `BootstrapFewShot` + `MIPRO`
- Metric-driven quality improvement (source diversity, citation accuracy, etc.)
- Collects eval traces from every run → `deep-research --train` optimizes prompts
- Optimized pipeline save/load at `~/.deep-research/optimized/`

### Reporting
- **Markdown** — Clean, structured with citations, confidence levels, limitations, alternatives, recommendations
- **HTML** — A4-printable, auto section numbering, collapsible sections in the dashboard
- **Live Activity Feed** — Web dashboard shows each subagent's progress as it happens

## Installation

```bash
git clone <repo-url>
cd deep-research-harness
pip install -e .

# Only one API key required:
export ANTHROPIC_API_KEY="sk-ant-..."

# Optional: Brave Search API key for richer results
export BRAVE_API_KEY="BS..."
```

## Usage

### Web Dashboard

```bash
python3 server.py
# or: bash start-server.sh
# Open http://localhost:8777
```

The dashboard provides:
- Full-text query input with mode toggle (Research / Validate Business)
- Live activity feed showing subagent progress
- Progress bar with elapsed time and cost estimates
- Collapsible report sections with auto-generated table of contents
- Download/Open HTML report, Copy markdown
- Research history sidebar (localStorage)
- Dark/light theme toggle
- Keyboard shortcuts (`/` to focus, `Cmd+Enter` to submit, `Esc` to cancel)

### CLI

```bash
# Standard deep research
deep-research "What is the market size for AI code assistants?"

# Business validation (shorthand)
deep-research validate "A marketplace for verified carbon credits"

# Business validation (flag style)
deep-research --mode business "AI-powered medical diagnosis" \
  --target-market "Enterprise radiology departments" \
  --industry "Healthcare AI"

# Save report to file
deep-research --output report.md "Quantum computing in finance"

# System health check
deep-research --doctor

# Test search source connectivity
deep-research --search-test

# Train DSPy pipeline from collected runs
deep-research --train

# Raw JSON output
deep-research --json "Your topic"

# Custom model and iteration limit
deep-research --model claude-opus-4-7 --max-iterations 20 "Deep dive topic"
```

### Python API

```python
from deep_research.orchestrator import run_deep_research, run_business_validation_research

# General research
result = run_deep_research("What is PMF for Notion-like tools in 2025?")
print(result.report)

# Business validation
result = run_business_validation_research(
    product_description="A developer tool that auto-generates API documentation",
    target_market="SaaS engineering teams with 10-100 developers",
    industry="Developer Tools",
    geography="global",
)
print(result.report)
print(f"Cost: ${result.estimated_cost_usd:.4f}")
```

## Configuration

All configuration via environment variables (or `.env` file) with sensible defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | **Required.** Your Anthropic API key |
| `BRAVE_API_KEY` | — | Optional. Brave Search API key (not needed for basic search) |
| `LLM_MODEL` | `claude-sonnet-4-6` | Anthropic model to use |
| `MAX_TOOL_ITERATIONS` | `15` | Max orchestrator agentic loop iterations |
| `SUBAGENT_MAX_ITERATIONS` | `10` | Max iterations per subagent |
| `DSPY_ENABLED` | `true` | Enable DSPy optimization |
| `MAX_SOURCES` | `5` | Sources to fetch per sub-query |
| `REQUIRE_CITATIONS` | `true` | Enforce citation requirements |
| `CROSS_VERIFY_THRESHOLD` | `2` | Min independent sources for claims |

## Project Structure

```
deep-research-harness/
├── server.py                          # HTTP server + full web dashboard UI
├── start-server.sh                    # Convenience launcher
├── src/deep_research/
│   ├── __init__.py                    # Package init, version
│   ├── config.py                      # Env vars + defaults (.env loader, dataclass)
│   ├── tools.py                       # web_search (multi-source), web_fetch, evaluate_source, memory
│   ├── agents.py                      # Subagent definitions (researcher, analyst, fact-checker, reporter)
│   ├── orchestrator.py                # Main orchestrator (BetaToolRunner + ResearchResult + memory auto-save)
│   ├── guardrails.py                  # Source credibility, cross-consistency, hallucination, bias
│   ├── business.py                    # PMF, TAM, competition, business model analysis subagents
│   ├── pipeline.py                    # DSPy modules, metrics, optimization pipeline
│   ├── training.py                    # Eval trace collection, DSPy training from traces, optimization hints
│   ├── search_test.py                 # Search source connectivity diagnostics
│   ├── cli.py                         # CLI with --doctor, --train, --search-test, --json, etc.
│   └── async_agents.py                # Async subagent variants (future use)
├── pyproject.toml
├── requirements.txt
├── ARCHITECTURE.md                    # Detailed architecture documentation
└── README.md
```

## How It Works

### Orchestrator → Subagent Pattern

The **Orchestrator** is a single `BetaToolRunner` with 5 delegation tools:
`delegate_research`, `delegate_analysis`, `delegate_factcheck`, `delegate_business_validation`, `generate_report`.

Each tool spins up a **subagent** — a separate `BetaToolRunner` with specialized tools and system prompts. Subagent failures return structured error JSON (not crashes), allowing the orchestrator to recover or retry.

### Search Architecture

```
web_search(query)
  ├── 1. Hermes Bridge (browser-based, zero API keys)
  ├── 2. Brave Search API (if BRAVE_API_KEY is set)
  ├── 3. Wikipedia API (general knowledge)
  ├── 4. Hacker News Algolia API (tech/business trends)
  ├── 5. Semantic Scholar API (academic papers)
  └── 6. DuckDuckGo HTML scraping (fallback)
```

All sources work with zero API keys. Brave is optional for richer commercial results.

### Memory (not LLM-driven)

- Deterministic JSON store at `~/.deep-research/memory/`
- Keyword search via `_index.json`
- Auto-save extracts executive summaries after every run
- Cross-session recall: finds prior research on similar topics

### DSPy Integration

1. **Signatures** — Structured input→output for each research stage
2. **Modules** — `ChainOfThought` modules for decomposition, synthesis, reporting
3. **Optimizers** — `BootstrapFewShot` learns from successful runs, `MIPRO` refines prompts
4. **Training** — Every run produces an eval trace; `deep-research --train` optimizes from collected traces

### Guardrail Flow

```
Source Found → evaluate_source()
  ├── score > 0.6 → Accept
  └── score ≤ 0.6 → Flag Low Credibility
       ↓
Claim Extracted → hallucination_detect()
  ├── clean → Include in Report
  └── flagged → Send to Fact-Checker
       ├── corroboration ≥ 2 sources → Include
       └── corroboration < 2 → Downgrade Confidence
            ↓
Final Report → run_all_guards() — credibility, consistency, hallucination, bias
```

## Cost

```
Cost ≈ (input_tokens / 1M) × $3.00 + (output_tokens / 1M) × $15.00

Standard Research:    2–4 research calls + analysis + factcheck + report ≈ $0.04–$0.08
Business Validation:  1 business suite + factcheck + report ≈ $0.05–$0.10
Simple Questions:     1 research call + report ≈ $0.02
```

## License

MIT
