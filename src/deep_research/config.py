"""
Configuration for Deep Research Agent Harness.
Loads from environment variables, with optional .env file support.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

# ── Load .env file if present ────────────────────────────────────────

def _load_dotenv():
    """Load .env from project root or current directory."""
    for search in [Path.cwd(), Path(__file__).resolve().parent.parent.parent]:
        env_file = search / ".env"
        if env_file.exists():
            with open(env_file) as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        key, _, val = line.partition("=")
                        key, val = key.strip(), val.strip().strip('"').strip("'")
                        if key and key not in os.environ:
                            os.environ[key] = val
            return str(env_file)
    return None

_dotenv_loaded = _load_dotenv()


@dataclass
class Config:
    # ── Anthropic ────────────────────────────────────────────
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", "")
    )
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 4096
    thinking_budget: int = 16000  # extended thinking tokens

    # ── Research Parameters ──────────────────────────────────
    max_research_depth: int = 3       # query decomposition levels
    max_sources_per_query: int = 5    # sources to fetch per sub-query
    min_source_credibility: float = 0.4
    report_max_tokens: int = 16000

    # ── Guardrails ───────────────────────────────────────────
    require_citations: bool = True
    cross_verify_threshold: int = 2   # min independent sources for claims
    hallucination_check: bool = True

    # ── Memory ───────────────────────────────────────────────
    memory_path: str = field(
        default_factory=lambda: os.path.expanduser("~/.deep-research/memory")
    )
    session_max_turns: int = 50

    # ── Business Analysis ────────────────────────────────────
    tam_confidence: float = 0.8
    pmf_threshold: float = 0.6
    competitor_max: int = 15

    # ── DSPy ─────────────────────────────────────────────────
    dspy_enabled: bool = True
    dspy_model: str = "anthropic/claude-sonnet-4-6"

    # ── Orchestration ────────────────────────────────────────
    max_tool_iterations: int = 15     # max agentic loop iterations
    subagent_max_iterations: int = 10  # max iterations for subagents (increased per optimization hint)
    parallel_subagents: bool = False  # run subagents in parallel (future)


config = Config()
