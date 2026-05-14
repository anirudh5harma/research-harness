"""
Deep Research Agent Harness
Anthropic Agent SDK-based multi-agent research system with DSPy optimization.

Architecture:
  Orchestrator (BetaToolRunner)
    ├── Research Subagent (web search, fetch, source eval)
    ├── Analysis Subagent (synthesis, pattern detection)
    ├── Fact-Check Subagent (cross-verification, hallucination guard)
    ├── Reporter Subagent (report generation, formatting)
    └── Business Subagent (PMF, TAM, competition, biz model)

Each subagent is a BetaToolRunner with specialized tools.
The orchestrator delegates via tool calls that spin up subagents.
"""

__version__ = "0.1.0"
