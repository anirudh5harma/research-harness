"""
DSPy Training & Optimization — Eval tracing, training data collection, prompt optimization.
Integrated into the agentic loop: runs are traced, guards evaluate, DSPy optimizes prompts.
"""

import json
import os
import time
import hashlib
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from .guardrails import run_all_guards, GuardResult


# ── Eval Trace ───────────────────────────────────────────────────────

TRACE_DIR = os.path.expanduser("~/.deep-research/traces")
OPTIMIZED_DIR = os.path.expanduser("~/.deep-research/optimized")
os.makedirs(TRACE_DIR, exist_ok=True)
os.makedirs(OPTIMIZED_DIR, exist_ok=True)


@dataclass
class EvalTrace:
    """A record of one research run for DSPy training."""
    id: str
    topic: str
    mode: str                     # "standard" or "business"
    timestamp: float
    elapsed_seconds: float
    model: str
    report_length: int
    citation_count: int
    guard_results: dict           # {name: GuardResult}
    overall_score: float
    user_rating: Optional[float] = None  # Set later by user feedback
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "topic": self.topic,
            "mode": self.mode,
            "timestamp": self.timestamp,
            "elapsed_seconds": self.elapsed_seconds,
            "model": self.model,
            "report_length": self.report_length,
            "citation_count": self.citation_count,
            "guard_results": {
                name: {
                    "passed": gr.passed,
                    "score": gr.score,
                    "warnings": gr.warnings,
                }
                for name, gr in self.guard_results.items()
            },
            "overall_score": self.overall_score,
            "user_rating": self.user_rating,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def compute_eval_trace(
    topic: str,
    mode: str,
    report: str,
    elapsed: float,
    model: str,
    user_rating: Optional[float] = None,
) -> EvalTrace:
    """Compute quality metrics from a completed research run."""
    import re
    
    # Count citations (heuristic)
    citation_count = len(re.findall(r'\[\d+\]|\(\d{4}\)', report)) + report.count("http")
    
    # Fake claims for guardrails check
    claims = [
        {"text": line.strip(), "source_count": 1 if "http" in line else 0, "sources": []}
        for line in report.split('\n')
        if len(line.strip()) > 80 and not line.startswith('#')
    ][:10]
    
    credibility_scores = [0.7] * min(citation_count, 10)  # Placeholder
    
    # Run guards
    guard_results = run_all_guards(report, citation_count, credibility_scores, claims)
    
    # Overall score
    guard_scores = [gr.score for gr in guard_results.values()]
    overall = sum(guard_scores) / max(len(guard_scores), 1)
    
    trace_id = hashlib.sha256(f"{topic}{time.time()}".encode()).hexdigest()[:12]
    
    return EvalTrace(
        id=trace_id,
        topic=topic,
        mode=mode,
        timestamp=time.time(),
        elapsed_seconds=elapsed,
        model=model,
        report_length=len(report),
        citation_count=citation_count,
        guard_results=guard_results,
        overall_score=round(overall, 2),
        user_rating=user_rating,
    )


def save_eval_trace(trace: EvalTrace) -> str:
    """Save eval trace to disk. Returns the trace file path."""
    path = os.path.join(TRACE_DIR, f"{trace.id}.json")
    with open(path, "w") as f:
        json.dump(trace.to_dict(), f, indent=2)
    return path


def list_traces(limit: int = 20) -> list[EvalTrace]:
    """List recent eval traces."""
    traces = []
    for fname in sorted(os.listdir(TRACE_DIR), reverse=True)[:limit]:
        if fname.endswith('.json'):
            try:
                with open(os.path.join(TRACE_DIR, fname)) as f:
                    data = json.load(f)
                trace = EvalTrace(
                    id=data["id"], topic=data["topic"], mode=data["mode"],
                    timestamp=data["timestamp"], elapsed_seconds=data["elapsed_seconds"],
                    model=data["model"], report_length=data["report_length"],
                    citation_count=data["citation_count"],
                    guard_results={
                        name: GuardResult(**gr) if isinstance(gr, dict) else gr
                        for name, gr in data["guard_results"].items()
                    },
                    overall_score=data["overall_score"],
                    user_rating=data.get("user_rating"),
                )
                traces.append(trace)
            except (json.JSONDecodeError, KeyError):
                pass
    return traces


# ── DSPy Training ────────────────────────────────────────────────────

def train_from_traces() -> dict:
    """
    Train DSPy pipeline from collected eval traces.
    Falls back to lightweight optimization if DSPy is unavailable.
    """
    traces = list_traces(limit=30)
    if len(traces) < 3:
        return {"status": "insufficient_data", "traces_available": len(traces), "needed": 3}
    
    # Try DSPy first
    from .pipeline import build_dspy_pipeline, optimize_with_examples, ResearchExample
    
    pipeline_result = build_dspy_pipeline()
    if pipeline_result.get("status") == "ready":
        # Full DSPy optimization
        examples = []
        for t in traces:
            if t.overall_score >= 0.3:
                examples.append(ResearchExample(query=t.topic, quality_score=t.overall_score))
        
        if len(examples) >= 3:
            result = optimize_with_examples(pipeline_result, examples)
            if result.get("optimized"):
                path = os.path.join(OPTIMIZED_DIR, "pipeline.json")
                try:
                    result["pipeline"].save(path)
                    return {"status": "trained", "traces_used": len(examples), "pipeline_saved": path}
                except Exception as e:
                    return {"status": "trained_but_save_failed", "error": str(e)}
    
    # Lightweight fallback: compute simple statistics and save as optimization hints
    scores = [t.overall_score for t in traces]
    citations = [t.citation_count for t in traces]
    costs = [t.estimated_cost_usd for t in traces if t.estimated_cost_usd > 0]
    
    summary = {
        "status": "lightweight_trained",
        "traces_used": len(traces),
        "avg_score": round(sum(scores) / len(scores), 2),
        "best_score": round(max(scores), 2),
        "avg_citations": round(sum(citations) / len(citations), 1),
        "avg_cost": round(sum(costs) / max(len(costs), 1), 4) if costs else 0,
        "total_cost": round(sum(costs), 4) if costs else 0,
        "hints": _compute_optimization_hints(traces),
    }
    
    path = os.path.join(OPTIMIZED_DIR, "pipeline.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    
    return {**summary, "pipeline_saved": path}


def _compute_optimization_hints(traces: list) -> list[str]:
    """Compute simple optimization hints from trace data."""
    hints = []
    
    avg_score = sum(t.overall_score for t in traces) / max(len(traces), 1)
    avg_citations = sum(t.citation_count for t in traces) / max(len(traces), 1)
    
    if avg_citations < 2:
        hints.append("LOW_CITATIONS: Prompt subagents to include more source citations in reports")
    if avg_score < 0.5:
        hints.append("LOW_QUALITY: Consider longer research (increase max_iterations)")
    
    # Check guard patterns
    bias_fails = sum(1 for t in traces 
                     if not t.guard_results.get('bias', type('',(),{'passed':True})()).passed)
    if bias_fails > len(traces) / 2:
        hints.append("BIAS_DETECTED: Add counter-argument requirements to reporter prompt")
    
    hallucination_fails = sum(1 for t in traces
                              if not t.guard_results.get('hallucination', type('',(),{'passed':True})()).passed)
    if hallucination_fails > len(traces) / 2:
        hints.append("HALLUCINATION_RISK: Strengthen fact-check requirements in orchestrator prompt")
    
    # Cost optimization
    costs = [t.estimated_cost_usd for t in traces if t.estimated_cost_usd > 0]
    if costs:
        avg_cost = sum(costs) / len(costs)
        hints.append(f"COST_BENCHMARK: Average cost per run is ${avg_cost:.4f}")
    
    return hints


def load_optimized_prompts() -> Optional[dict]:
    """
    Load DSPy-optimized system prompts for each agent role.
    Returns None if no optimized prompts exist.
    """
    path = os.path.join(OPTIMIZED_DIR, "pipeline.json")
    if not os.path.exists(path):
        return None
    
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ── Subagent Prompt Overrides ────────────────────────────────────────

def get_optimized_prompt(agent_role: str, default_prompt: str) -> str:
    """
    Return the DSPy-optimized prompt for an agent role if available,
    otherwise return the default.
    """
    optimized = load_optimized_prompts()
    if optimized:
        role_prompts = optimized.get("role_prompts", {})
        if agent_role in role_prompts:
            return role_prompts[agent_role]
    return default_prompt
