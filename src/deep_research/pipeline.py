"""
DSPy Optimization Pipeline — Self-improving research with declarative LM programming.
Evaluates and optimizes the research pipeline using DSPy's automatic prompt optimization.

Key benefits for deep research:
1. Automatic prompt optimization for each subagent
2. Metric-driven quality improvement
3. Bootstrap few-shot learning from successful research runs
4. MIPRO for iterative prompt refinement
5. Assertion-based quality gates

Architecture:
  DSPy compiles each agent's signature and optimizes prompts based on
  evaluation metrics (citation accuracy, factuality, completeness).
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional, Callable

from .config import config


# ═══════════════════════════════════════════════════════════════════════
# DSPy Module Definitions
# ═══════════════════════════════════════════════════════════════════════

# These signatures define the structured input → output for each research stage.
# DSPy will optimize prompts for each based on training data and metrics.

RESEARCH_QUALITY_METRICS = {
    "source_diversity": "How many unique, credible sources were consulted",
    "citation_accuracy": "Are all factual claims backed by a cited source",
    "recency": "Are sources current (within last 2 years for fast-moving topics)",
    "completeness": "Were all aspects of the query addressed",
    "objectivity": "Are multiple perspectives represented",
    "actionability": "Can the user act on the insights provided",
}


@dataclass
class ResearchExample:
    """A training example for DSPy optimization."""
    query: str
    expected_findings: list[str] = field(default_factory=list)
    key_data_points: list[dict] = field(default_factory=list)
    quality_score: float = 0.0


@dataclass
class EvalResult:
    """Evaluation result for a research run."""
    overall_score: float
    metric_scores: dict[str, float]
    passed_guards: list[str]
    failed_guards: list[str]
    recommendations: list[str]


# ═══════════════════════════════════════════════════════════════════════
# Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════════

def evaluate_research_quality(
    report: str,
    sources_consulted: int,
    citations_provided: int,
    guard_results: dict,
) -> EvalResult:
    """
    Evaluate the quality of a research run.
    Used as the DSPy metric for optimization.
    """
    scores = {}
    passed = []
    failed = []
    recommendations = []
    
    # Source diversity
    if sources_consulted >= 5:
        scores["source_diversity"] = 1.0
        passed.append("source_diversity")
    elif sources_consulted >= 3:
        scores["source_diversity"] = 0.7
        passed.append("source_diversity")
    else:
        scores["source_diversity"] = 0.3
        failed.append("source_diversity")
        recommendations.append("Consult more diverse sources (aim for 5+)")
    
    # Citation accuracy
    if citations_provided >= 5:
        scores["citation_accuracy"] = 1.0
        passed.append("citation_accuracy")
    elif citations_provided >= 3:
        scores["citation_accuracy"] = 0.7
        passed.append("citation_accuracy")
    else:
        scores["citation_accuracy"] = 0.3
        failed.append("citation_accuracy")
        recommendations.append("Provide more citations for factual claims")
    
    # Recency (heuristic: check for current year mentions)
    import datetime
    current_year = str(datetime.datetime.now().year)
    last_year = str(datetime.datetime.now().year - 1)
    has_recent = current_year in report or last_year in report
    scores["recency"] = 0.8 if has_recent else 0.4
    if has_recent:
        passed.append("recency")
    else:
        failed.append("recency")
        recommendations.append("Include more recent data (current/last year)")
    
    # Completeness (heuristic: report length and section count)
    sections = report.count("\n#") + report.count("\n##")
    if sections >= 4 and len(report) > 2000:
        scores["completeness"] = 0.9
        passed.append("completeness")
    elif sections >= 2 and len(report) > 1000:
        scores["completeness"] = 0.6
    else:
        scores["completeness"] = 0.3
        failed.append("completeness")
        recommendations.append("Expand report with more sections and detail")
    
    # Guard scores
    for guard_name, guard_result in guard_results.items():
        if hasattr(guard_result, 'passed') and guard_result.passed:
            passed.append(f"guard:{guard_name}")
        elif hasattr(guard_result, 'passed'):
            failed.append(f"guard:{guard_name}")
            if hasattr(guard_result, 'fixes'):
                recommendations.extend(guard_result.fixes)
    
    # Overall score
    overall = sum(scores.values()) / max(len(scores), 1)
    
    return EvalResult(
        overall_score=round(overall, 2),
        metric_scores=scores,
        passed_guards=passed,
        failed_guards=failed,
        recommendations=recommendations,
    )


# ═══════════════════════════════════════════════════════════════════════
# DSPy Optimization Pipeline
# ═══════════════════════════════════════════════════════════════════════

def create_dspy_metric() -> Callable:
    """
    Create a DSPy-compatible metric function for research quality.
    
    Returns a function that takes (example, prediction, trace) and returns a score.
    """
    def research_quality_metric(example, prediction, trace=None) -> float:
        """
        DSPy metric: evaluate the quality of a research prediction.
        
        The prediction should have:
        - answer: the research report text
        - sources_consulted: number of sources
        - citations: number of citations
        """
        report = getattr(prediction, 'answer', str(prediction))
        
        # Count citations (heuristic: look for [N] patterns)
        import re
        citation_count = len(re.findall(r'\[\d+\]', report))
        source_count = len(re.findall(r'(?:Source:|According to|\[)\s*(https?://[^\s\]]+)', report))
        
        # Basic quality heuristics
        score = 0.0
        
        # Has citations?
        if citation_count >= 3:
            score += 0.3
        
        # Has sources?
        if source_count >= 2:
            score += 0.2
        
        # Has structure (sections)?
        if report.count('\n#') + report.count('\n##') >= 3:
            score += 0.2
        
        # Has sufficient length?
        if len(report) > 1000:
            score += 0.15
        
        # Has recommendations?
        if 'recommend' in report.lower() or 'next steps' in report.lower():
            score += 0.15
        
        return min(score, 1.0)
    
    return research_quality_metric


def build_dspy_pipeline():
    """
    Build the DSPy pipeline for research optimization.
    
    This defines the multi-stage research pipeline as DSPy modules
    that can be compiled and optimized with training data.
    
    Returns a dict with pipeline components.
    """
    if not config.dspy_enabled:
        return {"status": "disabled", "reason": "DSPy is disabled in config"}
    
    try:
        import dspy
    except ImportError:
        return {"status": "disabled", "reason": "DSPy not installed. Run: pip install dspy"}
    
    # Configure DSPy LM (v2.6+ uses dspy.LM with provider parameter)
    try:
        if config.anthropic_api_key:
            lm = dspy.LM(
                model="claude-sonnet-4-6",
                api_key=config.anthropic_api_key,
                provider="anthropic",
                max_tokens=config.max_tokens,
                temperature=0.1,
            )
        else:
            lm = dspy.LM(
                model="gpt-4o",
                provider="openai",
                max_tokens=config.max_tokens,
                temperature=0.1,
            )
        dspy.settings.configure(lm=lm)
    except Exception as e:
        return {"status": "disabled", "reason": f"LM config failed: {type(e).__name__}: {e}"}
    
    # ── Define DSPy Signatures ──────────────────────────────────
    
    class ResearchQuery(dspy.Signature):
        """Decompose a complex research topic into specific search queries."""
        topic = dspy.InputField(desc="The main research topic or question")
        queries = dspy.OutputField(desc="List of 3-5 specific search queries, one per line")
    
    class SynthesizeFindings(dspy.Signature):
        """Synthesize raw research findings into coherent insights."""
        topic = dspy.InputField()
        findings = dspy.InputField(desc="Raw research findings from web searches")
        insights = dspy.OutputField(desc="Synthesized insights with themes and patterns")
    
    class GenerateReport(dspy.Signature):
        """Generate a polished research report from findings and analysis."""
        topic = dspy.InputField()
        findings = dspy.InputField()
        analysis = dspy.InputField()
        report = dspy.OutputField(desc="Complete research report in markdown with citations")
    
    # ── Build DSPy Modules ─────────────────────────────────────
    
    query_decomposer = dspy.ChainOfThought(ResearchQuery)
    synthesizer = dspy.ChainOfThought(SynthesizeFindings)
    report_generator = dspy.ChainOfThought(GenerateReport)
    
    # ── Build the Pipeline Module ──────────────────────────────
    
    class ResearchPipeline(dspy.Module):
        def __init__(self):
            super().__init__()
            self.decompose = query_decomposer
            self.synthesize = synthesizer
            self.generate = report_generator
        
        def forward(self, topic, findings="", analysis=""):
            # Stage 1: Decompose topic into queries
            queries = self.decompose(topic=topic).queries
            
            # Stage 2: Synthesize (if findings provided)
            if findings:
                insights = self.synthesize(topic=topic, findings=findings).insights
            else:
                insights = ""
            
            # Stage 3: Generate report
            report = self.generate(
                topic=topic,
                findings=findings or "Research findings not yet available",
                analysis=analysis or insights or "Analysis not yet available",
            ).report
            
            return dspy.Prediction(
                queries=queries,
                insights=insights,
                report=report,
            )
    
    pipeline = ResearchPipeline()
    
    return {
        "status": "ready",
        "pipeline": pipeline,
        "metric": create_dspy_metric(),
        "modules": {
            "query_decomposer": query_decomposer,
            "synthesizer": synthesizer,
            "report_generator": report_generator,
        },
    }


def optimize_with_examples(pipeline_result: dict, examples: list[ResearchExample]):
    """
    Optimize the DSPy pipeline using training examples.
    
    Uses BootstrapFewShot to learn from successful research runs
    and MIPRO for iterative prompt refinement.
    """
    if pipeline_result.get("status") != "ready":
        return pipeline_result
    
    pipeline = pipeline_result["pipeline"]
    metric = pipeline_result["metric"]
    
    try:
        import dspy
        from dspy.teleprompt import BootstrapFewShot, MIPRO
        
        # Convert examples to DSPy format
        trainset = []
        for ex in examples[:20]:  # Max 20 examples for bootstrap
            dspy_ex = dspy.Example(
                topic=ex.query,
                expected_findings=ex.expected_findings,
            ).with_inputs("topic")
            trainset.append(dspy_ex)
        
        if not trainset:
            return {**pipeline_result, "optimized": False, "reason": "No training examples"}
        
        # Stage 1: Bootstrap few-shot examples
        bootstrap_optimizer = BootstrapFewShot(
            metric=metric,
            max_bootstrapped_demos=4,
            max_labeled_demos=8,
        )
        optimized_v1 = bootstrap_optimizer.compile(pipeline, trainset=trainset)
        
        # Stage 2: MIPRO for prompt refinement (if enough examples)
        if len(trainset) >= 5:
            mipro_optimizer = MIPRO(
                metric=metric,
                num_candidates=7,
                init_temperature=0.7,
            )
            optimized_v2 = mipro_optimizer.compile(
                optimized_v1,
                trainset=trainset,
                num_trials=25,
            )
        else:
            optimized_v2 = optimized_v1
        
        return {
            **pipeline_result,
            "optimized": True,
            "pipeline": optimized_v2,
            "examples_used": len(trainset),
        }
    
    except Exception as e:
        return {**pipeline_result, "optimized": False, "error": str(e)}


def save_optimized_pipeline(pipeline_result: dict, path: str = "~/.deep-research/optimized_pipeline.json"):
    """Save the optimized DSPy pipeline to disk."""
    if not pipeline_result.get("optimized"):
        return False
    
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    try:
        pipeline_result["pipeline"].save(path)
        return True
    except Exception:
        return False
