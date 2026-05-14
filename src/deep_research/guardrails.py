"""
Guardrails for research quality assurance.
Each guardrail is a function that returns a structured assessment.
"""

import re
from dataclasses import dataclass, field


@dataclass
class GuardResult:
    passed: bool
    score: float
    details: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    fixes: list[str] = field(default_factory=list)


def check_source_quality(credibility_scores: list[float], threshold: float = 0.4) -> GuardResult:
    """Gate: all sources must meet minimum credibility."""
    below = [(i, s) for i, s in enumerate(credibility_scores) if s < threshold]
    passed = len(below) == 0
    avg = sum(credibility_scores) / max(len(credibility_scores), 1)
    
    return GuardResult(
        passed=passed,
        score=round(avg, 2),
        details=[f"Average credibility: {avg:.2f}", f"Sources below threshold: {len(below)}/{len(credibility_scores)}"],
        warnings=[] if passed else [f"Source {i}: score {s:.2f} < {threshold}" for i, s in below],
        fixes=[] if passed else ["Replace low-credibility sources or add corroborating sources"],
    )


def check_cross_consistency(claims: list[dict], min_sources: int = 2) -> GuardResult:
    """
    Verify claims have multiple independent sources.
    claims: [{"text": "...", "source_count": N, "sources": [...]}, ...]
    """
    single_sourced = [c for c in claims if c.get("source_count", 0) < min_sources]
    passed = len(single_sourced) == 0
    coverage = 1.0 - (len(single_sourced) / max(len(claims), 1))
    
    return GuardResult(
        passed=passed,
        score=round(coverage, 2),
        details=[f"Claims with ≥{min_sources} sources: {len(claims) - len(single_sourced)}/{len(claims)}"],
        warnings=[f"Single-sourced: '{c['text'][:60]}...'" for c in single_sourced[:5]],
        fixes=["Find additional sources to corroborate flagged claims"] if single_sourced else [],
    )


def check_hallucination_risk(text: str, citation_count: int) -> GuardResult:
    """
    Detect hallucination signals: unsupported stats, absolute language, low citation coverage.
    """
    warnings = []
    fixes = []
    
    # Statistical claims without citations
    stats = re.findall(
        r'(\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*%|\$\d+(?:\.\d+)?\s*(?:million|billion|trillion)?'
        r'|\d+\s*(?:million|billion|trillion)\s*(?:dollars|users|customers|people))',
        text, re.IGNORECASE
    )
    if stats and citation_count == 0:
        warnings.append(f"{len(stats)} statistical claims with zero citations")
        fixes.append("Cite sources for all statistical claims")
    
    # Absolute language
    absolutes = re.findall(
        r'\b(always|never|guaranteed|certainly|undoubtedly|absolutely)\b',
        text, re.IGNORECASE
    )
    if absolutes:
        warnings.append(f"Absolute language: {', '.join(set(absolutes[:3]))}")
        fixes.append("Soften absolute claims or provide definitive evidence")
    
    # Citation coverage — check if key paragraphs have citations
    paragraphs = [p for p in text.split('\n\n') if len(p) > 100]
    cited = sum(1 for p in paragraphs if re.search(r'\[[\d,]+\]|\(\d{4}\)|according to|Source:', p))
    coverage = cited / max(len(paragraphs), 1)
    
    if coverage < 0.5 and len(paragraphs) > 3:
        warnings.append(f"Low citation coverage: {cited}/{len(paragraphs)} paragraphs")
        fixes.append("Add citations throughout the report, not just in one section")
    
    score = max(0.0, 1.0 - (len(warnings) * 0.25))
    passed = len(warnings) <= 1
    
    return GuardResult(
        passed=passed, score=round(score, 2),
        details=[f"Stats found: {len(stats)}", f"Citation coverage: {cited}/{len(paragraphs)} paragraphs"],
        warnings=warnings, fixes=fixes,
    )


def check_bias(text: str) -> GuardResult:
    """Detect bias indicators: loaded language, missing counterpoints, source diversity."""
    warnings = []
    fixes = []
    
    # Loaded language
    loaded = re.findall(
        r'\b(devastating|catastrophic|disastrous|revolutionary|groundbreaking|'
        r'obviously|clearly|undeniably|evil|corrupt|incompetent)\b',
        text, re.IGNORECASE
    )
    if loaded:
        warnings.append(f"Loaded language: {', '.join(set(loaded[:3]))}")
        fixes.append("Use neutral, evidence-based language")
    
    # Counterpoint presence
    counter_indicators = ["on the other hand", "however", "conversely",
                          "critics argue", "alternative view", "limitation"]
    has_counterpoint = any(p in text.lower() for p in counter_indicators)
    if not has_counterpoint and len(text) > 1000:
        warnings.append("No counter-arguments or limitations discussed")
        fixes.append("Include opposing viewpoints or acknowledged limitations")
    
    # Source diversity
    sources = re.findall(
        r'(?:according to|reported by|study by|research from)\s+([A-Z][a-zA-Z\s]+?)(?:,|\.|\s+found)',
        text
    )
    unique = len(set(s.lower() for s in sources))
    if unique < 3 and len(text) > 500:
        warnings.append(f"Only {unique} unique sources — potential echo chamber")
        fixes.append("Diversify with sources from different perspectives")
    
    score = max(0.0, 1.0 - (len(warnings) * 0.25))
    passed = len(warnings) <= 1
    
    return GuardResult(
        passed=passed, score=round(score, 2),
        details=[f"Unique sources: {unique}", f"Counterpoint: {'present' if has_counterpoint else 'missing'}"],
        warnings=warnings, fixes=fixes,
    )


def run_all_guards(text: str, citations: int, credibility_scores: list[float],
                   claims: list[dict]) -> dict[str, GuardResult]:
    """Run all guardrails and return results."""
    return {
        "source_quality": check_source_quality(credibility_scores),
        "cross_consistency": check_cross_consistency(claims),
        "hallucination": check_hallucination_risk(text, citations),
        "bias": check_bias(text),
    }
