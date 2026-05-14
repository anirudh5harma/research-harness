"""
Agent Subagents — Specialized agents using Anthropic BetaToolRunner.
Each subagent is a function that creates and runs a BetaToolRunner with specific tools and instructions.
"""

import json
import re
from anthropic import Anthropic
from anthropic.lib.tools import BetaToolRunner, BetaAsyncToolRunner

from .config import config
from .tools import (
    RESEARCH_TOOLS, ANALYSIS_TOOLS, FACT_CHECK_TOOLS, REPORT_TOOLS, BUSINESS_TOOLS,
    ANTHROPIC_SERVER_WEB_SEARCH,
)

# ── Helper: build params with Anthropic's built-in web search ───────────

def _build_params(system_prompt: str, user_content: str, extra_tools: list = None) -> dict:
    """Build BetaToolRunner params with Anthropic server-side web_search included."""
    params = {
        "model": config.model,
        "max_tokens": config.max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_content}],
    }
    # Include Anthropic's built-in web search as a server-side tool
    # This runs on Anthropic's servers, no separate API key needed
    server_tools = [ANTHROPIC_SERVER_WEB_SEARCH]
    if extra_tools:
        server_tools.extend(extra_tools)
    # Note: server-side tools go in params, client-side tools go in BetaToolRunner(tools=...)
    return params

# ═══════════════════════════════════════════════════════════════════════
# Research Subagent — Web search, fetch, and source evaluation
# ═══════════════════════════════════════════════════════════════════════

RESEARCHER_INSTRUCTIONS = """You are a deep research subagent. Your job is to search the web, fetch relevant sources, and compile raw findings.

WORKFLOW:
1. For each query you're given, use web_search to find relevant sources.
2. For the most promising results, use web_fetch to extract full text.
3. Use evaluate_source to assess the credibility of each source.
4. Use memory_save to store key findings for later synthesis.
5. Return a structured summary of ALL findings with source citations.

RULES:
- Always cite URLs for every factual claim.
- Prefer sources with high credibility scores (>0.6).
- If a source is low credibility, note this explicitly.
- Be thorough — search for multiple angles on each topic.
- Save important facts and data points to memory for cross-referencing.
- Return findings in this format:
  ```json
  {
    "query": "original query",
    "sources_consulted": N,
    "credible_sources": N,
    "key_findings": [
      {"finding": "...", "source_url": "...", "credibility": 0.X}
    ],
    "data_points": [{"metric": "...", "value": "...", "source": "..."}],
    "knowledge_gaps": ["area we couldn't find good data on"]
  }
  ```
"""


def run_research_subagent(query: str, context: str = "") -> dict:
    """
    Run the research subagent to gather information on a query.
    
    Args:
        query: The research question to investigate.
        context: Additional context (e.g., from previous research steps).
    
    Returns:
        Dict with structured research findings.
    """
    client = Anthropic(api_key=config.anthropic_api_key)
    
    system_prompt = RESEARCHER_INSTRUCTIONS
    if context:
        system_prompt += f"\n\nADDITIONAL CONTEXT:\n{context}"
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": system_prompt,
            "messages": [{
                "role": "user",
                "content": f"Research this topic thoroughly:\n\n{query}\n\nUse anthropic_web_search for web searches and web_fetch for reading pages. Use evaluate_source to assess credibility. Save key findings with memory_save. Return structured JSON.",
            }],
            "tools": [ANTHROPIC_SERVER_WEB_SEARCH],  # Anthropic's built-in web search (no API key needed)
        },
        tools=RESEARCH_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final_message = runner.until_done()
    text = _extract_text(final_message)
    
    # Try to parse JSON from the response
    result = _parse_json_response(text, query)
    return result


# ═══════════════════════════════════════════════════════════════════════
# Analysis Subagent — Synthesis, pattern detection, insight generation
# ═══════════════════════════════════════════════════════════════════════

ANALYST_INSTRUCTIONS = """You are a senior research analyst subagent. Your job is to synthesize raw research findings into coherent insights, detect patterns, and identify implications.

WORKFLOW:
1. Review the research findings provided to you.
2. Use memory_recall to pull in any relevant stored facts from previous research.
3. Identify patterns, contradictions, and knowledge gaps.
4. Generate insights organized by theme.
5. Return structured analysis.

RULES:
- Cross-reference findings — note where multiple sources agree or disagree.
- Identify the confidence level for each insight (high/medium/low).
- Flag any claims that seem questionable or need verification.
- Be explicit about uncertainty — don't overstate confidence.
- Organize insights by theme or category.
- Return in this format:
  ```json
  {
    "themes_identified": ["theme1", "theme2"],
    "insights": [
      {
        "insight": "...",
        "confidence": "high|medium|low",
        "supporting_sources": ["url1", "url2"],
        "contradicting_sources": [],
        "implications": "..."
      }
    ],
    "patterns": ["observed pattern 1", "observed pattern 2"],
    "contradictions": [{"claim_a": "...", "claim_b": "...", "resolution": "..."}],
    "knowledge_gaps": ["what we still don't know"],
    "overall_confidence": "high|medium|low"
  }
  ```
"""


def run_analysis_subagent(findings: dict, topic: str = "") -> dict:
    """Run the analysis subagent to synthesize findings into insights."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    findings_str = json.dumps(findings, indent=2)
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": ANALYST_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Analyze and synthesize these research findings on '{topic}':\n\n{findings_str}\n\nUse memory_recall to cross-reference. Return structured JSON.",
            }],
        },
        tools=ANALYSIS_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final_message = runner.until_done()
    text = _extract_text(final_message)
    return _parse_json_response(text, topic)


# ═══════════════════════════════════════════════════════════════════════
# Fact-Check Subagent — Cross-verification and hallucination guard
# ═══════════════════════════════════════════════════════════════════════

FACT_CHECKER_INSTRUCTIONS = """You are a rigorous fact-checking subagent. Your job is to verify claims, cross-reference sources, and identify potential errors or unsupported assertions.

WORKFLOW:
1. Review the list of claims provided to you.
2. For each claim, use web_search to find corroborating or contradicting sources.
3. Use web_fetch and evaluate_source to verify specific data points.
4. Use memory_recall to check against previously verified facts.
5. Return a verification report for each claim.

RULES:
- Every claim gets one of: VERIFIED (2+ independent sources agree), LIKELY (1 good source), UNVERIFIED (no corroboration), DISPUTED (contradicting sources).
- For statistical claims, find the original source when possible.
- Flag any numbers that seem implausible.
- Check dates — is the information current?
- Return in this format:
  ```json
  {
    "claims_checked": N,
    "verified": N,
    "likely": N,
    "unverified": N,
    "disputed": N,
    "results": [
      {
        "claim": "...",
        "verdict": "VERIFIED|LIKELY|UNVERIFIED|DISPUTED",
        "corroborating_sources": ["url1"],
        "contradicting_sources": [],
        "notes": "..."
      }
    ],
    "overall_reliability": "high|medium|low"
  }
  ```
"""


def run_factcheck_subagent(claims: list[str], context: str = "") -> dict:
    """Run the fact-check subagent to verify claims."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    claims_str = "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims))
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": FACT_CHECKER_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Fact-check these claims:\n\n{claims_str}\n\nContext: {context}\n\nUse web_search, web_fetch, evaluate_source, and memory_recall. Return structured JSON.",
            }],
        },
        tools=FACT_CHECK_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final_message = runner.until_done()
    text = _extract_text(final_message)
    return _parse_json_response(text, "fact_check")


# ═══════════════════════════════════════════════════════════════════════
# Reporter Subagent — Report generation and formatting
# ═══════════════════════════════════════════════════════════════════════

REPORTER_INSTRUCTIONS = """You are an expert research reporter subagent. Your job is to transform synthesized findings, verified claims, and analysis into a polished, well-structured research report.

WORKFLOW:
1. Review the findings, analysis, and fact-check results provided.
2. Use memory_recall to pull in any relevant context.
3. Structure the report according to the requested format.
4. Ensure every major claim has a citation.
5. Include an executive summary, detailed sections, and recommendations.

CRITICAL OUTPUT RULE — VIOLATE THIS AND YOU FAIL:
- OUTPUT ONLY THE REPORT BODY. Do NOT include ANY of the following:
  * No "Here is the report:" or "I'll now generate..." or "Let me write..."
  * No XML tags (<research>, <analysis>, nothing)
  * No process narration ("I reviewed the findings and...")
  * No meta-commentary about what sections you're including
  * No sign-offs ("I hope this helps", "Let me know if...")
  * No prefixes of any kind — the FIRST character MUST be `#`
- The report MUST start with `# Executive Summary` or `# <Topic Name>`
- The output should look like it was written by a human analyst, not generated by an AI walking through steps.

RULES:
- Start with an Executive Summary (3-5 sentences).
- Organize into clear sections with descriptive headings.
- Every statistical claim MUST include a citation — use [1], [2] format with a References section.
- Include confidence levels for key findings.
- Add a "Limitations & Knowledge Gaps" section.
- Add an "Alternative Viewpoints" section presenting counter-arguments or competing perspectives on key claims.
- Add an "Actionable Recommendations" section.
- Be concise but thorough — prioritize actionable insights.
- Use bullet points and tables where appropriate for clarity.
"""


def run_reporter_subagent(
    findings: dict,
    analysis: dict,
    fact_check: dict,
    topic: str = "",
    report_type: str = "standard",
) -> str:
    """
    Run the reporter subagent to generate the final report.
    
    Args:
        findings: Raw research findings from the research subagent.
        analysis: Synthesized insights from the analysis subagent.
        fact_check: Verification results from the fact-check subagent.
        topic: The main research topic.
        report_type: "standard", "business_validation", or "executive_brief".
    
    Returns:
        Final report as markdown string.
    """
    client = Anthropic(api_key=config.anthropic_api_key)
    
    input_data = json.dumps({
        "findings": findings,
        "analysis": analysis,
        "fact_check": fact_check,
    }, indent=2)
    
    type_instructions = {
        "standard": "Generate a comprehensive research report with executive summary, detailed sections, and recommendations.",
        "business_validation": "Generate a business validation report covering PMF signals, TAM analysis, competitive landscape, technical feasibility, go-to-market strategy, and financial projections. Structure for investor or stakeholder review.",
        "executive_brief": "Generate a concise 1-2 page executive brief with the most critical findings, key metrics, and top 3 recommendations.",
    }
    
    type_guide = type_instructions.get(report_type, type_instructions["standard"])
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": min(config.report_max_tokens, 16000),
            "system": REPORTER_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Generate a research report on: {topic}\n\nReport type: {type_guide}\n\nSource data:\n{input_data}\n\nUse memory_recall if needed. CRITICAL: Output ONLY the report markdown. Do NOT prefix with any commentary, narration, or introduction. Start directly with '# Executive Summary' or the main heading.",
            }],
        },
        tools=REPORT_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final_message = runner.until_done()
    return _clean_report_text(_extract_text(final_message))


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _extract_text(message) -> str:
    """Extract text content from a BetaMessage."""
    if hasattr(message, 'content'):
        for block in message.content:
            if hasattr(block, 'text'):
                return block.text
            if isinstance(block, dict) and block.get('type') == 'text':
                return block['text']
    return str(message)


def _clean_report_text(text: str) -> str:
    """Strip any narrative preamble before the actual report markdown."""
    if not text or not text.strip():
        return text
    # Look for first markdown heading
    m = re.search(r'^#{1,2}\s+', text, re.MULTILINE)
    if m and m.start() > 0:
        return text[m.start():]
    return text


def _parse_json_response(text: str, fallback_key: str = "result") -> dict:
    """Try to extract JSON from agent response text."""
    # Try to find JSON block
    json_match = None
    
    # Try ```json ... ``` block
    m = re.search(r'```(?:json)?\s*\n(.*?)\n```', text, re.DOTALL)
    if m:
        json_match = m.group(1)
    
    # Try raw JSON object
    if not json_match:
        m = re.search(r'\{[\s\S]*\}', text)
        if m:
            json_match = m.group(0)
    
    if json_match:
        try:
            return json.loads(json_match)
        except json.JSONDecodeError:
            pass
    
    return {"raw_response": text, "parsed": False}