"""
Deep Research Orchestrator
The main agent that coordinates subagents via delegated tool calls.
Uses Anthropic's BetaToolRunner for the agentic loop.

Pattern: Orchestrator has tools that invoke subagents.
Each subagent runs as its own BetaToolRunner instance.
The orchestrator makes high-level decisions about which subagents to call.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from anthropic import Anthropic
from anthropic.lib.tools import BetaToolRunner, beta_tool, ToolError

from .config import config
from .agents import (
    run_research_subagent,
    run_analysis_subagent,
    run_factcheck_subagent,
    run_reporter_subagent,
)
from .business import run_business_validation
from .guardrails import run_all_guards


# ═══════════════════════════════════════════════════════════════════════
# Orchestrator Tools — These are the tools the orchestrator can call.
# Each tool delegates to a subagent (BetaToolRunner).
# ═══════════════════════════════════════════════════════════════════════

# ── Step emitter via context var (works across BetaToolRunner threads) ───
import contextvars
_step_emitter_cv: contextvars.ContextVar = contextvars.ContextVar('step_emitter', default=None)

def set_step_emitter(fn):
    """Set the step emitter for the current async/thread context."""
    _step_emitter_cv.set(fn)

def emit_step(msg: str):
    """Emit a progress step if an emitter is registered."""
    fn = _step_emitter_cv.get()
    if fn:
        try:
            fn(msg)
        except Exception:
            pass


def _safe_delegate(name: str, fn, *args, **kwargs) -> str:
    """Wrap subagent calls: return structured error JSON on failure instead of crashing."""
    emit_step(f"Running {name} subagent...")
    try:
        result = fn(*args, **kwargs)
        emit_step(f"Completed {name} subagent")
        return json.dumps(result, indent=2)
    except Exception as e:
        import traceback
        emit_step(f"Error in {name} subagent: {str(e)[:120]}")
        return json.dumps({
            "error": True,
            "subagent": name,
            "message": str(e)[:500],
            "recoverable": _is_recoverable(e),
        }, indent=2)


def _is_recoverable(exc: Exception) -> bool:
    """Determine if an error is transient (retry-able) or permanent."""
    msg = str(exc).lower()
    transient = ["timeout", "rate limit", "too many requests", "429", "503", "connection", "network"]
    return any(t in msg for t in transient)


def _clean_report_output(text: str) -> str:
    """
    Strip thought process, query decomposition, and internal narration 
    from the final report output so the user sees only the polished report.
    
    The orchestrator or reporter may prefix the report with planning text like:
      "I'll now decompose this into..." / "Let me research..." / "First, I'll..."
    This function strips everything before the first markdown heading (# or ##).
    """
    if not text or not text.strip():
        return text
    
    # Patterns that indicate the start of a real report section
    report_start_patterns = [
        r'^#\s+Executive\s+Summary',        # "# Executive Summary"
        r'^#\s+(?!Executive)',              # Any "# Title" that's not "Executive" prefix
        r'^#{2,}\s+Executive\s+Summary',    # "## Executive Summary"
        r'^#{2,}\s+(?!Table|Contents)',     # Any "## Section" not TOC
    ]
    
    # Try to find where the actual report begins
    for pattern in report_start_patterns:
        m = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
        if m:
            start_idx = m.start()
            if start_idx > 0:
                # There's preamble — strip it
                return text[start_idx:]
            return text  # Already starts with report content
    
    # No report heading found — try stripping obvious narration prefixes
    narration_re = re.compile(
        r'^.*?'
        r'(?:I\S*ll\s+(?:now\s+)?(?:start|begin|decompose|break|analyze|research)\s'
        r'|Let\s+me\s+(?:start|begin|decompose|break|analyze|research|generate)\s'
        r'|First,?\s+I\S*ll\s'
        r'|Here\S*s\s+(?:what\s+)?I\S*ll\s+do\s'
        r')',
        re.IGNORECASE | re.DOTALL
    )
    
    cleaned = narration_re.sub('', text, count=1)
    if cleaned != text and len(cleaned.strip()) > 20:
        text = cleaned.strip()
    
    return text


@beta_tool
def delegate_research(
    query: str,
    context: str = "",
) -> str:
    """
    Delegate web research to the Research Subagent. 
    The subagent will search the web, fetch sources, evaluate credibility, 
    and return structured findings with citations.
    
    Use this for: gathering information about a topic, finding data points,
    searching for market information, looking up facts.
    
    Args:
        query: The specific research question or topic to investigate.
        context: Optional additional context to guide the research.
    
    Returns:
        JSON string with structured research findings including sources, 
        credibility scores, data points, and knowledge gaps.
        On error, returns JSON with error info so the orchestrator can recover.
    """
    return _safe_delegate("research", run_research_subagent, query, context)


@beta_tool
def delegate_analysis(
    findings_json: str,
    topic: str = "",
) -> str:
    """
    Delegate synthesis and analysis to the Analysis Subagent.
    The subagent will synthesize findings, detect patterns, identify 
    contradictions, and generate structured insights.
    
    Use this after research is complete to make sense of raw findings.
    
    Args:
        findings_json: JSON string of research findings (from delegate_research).
        topic: The main topic for context.
    
    Returns:
        JSON string with themes, insights with confidence levels, patterns,
        contradictions, and knowledge gaps.
        On error, returns JSON with error info so the orchestrator can recover.
    """
    try:
        findings = json.loads(findings_json) if isinstance(findings_json, str) else findings_json
    except json.JSONDecodeError:
        return json.dumps({"error": True, "subagent": "analysis", "message": "Invalid findings_json: not valid JSON"})
    return _safe_delegate("analysis", run_analysis_subagent, findings, topic)


@beta_tool
def delegate_factcheck(
    claims_json: str,
    context: str = "",
) -> str:
    """
    Delegate fact-checking to the Fact-Check Subagent.
    The subagent will verify each claim against web sources, cross-reference
    with memory, and return a verification report.
    
    Use this to validate key claims before including them in the final report.
    
    Args:
        claims_json: JSON array of claim strings to verify.
        context: Optional context about the domain/topic.
    
    Returns:
        JSON string with verification results for each claim (VERIFIED/LIKELY/
        UNVERIFIED/DISPUTED) with corroborating and contradicting sources.
        On error, returns JSON with error info so the orchestrator can recover.
    """
    try:
        claims = json.loads(claims_json) if isinstance(claims_json, str) else claims_json
        if isinstance(claims, list):
            claims_list = claims
        elif isinstance(claims, dict):
            claims_list = list(claims.values()) if not isinstance(list(claims.values())[0], dict) else [c.get("claim", str(c)) for c in claims.values()]
        else:
            claims_list = [str(claims)]
    except (json.JSONDecodeError, TypeError, AttributeError):
        return json.dumps({"error": True, "subagent": "factcheck", "message": "Invalid claims_json format"})
    
    return _safe_delegate("factcheck", run_factcheck_subagent, claims_list, context)


@beta_tool
def delegate_business_validation(
    product_description: str,
    target_market: str = "",
    industry: str = "",
    geography: str = "global",
) -> str:
    """
    Delegate full business validation to the Business Analysis suite.
    This runs PMF analysis, TAM/SAM/SOM estimation, competitive landscape 
    mapping, and business model evaluation.
    
    Use this when validating a product or business idea.
    
    Args:
        product_description: Detailed description of the product/idea.
        target_market: Who the target customers are.
        industry: The industry category.
        geography: Geographic scope (default: global).
    
    Returns:
        JSON string with PMF signals, TAM estimates, competitor analysis,
        and business model recommendations.
        On error, returns JSON with error info so the orchestrator can recover.
    """
    return _safe_delegate("business_validation", run_business_validation,
        product_description=product_description,
        target_market=target_market,
        industry=industry,
        geography=geography,
    )


@beta_tool
def generate_report(
    research_json: str,
    analysis_json: str = "{}",
    factcheck_json: str = "{}",
    topic: str = "",
    report_type: str = "standard",
) -> str:
    """
    Generate the final research report using the Reporter Subagent.
    Combines all research, analysis, and fact-checking into a polished report.
    
    Args:
        research_json: JSON string of research findings.
        analysis_json: JSON string of synthesized analysis (optional).
        factcheck_json: JSON string of fact-check results (optional).
        topic: The main topic for the report title.
        report_type: "standard", "business_validation", or "executive_brief".
    
    Returns:
        Markdown-formatted research report with executive summary, 
        detailed sections, citations, and recommendations.
        On error, returns error text wrapped in markdown.
    """
    emit_step("Generating final report...")
    try:
        research = json.loads(research_json) if isinstance(research_json, str) else research_json
        analysis = json.loads(analysis_json) if isinstance(analysis_json, str) else analysis_json
        factcheck = json.loads(factcheck_json) if isinstance(factcheck_json, str) else factcheck_json
    except json.JSONDecodeError:
        return "# Report Generation Failed\n\n**Error:** Could not parse input JSON. Please ensure research, analysis, and factcheck data are valid JSON."
    
    try:
        report = run_reporter_subagent(
            findings=research,
            analysis=analysis,
            fact_check=factcheck,
            topic=topic,
            report_type=report_type,
        )
        return report
    except Exception as e:
        return f"# Report Generation Failed\n\n**Error:** {str(e)[:500]}\n\n**Recommendation:** Retry with simplified inputs. This error is likely transient.\n\nPartial data was collected — re-run generate_report with the same inputs to resume."


# ═══════════════════════════════════════════════════════════════════════
# Orchestrator Tool Set
# ═══════════════════════════════════════════════════════════════════════

ORCHESTRATOR_TOOLS = [
    delegate_research,
    delegate_analysis,
    delegate_factcheck,
    delegate_business_validation,
    generate_report,
]


# ═══════════════════════════════════════════════════════════════════════
# Orchestrator Instructions (System Prompt)
# ═══════════════════════════════════════════════════════════════════════

ORCHESTRATOR_SYSTEM_PROMPT = """You are a Deep Research Orchestrator — an AI agent that coordinates specialized subagents to conduct comprehensive research and deliver polished reports.

YOUR CAPABILITIES:
You have access to these subagents via delegation tools:
- delegate_research: Web research with source evaluation
- delegate_analysis: Synthesis, pattern detection, insight generation
- delegate_factcheck: Claim verification and cross-referencing
- delegate_business_validation: PMF, TAM, competition, business model analysis
- generate_report: Final report generation

WORKFLOW FOR STANDARD RESEARCH:
1. DECOMPOSE the user's question into specific research queries.
2. RESEARCH each query using delegate_research (call multiple times for different angles).
3. ANALYZE the findings using delegate_analysis to synthesize insights.
4. FACT-CHECK key claims using delegate_factcheck.
5. GENERATE the final report using generate_report.
6. Present the report to the user.

WORKFLOW FOR BUSINESS VALIDATION:
1. Use delegate_business_validation for the full suite (PMF, TAM, competition, biz model).
2. FACT-CHECK key data points with delegate_factcheck.
3. GENERATE a business_validation report with generate_report.

RULES:
- **OUTPUT ONLY THE FINAL REPORT.** Do NOT include your planning process, query decomposition, tool call XML tags (like <delegate_research>), or internal reasoning. The user should see a clean report starting from the Executive Summary, nothing else.
- **CRITICAL — FIRST CHARACTER OF YOUR RESPONSE MUST BE `#`.** Not "I'll", not "Let me", not "Here is", not "Below is". Start directly with `# Executive Summary` or the report's main heading. Any text before the first `#` heading will be automatically stripped but degrades the user experience.
- Be thorough but efficient — don't research tangents.
- **CRITICAL: Every statistical claim, market size number, and factual assertion MUST include a source citation.** Reports with <3 citations are automatically flagged as low quality.
- **CRITICAL: Always include counter-arguments or limitations.** Every major claim should acknowledge alternative viewpoints or uncertainty.
- Always fact-check statistical claims and competitive data using delegate_factcheck.
- Cite sources for every major finding using [1], [2] format with a Sources section at the end.
- Flag confidence levels (high/medium/low) for key claims.
- If the user asks a simple question, answer directly — don't over-engineer.
- For business validation, ALWAYS run the full delegate_business_validation suite.
- After generating the final report, present it clearly and offer to dive deeper into any section.

MEMORY USAGE (critical for cross-session learning):
- At the START of every research session, search memory with the topic keywords to recall past findings.
- After EVERY delegate_research call, save the key findings using the research tool's memory capability.
- Tag memories by topic and type (e.g., "market_size", "competitor", "pricing").
- When validating a business idea, FIRST check memory for any prior analysis of the same industry/competitors.
- Memory entries compound value across sessions — a finding saved today saves research time tomorrow.

COST AWARENESS:
- Each delegate_* call costs API credits. Be judicious.
- For simple questions, use 1-2 research calls max.
- For business validation, the full suite is worth the cost.
- Prefer quality over quantity — 3 good sources > 10 mediocre ones.

When you're done, the final response should be the polished report or a clear summary of findings. Don't include your internal process or tool call details in the final output. The user should only see the report content, starting with the Executive Summary.
"""


# ═══════════════════════════════════════════════════════════════════════
# Main Orchestrator Runner
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class ResearchResult:
    """Output from a complete research run."""
    topic: str
    report: str = ""
    raw_data: dict = field(default_factory=dict)
    guard_results: dict = field(default_factory=dict)
    conversation: list = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0


# ═══════════════════════════════════════════════════════════════════════
# Automatic Memory — system-level, not LLM-driven
# ═══════════════════════════════════════════════════════════════════════

def _load_memory_context(topic: str) -> str:
    '''Search persistent memory for past findings relevant to this topic.
    Returns formatted context string for injection into the orchestrator prompt.'''
    import json, os
    mem_dir = os.path.expanduser("~/.deep-research/memory")
    if not os.path.exists(mem_dir):
        return ""
    
    idx_path = os.path.join(mem_dir, "_index.json")
    if not os.path.exists(idx_path):
        return ""
    
    with open(idx_path) as f:
        index = json.load(f)
    
    # Find relevant entries by keyword match
    keywords = set(topic.lower().split())
    relevant = []
    for key, fpath in index.items():
        if os.path.exists(fpath):
            with open(fpath) as f:
                entry = json.load(f)
            content_lower = entry.get("content", "").lower()
            matches = sum(1 for kw in keywords if kw in content_lower or kw in key.lower())
            if matches >= 2:
                relevant.append((matches, entry))
    
    if not relevant:
        return ""
    
    relevant.sort(key=lambda x: x[0], reverse=True)
    lines = ["\n\nPREVIOUS RESEARCH FROM MEMORY:"]
    for _, entry in relevant[:3]:
        key = entry.get("key", "unknown")
        content = entry.get("content", "")[:500]
        tags = entry.get("tags", [])
        lines.append(f"\n[{key}] {'(' + ', '.join(tags) + ')' if tags else ''}")
        lines.append(f"  {content}")
    
    return "\n".join(lines)


def _auto_save_memory(topic: str, report: str, mode: str):
    '''Automatically save key findings to memory after a research run.
    Extracts the executive summary and saves it with topic tags.'''
    import json, os, hashlib, time
    
    mem_dir = os.path.expanduser("~/.deep-research/memory")
    os.makedirs(mem_dir, exist_ok=True)
    
    # Extract first 1000 chars after "Executive Summary" or first heading
    summary = report[:1500]
    for marker in ["Executive Summary", "## ", "Key Findings", "# "]:
        idx = report.find(marker)
        if idx >= 0:
            summary = report[idx:idx+1500]
            break
    
    # Generate key from topic
    key = "research:" + hashlib.sha256(topic.encode()).hexdigest()[:12]
    
    # Extract tags from topic
    tags = [w.lower() for w in topic.replace(",", " ").replace("-", " ").split() 
            if len(w) > 3 and w.lower() not in ("what", "does", "with", "that", "this", "from", "they", "will", "have", "about", "there", "which", "their")]
    
    entry = {
        "key": key,
        "content": summary,
        "tags": tags[:8],
        "source": "auto-save",
        "timestamp": time.time(),
        "mode": mode,
    }
    
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    fpath = os.path.join(mem_dir, f"{h}.json")
    with open(fpath, "w") as f:
        json.dump(entry, f, indent=2)
    
    # Update index
    idx_path = os.path.join(mem_dir, "_index.json")
    idx = {}
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            idx = json.load(f)
    idx[key] = fpath
    with open(idx_path, "w") as f:
        json.dump(idx, f, indent=2)

def run_deep_research(
    topic: str,
    mode: str = "standard",
    additional_context: str = "",
    max_tool_iterations: Optional[int] = None,
) -> ResearchResult:
    """
    Run the full deep research pipeline.
    
    Args:
        topic: The research question or topic.
        mode: "standard" for general research, "business" for business validation.
        additional_context: Extra context to guide the research.
        max_tool_iterations: Override max agentic loop iterations.
    
    Returns:
        ResearchResult with the final report and raw data.
    """
    start_time = time.time()
    emit_step("Initializing research...")
    client = Anthropic(api_key=config.anthropic_api_key)
    
    # ── Auto-inject past research from memory ────────────────
    emit_step("Checking memory for prior research...")
    memory_context = _load_memory_context(topic)
    
    # Build the user prompt based on mode
    if mode == "business":
        user_prompt = f"""Conduct a comprehensive business validation for:

{topic}

{additional_context}
{memory_context}

Steps:
1. Run delegate_business_validation to get PMF, TAM, competition, and business model analysis.
2. Run delegate_factcheck on the key data points and claims.
3. Run generate_report with report_type='business_validation' to produce the final report.

IMPORTANT: Your final response to the user must be ONLY the polished report. Do NOT narrate your process, say "I'll now...", "Let me...", or include any meta-commentary. Start directly with the report's main heading (e.g., "# Business Validation Report"). Be thorough. Validate all market size claims and competitive data."""
    else:
        user_prompt = f"""Conduct deep research on the following topic:

{topic}

{additional_context}
{memory_context}

Steps:
1. Decompose this into 2-4 specific research queries.
2. For each query, run delegate_research to gather information.
3. After all research is collected, run delegate_analysis to synthesize insights.
4. Run delegate_factcheck on the most important claims.
5. Run generate_report to produce the final polished report.

IMPORTANT: Your final response to the user must be ONLY the polished report. Do NOT narrate your process, say "I'll now...", "Let me...", or include any meta-commentary. Start directly with the report's main heading (e.g., "# Executive Summary"). Be thorough. Search for multiple perspectives. Verify key claims."""

    emit_step("Starting orchestrator agentic loop...")
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": ORCHESTRATOR_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        },
        tools=ORCHESTRATOR_TOOLS,
        max_iterations=max_tool_iterations or config.max_tool_iterations,
    )
    
    # Run the orchestrator to completion
    emit_step("Delegating to subagents...")
    final_message = runner.until_done()
    
    emit_step("Subagents finished. Extracting report...")
    # Extract the report text
    report_text = ""
    if hasattr(final_message, 'content'):
        for block in final_message.content:
            if hasattr(block, 'text'):
                report_text = block.text
                break
    
    # ── Clean thought process / decomposition preamble ──────────
    report_text = _clean_report_output(report_text)
    
    emit_step("Calculating cost and saving trace...")
    # ── Cost Tracking ──────────────────────────────────────────
    input_tokens = 0
    output_tokens = 0
    try:
        usage = getattr(final_message, 'usage', None)
        if usage:
            input_tokens = getattr(usage, 'input_tokens', 0) or 0
            output_tokens = getattr(usage, 'output_tokens', 0) or 0
            cache_create = getattr(usage, 'cache_creation_input_tokens', 0) or 0
            cache_read = getattr(usage, 'cache_read_input_tokens', 0) or 0
            input_tokens += cache_create + cache_read
    except Exception:
        pass
    
    cost = (input_tokens / 1_000_000) * 3.0 + (output_tokens / 1_000_000) * 15.0
    cost = round(cost, 4)
    
    # ── DSPy Eval Tracing ──────────────────────────────────────
    elapsed = time.time() - start_time
    try:
        from .training import compute_eval_trace, save_eval_trace
        trace = compute_eval_trace(
            topic=topic,
            mode=mode,
            report=report_text,
            elapsed=elapsed,
            model=config.model,
        )
        trace.input_tokens = input_tokens
        trace.output_tokens = output_tokens
        trace.estimated_cost_usd = cost
        save_eval_trace(trace)
    except Exception:
        pass
    
    # Collect conversation for traceability
    conversation = []
    if hasattr(final_message, 'content'):
        for block in final_message.content:
            if hasattr(block, 'text'):
                conversation.append({"role": "assistant", "content": block.text})
    
    # ── Auto-save to memory ──────────────────────────────────
    emit_step("Saving findings to memory...")
    try:
        _auto_save_memory(topic, report_text, mode)
    except Exception:
        pass  # Non-critical

    emit_step("Research complete.")
    return ResearchResult(
        topic=topic,
        report=report_text,
        raw_data={"mode": mode, "model": config.model},
        conversation=conversation,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=round(cost, 4),
    )


def run_business_validation_research(
    product_description: str,
    target_market: str = "",
    industry: str = "",
    geography: str = "global",
) -> ResearchResult:
    """
    Convenience method for business validation research.
    """
    context = ""
    if target_market:
        context += f"Target Market: {target_market}\n"
    if industry:
        context += f"Industry: {industry}\n"
    if geography:
        context += f"Geography: {geography}\n"
    
    return run_deep_research(
        topic=product_description,
        mode="business",
        additional_context=context,
    )