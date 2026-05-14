"""
Async Subagent Support — Parallel execution for business validation.
Uses Anthropic's AsyncAnthropic + BetaAsyncToolRunner for concurrent subagent runs.
"""

import asyncio
import json
from typing import Optional

from anthropic import AsyncAnthropic
from anthropic.lib.tools import BetaAsyncToolRunner

from .config import config
from .tools import BUSINESS_TOOLS


# ── Async Subagent Prompts (compact versions of sync counterparts) ────

PMF_PROMPT = """You are a PMF analyst. Analyze product-market fit for this idea.
Search the web. Return JSON with: pain_point_intensity (0-1), demand_signals (0-1), 
willingness_to_pay (0-1), overall_pmf_score (0-1), pmf_stage, evidence, risks, recommendations."""

TAM_PROMPT = """You are a TAM analyst. Estimate market size.
Search the web for market reports and industry data. Return JSON with:
tam (top-down and bottom-up estimates), sam, som, cagr, geography_breakdown, 
key_assumptions, confidence_level."""

COMPETITION_PROMPT = """You are a competitive analyst. Map the competitive landscape.
Search for competitors. Return JSON with: direct_competitors (up to 8, each with 
name/url/funding/strengths/weaknesses), market_concentration, barriers_to_entry, 
competitive_gaps, recommended_positioning."""

BIZ_MODEL_PROMPT = """You are a business model analyst. Recommend revenue model and GTM.
Search for benchmarks and industry data. Return JSON with: recommended_revenue_model,
pricing_tiers, unit_economics (CAC, LTV, margins), sales_channels, 
gtm_strategy, 3yr_revenue_scenarios, key_risks."""


# ── Async Subagent Runners ───────────────────────────────────────────

async def _run_async_subagent(system_prompt: str, user_content: str, max_iterations: int = 5) -> dict:
    """Run a single async subagent and return parsed JSON result."""
    client = AsyncAnthropic(api_key=config.anthropic_api_key)
    
    try:
        runner = BetaAsyncToolRunner(
            client=client,
            options={},
            params={
                "model": config.model,
                "max_tokens": config.max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_content}],
            },
            tools=BUSINESS_TOOLS,
            max_iterations=max_iterations,
        )
        
        final = await runner.until_done()
        
        text = ""
        if hasattr(final, 'content'):
            for block in final.content:
                if hasattr(block, 'text'):
                    text = block.text
                    break
        
        # Parse JSON from response
        import re
        m = re.search(r'```(?:json)?\s*\n(.*?)\n```', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
        m = re.search(r'\{[\s\S]*\}', text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        
        return {"raw_response": text[:2000]}
    
    except Exception as e:
        return {"error": str(e)[:500]}
    
    finally:
        await client.close()


async def run_parallel_business_validation(
    product_description: str,
    target_market: str = "",
    industry: str = "",
    geography: str = "global",
) -> dict:
    """
    Run PMF, TAM, Competition, and Business Model analyses in parallel.
    Returns combined results dict.
    """
    context = product_description
    if target_market:
        context += f"\nTarget Market: {target_market}"
    if industry:
        context += f"\nIndustry: {industry}"
    if geography:
        context += f"\nGeography: {geography}"
    
    user_content = f"Analyze this product/business idea:\n\n{context}"
    
    # Run all 4 analyses concurrently
    pmf_task = _run_async_subagent(PMF_PROMPT, f"{user_content}\n\nFocus: PMF signals and validation.")
    tam_task = _run_async_subagent(TAM_PROMPT, f"{user_content}\n\nFocus: TAM/SAM/SOM estimation.")
    comp_task = _run_async_subagent(COMPETITION_PROMPT, f"{user_content}\n\nFocus: Competitive landscape.")
    biz_task = _run_async_subagent(BIZ_MODEL_PROMPT, f"{user_content}\n\nFocus: Business model and GTM.")
    
    pmf, tam, competition, biz_model = await asyncio.gather(
        pmf_task, tam_task, comp_task, biz_task,
    )
    
    return {
        "product": product_description,
        "pmf": pmf,
        "tam": tam,
        "competition": competition,
        "business_model": biz_model,
    }


def run_parallel_business_validation_sync(
    product_description: str,
    target_market: str = "",
    industry: str = "",
    geography: str = "global",
) -> dict:
    """Synchronous wrapper for parallel business validation."""
    try:
        return asyncio.run(run_parallel_business_validation(
            product_description, target_market, industry, geography
        ))
    except RuntimeError as e:
        if "event loop" in str(e).lower():
            # Already in an event loop — return sync fallback
            return {"error": "async_not_available", "fallback": "use sync mode"}
        raise
