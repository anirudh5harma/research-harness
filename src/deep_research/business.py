"""
Business Analysis Agents — Product-Market Fit, TAM, Competition, Business Model.
These are specialized analysis modules called by agents during business validation.
"""

import json
from typing import Optional

from anthropic import Anthropic
from anthropic.lib.tools import BetaToolRunner

from .config import config
from .tools import BUSINESS_TOOLS


# ═══════════════════════════════════════════════════════════════════════
# PMF Analysis — Product-Market Fit signal detection
# ═══════════════════════════════════════════════════════════════════════

PMF_INSTRUCTIONS = """You are a Product-Market Fit (PMF) analyst. Your job is to assess PMF signals for a product or business idea.

Use web_search and web_fetch to find evidence for these PMF dimensions:

PMF DIMENSIONS:
1. PAIN POINT INTENSITY — How badly do target users need this? Look for: complaint volume, workarounds people use, willingness to pay signals.
2. EXISTING DEMAND — Are people already searching for solutions? Check: Google Trends, search volume, existing alternatives usage.
3. RETENTION/WORD-OF-MOUTH — Do early users stick around and tell others? Look for: reviews, social media mentions, community activity.
4. WILLINGNESS TO PAY — Are customers paying for similar solutions? Check: competitor pricing, crowdfunding success, premium tier adoption.
5. MARKETPULL vs PUSH — Is the market pulling the product or does it need to be pushed? Look for: inbound interest, waitlists, organic growth vs paid.

For each dimension, provide:
- Signal strength (0-1)
- Evidence (with URLs)
- Your assessment

Also calculate:
- Overall PMF Score (weighted average)
- PMF Stage: Problem/Solution Fit → Product/Market Fit → Scale
- Key risks
- Recommended next validation steps

Return structured JSON.
"""


def analyze_pmf(product_description: str, target_market: str = "") -> dict:
    """Run PMF analysis for a product idea."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": PMF_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Analyze Product-Market Fit for:\n\nProduct: {product_description}\nTarget Market: {target_market}\n\nSearch the web for PMF signals across all 5 dimensions. Return structured JSON.",
            }],
        },
        tools=BUSINESS_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final = runner.until_done()
    text = ""
    if hasattr(final, 'content'):
        for block in final.content:
            if hasattr(block, 'text'):
                text = block.text
                break
    
    return _parse_json(text) or {"raw": text}


# ═══════════════════════════════════════════════════════════════════════
# TAM Analysis — Total Addressable Market calculation
# ═══════════════════════════════════════════════════════════════════════

TAM_INSTRUCTIONS = """You are a TAM/SAM/SOM analyst. Your job is to estimate market size for a product or business idea.

APPROACH:
1. TOP-DOWN: Find industry reports, market research, analyst estimates. Search for "[market] market size [year]" and "[market] industry report".
2. BOTTOM-UP: Estimate based on target customers × annual value per customer. Search for customer counts, pricing data, penetration rates.
3. COMPARABLES: Look at similar companies' revenue, market cap, or disclosed metrics.

Calculate:
- TAM (Total Addressable Market) — Everyone who could use the product globally
- SAM (Serviceable Addressable Market) — The portion you can realistically reach
- SOM (Serviceable Obtainable Market) — What you can capture in 3-5 years
- CAGR (Compound Annual Growth Rate) — How fast the market is growing
- Key assumptions and their sensitivity

For each number, cite the source. Note confidence level.
If estimates vary widely, present a range.

Return structured JSON with all estimates, sources, and methodology notes.
"""


def analyze_tam(product_description: str, industry: str = "", geography: str = "global") -> dict:
    """Run TAM/SAM/SOM analysis."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": TAM_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Estimate TAM/SAM/SOM for:\n\nProduct: {product_description}\nIndustry: {industry}\nGeography: {geography}\n\nUse top-down, bottom-up, and comparables approaches. Search for market data. Return structured JSON.",
            }],
        },
        tools=BUSINESS_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final = runner.until_done()
    text = ""
    if hasattr(final, 'content'):
        for block in final.content:
            if hasattr(block, 'text'):
                text = block.text
                break
    
    return _parse_json(text) or {"raw": text}


# ═══════════════════════════════════════════════════════════════════════
# Competitive Analysis
# ═══════════════════════════════════════════════════════════════════════

COMPETITION_INSTRUCTIONS = """You are a competitive intelligence analyst. Your job is to map the competitive landscape for a product or business idea.

ANALYZE:
1. DIRECT COMPETITORS — Companies solving the exact same problem. Search for "[product category] competitors", "[product category] alternatives".
2. INDIRECT COMPETITORS — Different approach to the same problem. Look for adjacent categories.
3. POTENTIAL ENTRANTS — Companies that could easily enter this space (adjacent markets, large tech cos).
4. SUBSTITUTES — What customers currently do instead of using this type of product.

For each competitor (up to 15), provide:
- Name and URL
- Funding (total raised, last round, investors)
- Estimated revenue / market share
- Key differentiators
- Strengths and weaknesses
- Target customer segment

Also provide:
- Competitive landscape map (position on key dimensions)
- Market concentration (fragmented, consolidated, winner-take-most)
- Barriers to entry / moats
- Your competitive advantage assessment
- Blue ocean opportunities (underserved segments or unmet needs)

Return structured JSON.
"""


def analyze_competition(product_description: str, max_competitors: int = 15) -> dict:
    """Run competitive landscape analysis."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": COMPETITION_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Analyze the competitive landscape for:\n\n{product_description}\n\nSearch for direct and indirect competitors. Return structured JSON with up to {max_competitors} competitors.",
            }],
        },
        tools=BUSINESS_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final = runner.until_done()
    text = ""
    if hasattr(final, 'content'):
        for block in final.content:
            if hasattr(block, 'text'):
                text = block.text
                break
    
    return _parse_json(text) or {"raw": text}


# ═══════════════════════════════════════════════════════════════════════
# Business Model Analysis
# ═══════════════════════════════════════════════════════════════════════

BUSINESS_MODEL_INSTRUCTIONS = """You are a business model and strategy analyst. Your job is to evaluate and recommend business models, pricing strategies, and go-to-market approaches.

ANALYZE:
1. REVENUE MODELS — Evaluate: SaaS subscription, usage-based, marketplace, freemium, transactional, licensing, ads, data monetization. Which fit this product?
2. PRICING STRATEGY — Based on competitive pricing, value metrics, willingness-to-pay signals. Suggest specific price points and tiers.
3. UNIT ECONOMICS — Estimate: CAC (Customer Acquisition Cost), LTV (Lifetime Value), LTV/CAC ratio, gross margins, payback period.
4. SALES & DISTRIBUTION — Evaluate: product-led growth (PLG) vs sales-led, channels (direct, partnerships, marketplaces, API/white-label), geographic expansion sequence.
5. GO-TO-MARKET — Recommend: initial beachhead segment, launch strategy, growth loops, network effects potential.
6. REVENUE PROJECTIONS — 3-year revenue scenarios (conservative, base, aggressive) with key drivers.

For all numbers, search for benchmarks and cite sources.
Return structured JSON with specific recommendations, not just analysis.
"""


def analyze_business_model(
    product_description: str,
    target_customer: str = "",
    price_point_hint: str = "",
) -> dict:
    """Run business model and go-to-market analysis."""
    client = Anthropic(api_key=config.anthropic_api_key)
    
    context = f"Product: {product_description}\n"
    if target_customer:
        context += f"Target Customer: {target_customer}\n"
    if price_point_hint:
        context += f"Price Point Hint: {price_point_hint}\n"
    
    runner = BetaToolRunner(
        client=client,
            options={},
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": BUSINESS_MODEL_INSTRUCTIONS,
            "messages": [{
                "role": "user",
                "content": f"Analyze business model and GTM strategy for:\n\n{context}\n\nSearch for benchmarks, competitor pricing, and industry metrics. Return structured JSON with specific recommendations.",
            }],
        },
        tools=BUSINESS_TOOLS,
        max_iterations=config.subagent_max_iterations,
    )
    
    final = runner.until_done()
    text = ""
    if hasattr(final, 'content'):
        for block in final.content:
            if hasattr(block, 'text'):
                text = block.text
                break
    
    return _parse_json(text) or {"raw": text}


# ═══════════════════════════════════════════════════════════════════════
# Combined Business Validation
# ═══════════════════════════════════════════════════════════════════════

def run_business_validation(
    product_description: str,
    target_market: str = "",
    industry: str = "",
    geography: str = "global",
    price_hint: str = "",
    run_pmf: bool = True,
    run_tam: bool = True,
    run_competition: bool = True,
    run_biz_model: bool = True,
) -> dict:
    """
    Run the full business validation suite.
    Returns a dict with all analysis results.
    """
    results = {"product": product_description, "timestamp": __import__('time').time()}
    
    if run_pmf:
        results["pmf"] = analyze_pmf(product_description, target_market)
    
    if run_tam:
        results["tam"] = analyze_tam(product_description, industry, geography)
    
    if run_competition:
        results["competition"] = analyze_competition(product_description, config.competitor_max)
    
    if run_biz_model:
        results["business_model"] = analyze_business_model(
            product_description, target_market, price_hint
        )
    
    return results


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _parse_json(text: str) -> Optional[dict]:
    """Extract JSON from agent response text."""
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
    
    return None