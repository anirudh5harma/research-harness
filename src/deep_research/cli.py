#!/usr/bin/env python3
"""
Deep Research Agent Harness — CLI
Usage:
    deep-research "topic"                    Run deep research on a topic
    deep-research validate "product idea"    Run business validation
    deep-research --mode business "idea"     Same as validate
    deep-research --output report.md "topic" Save report to file
"""

import sys
import os
import json
import time
import argparse
from typing import Optional


def main():
    parser = argparse.ArgumentParser(
        description="Deep Research Agent Harness — Multi-agent research with Anthropic SDK + DSPy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  deep-research "What is the market size for AI code assistants in 2025?"
  deep-research validate "A marketplace for verified carbon credits using blockchain"
  deep-research --mode business --output report.md "AI-powered medical diagnosis for radiology"
  deep-research --model claude-opus-4-7 "Quantum computing applications in finance"
        """,
    )
    
    parser.add_argument(
        "topic",
        nargs="?",
        help="The research topic or product idea to investigate",
    )
    parser.add_argument(
        "validate_topic",
        nargs="?",
        help="Shorthand for --mode business (product/business idea validation)",
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["standard", "business"],
        default="standard",
        help="Research mode: standard (general research) or business (validation suite)",
    )
    parser.add_argument(
        "--output", "-o",
        help="Save report to file (markdown format)",
    )
    parser.add_argument(
        "--model",
        help="Override the Anthropic model (default: claude-sonnet-4-6)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=15,
        help="Maximum agentic loop iterations (default: 15)",
    )
    parser.add_argument(
        "--target-market",
        help="Target market description (for business validation)",
    )
    parser.add_argument(
        "--industry",
        help="Industry category (for business validation)",
    )
    parser.add_argument(
        "--geography",
        default="global",
        help="Geographic scope (default: global)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output raw JSON instead of formatted report",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress output",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Check system health and configuration (no topic required)",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train DSPy pipeline from collected eval traces (no topic required)",
    )
    parser.add_argument(
        "--search-test",
        action="store_true",
        help="Test all search sources for connectivity (no topic required)",
    )
    parser.add_argument(
        "--version", "-v",
        action="store_true",
        help="Show version and exit",
    )
    
    args = parser.parse_args()
    
    # Version
    if args.version:
        from . import __version__
        print(f"Deep Research Agent Harness v{__version__}")
        return 0
    
    # Doctor — check system health
    if args.doctor:
        from .config import config, _dotenv_loaded
        print("Deep Research Agent Harness — System Check\n")
        
        checks = []
        
        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        checks.append(("Python version", py_ver, sys.version_info >= (3, 9)))
        
        if _dotenv_loaded:
            checks.append((".env file", f"Loaded from {_dotenv_loaded}", True))
        else:
            checks.append((".env file", "Not found (copy .env.example to .env)", False))
        
        try:
            import anthropic
            checks.append(("anthropic SDK", f"v{anthropic.__version__}", True))
        except ImportError:
            checks.append(("anthropic SDK", "Not installed", False))
        
        ak = config.anthropic_api_key
        if ak:
            masked = ak[:10] + "..." + ak[-4:] if len(ak) > 14 else "***"
            checks.append(("ANTHROPIC_API_KEY", f"Set ({masked})", True))
        else:
            checks.append(("ANTHROPIC_API_KEY", "NOT SET", False))
        
        bk = os.getenv("BRAVE_API_KEY", "")
        if bk:
            masked = bk[:6] + "..." + bk[-4:] if len(bk) > 10 else "***"
            checks.append(("BRAVE_API_KEY", f"Set ({masked})", True))
        else:
            checks.append(("BRAVE_API_KEY", "NOT SET (optional)", True))
        
        try:
            import dspy
            checks.append(("DSPy", f"v{dspy.__version__}", True))
        except ImportError:
            checks.append(("DSPy", "Not installed (pip install dspy)", False))
        
        from .training import TRACE_DIR, list_traces
        traces = list_traces()
        checks.append(("Eval traces", f"{len(traces)} runs recorded", True))
        
        for name, status, ok in checks:
            icon = "✓" if ok else "✗"
            print(f"  {icon} {name:<25s} {status}")
        
        all_ok = all(c[2] for c in checks[:4])  # Only critical: python, env, sdk, api_key
        if all_ok:
            print("\nAll checks pass — ready to research!")
        else:
            print('\nSome checks failed. Fix issues above, then run: deep-research "your topic"')
        return 0 if all_ok else 1
    
    # Train — DSPy optimization from eval traces
    if args.train:
        from .training import train_from_traces, list_traces
        traces = list_traces()
        print("Deep Research Agent Harness — DSPy Training\n")
        print(f"  Eval traces available: {len(traces)}")
        
        if len(traces) < 3:
            print(f"  Need at least 3 traces to train (run more research first)")
            return 1
        
        print(f"  Training from {len(traces)} traces...")
        result = train_from_traces()
        print(f"  Status: {result.get('status')}")
        if result.get('reason'):
            print(f"  Reason: {result['reason']}")
        if result.get('traces_used'):
            print(f"  Traces used: {result['traces_used']}")
        if result.get('pipeline_saved'):
            print(f"  Pipeline saved: {result['pipeline_saved']}")
        if result.get('error'):
            print(f"  Error: {result['error']}")
        print()
        return 0 if result.get('status') in ('trained', 'lightweight_trained') else 1
    
    # Search Test — diagnostic
    if args.search_test:
        from .search_test import test_source, _wiki, _hn, _scholar
        sources = [("wikipedia", _wiki), ("hackernews", _hn), ("semantic_scholar", _scholar)]
        print("Deep Research — Search Source Diagnostics\n")
        for name, fn in sources:
            import time as _t
            try:
                start = _t.time()
                results = fn("artificial intelligence", 2)
                elapsed = int((_t.time() - start) * 1000)
                if results:
                    print(f"  ✓ {name:<20s} OK     {len(results)} results in {elapsed}ms")
                    print(f"     → {results[0]['title'][:80]}")
                else:
                    print(f"  ✗ {name:<20s} EMPTY  {elapsed}ms")
            except Exception as e:
                print(f"  ✗ {name:<20s} FAIL   {str(e)[:80]}")
            print()
        print("Research works with any available source. LLM knowledge is always the fallback.")
        return 0
    
    # Determine topic
    topic = args.topic or args.validate_topic
    if not topic:
        parser.print_help()
        print("\nError: Please provide a research topic.")
        return 1
    
    # If validate command used, force business mode
    if args.validate_topic and not args.topic:
        args.mode = "business"
        topic = args.validate_topic
    
    # Configure
    from .config import config
    if args.model:
        config.model = args.model
    
    if not config.anthropic_api_key:
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        print("  export ANTHROPIC_API_KEY='sk-ant-...'")
        return 1
    
    # Run research
    print(f"\n{'='*70}")
    print(f"  Deep Research Agent Harness")
    print(f"  Mode: {args.mode.upper()}")
    print(f"  Model: {config.model}")
    print(f"  Topic: {topic[:80]}{'...' if len(topic) > 80 else ''}")
    print(f"{'='*70}\n")
    
    start_time = time.time()
    
    try:
        from .orchestrator import run_deep_research, run_business_validation_research
        
        if args.mode == "business":
            result = run_business_validation_research(
                product_description=topic,
                target_market=args.target_market or "",
                industry=args.industry or "",
                geography=args.geography,
            )
        else:
            result = run_deep_research(
                topic=topic,
                mode="standard",
                max_tool_iterations=args.max_iterations,
            )
        
        elapsed = time.time() - start_time
        
        # Output
        if args.json:
            print(json.dumps({
                "topic": topic,
                "mode": args.mode,
                "report": result.report,
                "elapsed_seconds": round(elapsed, 1),
            }, indent=2))
        else:
            print(result.report)
            print(f"\n{'─'*70}")
            print(f"  Research completed in {elapsed:.1f}s | Model: {config.model} | Cost: ${result.estimated_cost_usd:.4f}")
            print(f"{'─'*70}\n")
        
        # Save to file
        if args.output:
            output_path = os.path.expanduser(args.output)
            with open(output_path, "w") as f:
                f.write(result.report)
            print(f"Report saved to: {output_path}")
        
        return 0
    
    except KeyboardInterrupt:
        print("\n\nInterrupted.")
        return 130
    except Exception as e:
        print(f"\nError: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
