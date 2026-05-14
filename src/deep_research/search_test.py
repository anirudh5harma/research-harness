#!/usr/bin/env python3
"""Search source diagnostic — test all web search sources and report status."""
import json, time, urllib.request, urllib.parse, sys

def test_source(name, fn):
    try:
        start = time.time()
        results = fn("artificial intelligence", 2)
        elapsed = time.time() - start
        if results:
            return {"source": name, "status": "OK", "results": len(results), "latency_ms": int(elapsed*1000),
                    "sample": results[0]["title"][:80]}
        return {"source": name, "status": "EMPTY", "latency_ms": int(elapsed*1000)}
    except Exception as e:
        return {"source": name, "status": "FAIL", "error": str(e)[:100]}

# Inline the search functions
from urllib.parse import quote_plus
import re as _re

def _wiki(q, n):
    url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={quote_plus(q)}&format=json&srlimit={n}"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read())
    return [{"title": h.get("title",""), "url": f"https://en.wikipedia.org/wiki/{quote_plus(h.get('title',''))}",
             "snippet": _re.sub(r'<[^>]+>', '', h.get("snippet",""))[:100]}
            for h in data.get("query",{}).get("search",[])[:n]]

def _hn(q, n):
    url = f"https://hn.algolia.com/api/v1/search?query={quote_plus(q)}&hitsPerPage={n}&tags=story"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read())
    return [{"title": h.get("title",""), "url": h.get("url","") or f"https://news.ycombinator.com/item?id={h.get('objectID')}"}
            for h in data.get("hits",[])[:n]]

def _scholar(q, n):
    url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={quote_plus(q)}&limit={n}&fields=title"
    req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        data = json.loads(r.read())
    return [{"title": p.get("title","")} for p in data.get("data",[])[:n]]

sources = [
    ("wikipedia", _wiki),
    ("hackernews", _hn),
    ("semantic_scholar", _scholar),
]

import os
brave_key = os.getenv("BRAVE_API_KEY", "")
if brave_key:
    def _brave(q, n):
        url = f"https://api.search.brave.com/res/v1/web/search?q={quote_plus(q)}&count={n}"
        req = urllib.request.Request(url)
        req.add_header("Accept", "application/json")
        req.add_header("X-Subscription-Token", brave_key)
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        return [{"title": i.get("title","")} for i in data.get("web",{}).get("results",[])[:n]]
    sources.append(("brave_api", _brave))

print("Deep Research — Search Source Diagnostics\n")
all_ok = True
for name, fn in sources:
    r = test_source(name, fn)
    icon = "✓" if r["status"] == "OK" else "✗"
    print(f"  {icon} {name:<20s} {r['status']:<6s} {r.get('results','')} results in {r.get('latency_ms','')}ms")
    if r.get("sample"):
        print(f"     → {r['sample']}")
    if r["status"] != "OK":
        all_ok = False
    print()

print(f"{'All sources operational' if all_ok else 'Some sources unavailable — research still works with available sources'}")
sys.exit(0 if all_ok else 1)
