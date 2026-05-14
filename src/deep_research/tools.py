"""
Custom research tools defined with Anthropic's @beta_tool decorator.
These are used by subagents and the orchestrator.

Web search uses DuckDuckGo HTML endpoint (zero API keys, zero dependencies).
Has a Hermes bridge fallback for richer browser-based results.
"""

import json
import re
import time
import hashlib
import os
import urllib.request
import urllib.parse
import urllib.error
from html.parser import HTMLParser
from typing import Optional
from dataclasses import dataclass
from urllib.parse import urlparse, quote_plus

from anthropic.lib.tools import beta_tool, ToolError

# ── Hermes Bridge ────────────────────────────────────────────────────
# File-based bridge: Python writes search requests, Hermes processes them.
# Hermes writes results back. Python polls for completion.

BRIDGE_DIR = os.path.expanduser("~/.deep-research/bridge")
os.makedirs(BRIDGE_DIR, exist_ok=True)


def _hermes_bridge_search(query: str) -> Optional[list[dict]]:
    """Check if Hermes has provided browser-based search results for this query."""
    hash_key = hashlib.sha256(query.encode()).hexdigest()[:12]
    result_path = os.path.join(BRIDGE_DIR, f"result_{hash_key}.json")
    if os.path.exists(result_path):
        try:
            with open(result_path) as f:
                data = json.load(f)
            # Clean up after reading
            os.remove(result_path)
            return data.get("results", [])
        except (json.JSONDecodeError, OSError):
            pass
    return None


def _request_hermes_search(query: str) -> str:
    """Write a search request for Hermes to pick up. Returns request ID."""
    hash_key = hashlib.sha256(query.encode()).hexdigest()[:12]
    request_path = os.path.join(BRIDGE_DIR, f"request_{hash_key}.json")
    with open(request_path, "w") as f:
        json.dump({"query": query, "timestamp": time.time(), "id": hash_key}, f)
    return hash_key


# ═══════════════════════════════════════════════════════════════════════
# web_search — DuckDuckGo HTML endpoint (primary) + Hermes bridge (fallback)
# ═══════════════════════════════════════════════════════════════════════

def _parse_ddg_html(html: str, max_results: int = 8) -> list[dict]:
    """Parse DuckDuckGo HTML search results page."""
    results = []
    
    # DuckDuckGo HTML results are in <a class="result__a"> for titles
    # and <a class="result__snippet"> for snippets
    # Pattern: each result is a block with result__a, result__snippet, result__url
    
    # Find all result blocks
    blocks = re.findall(
        r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        html, re.DOTALL | re.IGNORECASE
    )
    
    for url, title, snippet in blocks[:max_results]:
        # Clean HTML entities
        title = re.sub(r'<[^>]+>', '', title).strip()
        snippet = re.sub(r'<[^>]+>', '', snippet).strip()
        # Decode common HTML entities
        title = title.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"')
        snippet = snippet.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"')
        
        if url and title:
            results.append({
                "title": title,
                "url": url,
                "snippet": snippet[:300] if snippet else "",
                "source": "duckduckgo",
            })
    
    # Fallback: try alternative parsing patterns
    if not results:
        alt_blocks = re.findall(
            r'<a[^>]*href="(https?://[^"]+)"[^>]*class="[^"]*result[^"]*"[^>]*>(.*?)</a>',
            html, re.DOTALL | re.IGNORECASE
        )
        for url, title in alt_blocks[:max_results]:
            title = re.sub(r'<[^>]+>', '', title).strip()
            if url and title and 'duckduckgo.com' not in url:
                results.append({
                    "title": title,
                    "url": url,
                    "snippet": "",
                    "source": "duckduckgo",
                })
    
    return results


# ═══════════════════════════════════════════════════════════════════════
# Multi-Source web_search — Wikipedia, Hacker News, Semantic Scholar, DDG
# ═══════════════════════════════════════════════════════════════════════

def _search_wikipedia(query: str, limit: int = 5) -> list[dict]:
    """Search Wikipedia — zero API key, no CAPTCHA."""
    try:
        url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={quote_plus(query)}&format=json&srlimit={limit}"
        req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        results = []
        for hit in data.get("query", {}).get("search", [])[:limit]:
            title = hit.get("title", "").replace("<span class=\"searchmatch\">", "").replace("</span>", "")
            results.append({
                "title": title,
                "url": f"https://en.wikipedia.org/wiki/{quote_plus(hit.get('title', ''))}",
                "snippet": re.sub(r'<[^>]+>', '', hit.get("snippet", ""))[:300],
                "source": "wikipedia",
            })
        return results
    except Exception:
        return []


def _search_hackernews(query: str, limit: int = 5) -> list[dict]:
    """Search Hacker News via Algolia API — zero API key, no CAPTCHA."""
    try:
        url = f"https://hn.algolia.com/api/v1/search?query={quote_plus(query)}&hitsPerPage={limit}&tags=story"
        req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        results = []
        for hit in data.get("hits", [])[:limit]:
            url_val = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            results.append({
                "title": hit.get("title", ""),
                "url": url_val,
                "snippet": f"{hit.get('points', 0)} points, {hit.get('num_comments', 0)} comments — {hit.get('created_at', '')[:10]}",
                "source": "hackernews",
            })
        return results
    except Exception:
        return []


def _search_semantic_scholar(query: str, limit: int = 3) -> list[dict]:
    """Search Semantic Scholar — academic papers, zero API key."""
    try:
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?query={quote_plus(query)}&limit={limit}&fields=title,url,year,abstract"
        req = urllib.request.Request(url, headers={"User-Agent": "DeepResearch/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            data = json.loads(r.read())
        results = []
        for paper in data.get("data", [])[:limit]:
            snippet = (paper.get("abstract") or "")[:300]
            if paper.get("year"):
                snippet = f"[{paper['year']}] {snippet}"
            results.append({
                "title": paper.get("title", ""),
                "url": paper.get("url", f"https://api.semanticscholar.org/CorpusID:{paper.get('paperId')}"),
                "snippet": snippet,
                "source": "semantic_scholar",
            })
        return results
    except Exception:
        return []


@beta_tool
def web_search(
    query: str,
    num_results: int = 8,
) -> str:
    """
    Multi-source web search. Tries: Hermes bridge → Brave API → Wikipedia →
    Hacker News → Semantic Scholar → DDG. Zero API keys required.
    
    Args:
        query: The search query string.
        num_results: Number of results to return (max 10).
    
    Returns:
        JSON string with search results from multiple sources.
    """
    all_results = []
    sources_used = []
    
    # 1. Hermes bridge (pre-loaded browser results)
    bridge_results = _hermes_bridge_search(query)
    if bridge_results:
        return json.dumps({
            "query": query, "total_results": len(bridge_results),
            "source": "hermes_browser",
            "results": bridge_results[:num_results],
        }, indent=2)
    
    # 2. Brave Search API (if key set)
    brave_key = os.getenv("BRAVE_API_KEY", "")
    if brave_key:
        try:
            b_url = "https://api.search.brave.com/res/v1/web/search"
            params = urllib.parse.urlencode({"q": query, "count": min(num_results, 10)})
            req = urllib.request.Request(f"{b_url}?{params}")
            req.add_header("Accept", "application/json")
            req.add_header("Accept-Encoding", "gzip")
            req.add_header("X-Subscription-Token", brave_key)
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode())
            for item in data.get("web", {}).get("results", [])[:num_results]:
                all_results.append({
                    "title": item.get("title", ""), "url": item.get("url", ""),
                    "snippet": item.get("description", ""), "source": "brave",
                })
            sources_used.append("brave_api")
        except Exception:
            pass
    
    # 3. Wikipedia (general knowledge, technology topics)
    wiki_results = _search_wikipedia(query, max(3, num_results // 2))
    if wiki_results:
        all_results.extend(wiki_results)
        sources_used.append("wikipedia")
    
    # 4. Hacker News (tech/business trends, startup data, market discussions)
    hn_results = _search_hackernews(query, max(3, num_results // 2))
    if hn_results:
        all_results.extend(hn_results)
        sources_used.append("hackernews")
    
    # 5. Semantic Scholar (academic research, papers)
    scholar_results = _search_semantic_scholar(query, 3)
    if scholar_results:
        all_results.extend(scholar_results)
        sources_used.append("semantic_scholar")
    
    # Deduplicate by URL
    seen = set()
    unique_results = []
    for r in all_results:
        if r["url"] not in seen:
            seen.add(r["url"])
            unique_results.append(r)
    
    if unique_results:
        return json.dumps({
            "query": query,
            "total_results": len(unique_results),
            "sources": sources_used,
            "results": unique_results[:num_results],
        }, indent=2)
    
    # Last resort: queue Hermes bridge request
    _request_hermes_search(query)
    
    # Graceful degradation
    return json.dumps({
        "query": query,
        "total_results": 0,
        "source": "unavailable",
        "note": "All search sources unavailable. Use your training knowledge (current through early 2025). "
                "A Hermes bridge request has been queued.",
        "results": [],
    }, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# web_fetch — Extract readable text from a web page
# ═══════════════════════════════════════════════════════════════════════

class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "iframe", "svg", "nav", "footer"}
    
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0
        self.title_text = ""
        self.in_title = False
    
    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag in ("br", "p", "li", "h1", "h2", "h3", "h4", "div", "tr"):
            self.parts.append("\n")
    
    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip_depth > 0:
            self.skip_depth -= 1
        elif tag == "title":
            self.in_title = False
        elif tag in ("p", "li", "h1", "h2", "h3", "h4", "div", "blockquote"):
            self.parts.append("\n")
    
    def handle_data(self, data):
        if self.skip_depth > 0:
            return
        if self.in_title:
            self.title_text += data
        text = data.strip()
        if text:
            self.parts.append(text + " ")
    
    def get_text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r'\n{3,}', '\n\n', raw)
        raw = re.sub(r' {2,}', ' ', raw)
        return '\n'.join(l for l in (line.strip() for line in raw.split('\n')) if l)


@beta_tool
def web_fetch(
    url: str,
    max_length: int = 15000,
) -> str:
    """
    Fetch and extract readable text content from a web page URL.
    Strips HTML, scripts, styles, and navigation elements.
    
    Args:
        url: Full URL of the web page to fetch.
        max_length: Maximum characters of text to return (default 15000).
    
    Returns:
        JSON string with title and extracted text content.
    """
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "DeepResearchAgent/1.0",
            "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        })
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read(1024 * 1024).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raise ToolError(f"HTTP {e.code} fetching {url}")
    except Exception as e:
        raise ToolError(f"Failed to fetch {url}: {e}")
    
    # Extract title
    title = ""
    tm = re.search(r'<title[^>]*>(.*?)</title>', raw, re.I | re.S)
    if tm:
        title = tm.group(1).strip()
        # Decode HTML entities
        import html
        title = html.unescape(title)
    
    # Extract text
    extractor = _TextExtractor()
    try:
        extractor.feed(raw)
    except Exception:
        text = re.sub(r'<[^>]+>', ' ', raw)
        text = re.sub(r'\s+', ' ', text).strip()
    else:
        text = extractor.get_text()
        if not title and extractor.title_text:
            title = extractor.title_text.strip()
    
    if len(text) > max_length:
        text = text[:max_length] + "\n\n[... content truncated ...]"
    
    return json.dumps({
        "url": url,
        "title": title,
        "text_length": len(text),
        "text": text,
    }, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# evaluate_source — Rate source credibility
# ═══════════════════════════════════════════════════════════════════════

HIGH_AUTH_DOMAINS = {
    "arxiv.org", "nature.com", "science.org", "ieee.org", "acm.org",
    "reuters.com", "bloomberg.com", "wsj.com", "nytimes.com", "bbc.com",
    "economist.com", "gartner.com", "mckinsey.com", "cbinsights.com",
    "crunchbase.com", "statista.com", "sec.gov", "nih.gov", "who.int",
    "worldbank.org", "github.com", "ycombinator.com", "a16z.com",
}

LOW_AUTH_DOMAINS = {
    "medium.com", "substack.com", "blogspot.com", "wordpress.com",
    "quora.com", "reddit.com", "buzzfeed.com", "change.org",
}


@beta_tool
def evaluate_source(
    url: str,
    title: str = "",
    snippet: str = "",
    date: str = "",
) -> str:
    """
    Evaluate the credibility of a web source based on domain authority,
    content signals, and recency.
    
    Args:
        url: The URL of the source.
        title: Optional page title.
        snippet: Optional text snippet from the source.
        date: Optional publication date (ISO format preferred).
    
    Returns:
        JSON string with credibility score (0-1) and breakdown.
    """
    domain = urlparse(url).netloc.lower()
    if domain.startswith("www."):
        domain = domain[4:]
    
    # Authority
    authority = 0.50
    for ha in HIGH_AUTH_DOMAINS:
        if domain == ha or domain.endswith(f".{ha}"):
            authority = 0.90
            break
    else:
        for la in LOW_AUTH_DOMAINS:
            if la in domain:
                authority = 0.30
                break
    
    # TLD boost
    if domain.endswith(".gov"):
        authority = max(authority, 0.85)
    elif domain.endswith(".edu"):
        authority = max(authority, 0.80)
    elif domain.endswith(".org"):
        authority = max(authority, 0.60)
    
    # Recency
    recency = 0.50
    if date:
        m = re.findall(r'(\d{4})-(\d{2})-(\d{2})', date)
        if m:
            try:
                from datetime import datetime
                y, mo, d = int(m[0][0]), int(m[0][1]), int(m[0][2])
                age = (datetime.now() - datetime(y, mo, d)).days
                if age < 30:    recency = 0.95
                elif age < 90:  recency = 0.90
                elif age < 180: recency = 0.80
                elif age < 365: recency = 0.70
                elif age < 730: recency = 0.55
                else:           recency = 0.35
            except ValueError:
                pass
    
    # Content signals
    content_score = 0.50
    text = snippet + " " + title
    text_lower = text.lower()
    
    cites = sum(1 for s in ["according to", "study by", "research from", "source:",
                             "reference:", "[1]", "(1)"] if s in text_lower)
    if cites >= 3:       content_score += 0.20
    elif cites >= 1:     content_score += 0.10
    
    red_flags = ["sponsored", "affiliate link", "paid advertisement",
                 "secret trick", "you won't believe", "guaranteed returns"]
    for flag in red_flags:
        if flag in text_lower:
            content_score -= 0.15
    
    content_score = max(0.05, min(0.95, content_score))
    
    # Overall
    overall = round((authority * 0.45) + (recency * 0.20) + (content_score * 0.35), 2)
    
    return json.dumps({
        "url": url,
        "domain": domain,
        "overall_score": overall,
        "authority_score": round(authority, 2),
        "recency_score": round(recency, 2),
        "content_signal_score": round(content_score, 2),
    }, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# memory_save / memory_recall — Persistent knowledge store
# ═══════════════════════════════════════════════════════════════════════

import os as _os

_MEMORY_DIR = _os.path.expanduser("~/.deep-research/memory")
_os.makedirs(_MEMORY_DIR, exist_ok=True)


@beta_tool
def memory_save(
    key: str,
    content: str,
    tags: str = "",
) -> str:
    """
    Save a fact or finding to persistent memory for cross-session recall.
    Use for important findings, verified facts, and user preferences.
    
    Args:
        key: Unique identifier for this memory entry (e.g., "tam:food-delivery-india").
        content: The content to save (fact, finding, insight).
        tags: Comma-separated tags for categorization.
    
    Returns:
        Confirmation message.
    """
    h = hashlib.sha256(key.encode()).hexdigest()[:16]
    fpath = _os.path.join(_MEMORY_DIR, f"{h}.json")
    
    entry = {
        "key": key,
        "content": content,
        "tags": [t.strip() for t in tags.split(",") if t.strip()],
        "timestamp": time.time(),
    }
    
    with open(fpath, "w") as f:
        json.dump(entry, f, indent=2)
    
    # Update index
    idx_path = _os.path.join(_MEMORY_DIR, "_index.json")
    idx = {}
    if _os.path.exists(idx_path):
        with open(idx_path) as f:
            idx = json.load(f)
    idx[key] = fpath
    with open(idx_path, "w") as f:
        json.dump(idx, f, indent=2)
    
    return f"Saved: {key} ({len(content)} chars)"


@beta_tool
def memory_recall(
    query: str,
) -> str:
    """
    Search persistent memory for previously saved findings and facts.
    
    Args:
        query: Keyword or phrase to search for in memory entries.
    
    Returns:
        JSON string with matching memory entries.
    """
    idx_path = _os.path.join(_MEMORY_DIR, "_index.json")
    if not _os.path.exists(idx_path):
        return json.dumps({"matches": [], "query": query})
    
    with open(idx_path) as f:
        idx = json.load(f)
    
    matches = []
    q = query.lower()
    for key, fpath in idx.items():
        if _os.path.exists(fpath):
            with open(fpath) as f:
                entry = json.load(f)
            if q in entry.get("content", "").lower() or q in entry.get("key", "").lower():
                matches.append(entry)
    
    matches.sort(key=lambda e: e.get("timestamp", 0), reverse=True)
    
    return json.dumps({
        "query": query,
        "match_count": len(matches),
        "matches": matches[:10],
    }, indent=2)


# ═══════════════════════════════════════════════════════════════════════
# Tool registry — All custom tools
# ═══════════════════════════════════════════════════════════════════════

CUSTOM_TOOLS = [web_search, web_fetch, evaluate_source, memory_save, memory_recall]

# Tool subsets for different subagents
RESEARCH_TOOLS = [web_search, web_fetch, evaluate_source, memory_save, memory_recall]
ANALYSIS_TOOLS = [memory_recall, memory_save]
FACT_CHECK_TOOLS = [web_search, web_fetch, evaluate_source, memory_recall]
REPORT_TOOLS = [memory_recall]
BUSINESS_TOOLS = [web_search, web_fetch, evaluate_source, memory_save, memory_recall]

# Anthropic's built-in server-side web search (no separate API key needed)
# This is added directly to the BetaToolRunner params as a server tool
ANTHROPIC_SERVER_WEB_SEARCH = {
    "type": "web_search_20260209",
    "name": "anthropic_web_search",
}
