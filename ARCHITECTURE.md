# Deep Research Agent — Architecture

> A first-principles walkthrough of the multi-agent deep research system.  
> Covers the design philosophy, request lifecycle, agent harness, data flow, and quality guardrails.

---

## 1. Philosophy & First Principles

### Why Multi-Agent?

A single monolithic LLM prompt tends to:
- **Hallucinate** when asked to search, verify, and write in one shot
- **Exceed context windows** on deep topics
- **Lack specialization** — one prompt can’t be great at search, synthesis, fact-checking, and formatting simultaneously

The system splits these concerns into **specialized subagents**, each a distinct `BetaToolRunner` with its own tools and instructions.  An **Orchestrator** coordinates them via tool calls, making high-level decisions about what to delegate, when to verify, and how to structure the final output.

### Why Anthropic BetaToolRunner?

`BetaToolRunner` (from `anthropic.lib.tools`) provides a **first-class agentic loop**:
- The model decides *which* tool to call
- The framework invokes the tool and feeds the result back
- The loop continues until the model produces a final text response

This is cleaner than manual "while True: call LLM → parse tool_calls → execute → repeat" orchestration.

### Why DSPy?

DSPy provides a **self-improvement feedback loop**:
- Define structured input→output signatures for each research stage
- `BootstrapFewShot` learns from successful runs
- `MIPRO` optimizes prompts automatically
- Metrics (citation accuracy, source diversity, completeness) drive improvement

### Core Principles

| Principle | Implementation |
|-----------|-----------------|
| **Separation of Concerns** | 4 subagents: Researcher, Analyst, Fact-Checker, Reporter |
| **Defensive Delegation** | Every subagent call is wrapped in `_safe_delegate` with error recovery |
| **Source Provenance** | Every claim requires `[1]`, `[2]` citations with a Sources section |
| **Cost Awareness** | Token tracking, cost estimation, and judicious subagent dispatch |
| **Cross-Session Memory** | JSON-backed memory with keyword search for compound learning |
| **Quality Gates** | Source credibility, cross-consistency, hallucination, and bias guards |

---

## 2. System Architecture

```mermaid
graph TB
    subgraph Client
        WebUI["🖥️ Web Dashboard<br/>localhost:8777"]
        CLI["⌨️ CLI<br/>deep-research 'topic'"]
        PythonAPI["🐍 Python API<br/>run_deep_research()"]
    end

    subgraph Server["HTTP Server (server.py)"]
        Router["🌐 HTTP Router<br/>GET / POST /status /download"]
        JobManager["📋 Job Manager<br/>jobs{} + events[]"]
    end

    subgraph Orchestrator["Orchestrator Agent"]
        OLoop["🧠 BetaToolRunner Loop"]
        OTools["🔧 Orchestrator Tools"]
        OPrompt["📜 System Prompt<br/>workflow rules, memory usage, cost awareness"]
    end

    subgraph Subagents["Specialized Subagents"]
        Research["🔍 Researcher<br/>web_search, web_fetch, source_eval"]
        Analysis["📊 Analyst<br/>synthesize, pattern_detect, memory_recall"]
        FactCheck["✅ Fact-Checker<br/>cross_ref, verify, hallucination_guard"]
        Reporter["📝 Reporter<br/>format, cite, structure"]
        Business["💼 Business Validator<br/>PMF, TAM, competition, biz model"]
    end

    subgraph Guardrails["Quality Guardrails"]
        Cred["🔐 Source Credibility<br/>domain + content + recency"]
        Consist["🔄 Cross-Consistency<br/>min 2 independent sources"]
        Hallu["👻 Hallucination Detection<br/>unsupported stats, absolutes"]
        Bias["⚖️ Bias Detection<br/>loaded language, missing counterpoints"]
    end

    subgraph Memory["Memory Layer"]
        MemStore["💾 JSON-backed Store<br/>~/.deep-research/memory/"]
        MemIndex["📇 Keyword Index<br/>_index.json"]
    end

    subgraph Output["Output Layer"]
        HTMLReport["📄 HTML Report<br/>A4-printable, section numbering"]
        MDReport["📝 Markdown Report<br/>citations, confidence levels"]
        EvalTrace["📊 Eval Trace<br/>DSPy training data"]
    end

    WebUI --> Router
    CLI --> Orchestrator
    PythonAPI --> Orchestrator
    Router --> JobManager
    JobManager --> OLoop
    OLoop --> OTools
    OTools --> Research
    OTools --> Analysis
    OTools --> FactCheck
    OTools --> Reporter
    OTools --> Business
    Research --> Guardrails
    Analysis --> Guardrails
    FactCheck --> Guardrails
    Research --> Memory
    Analysis --> Memory
    FactCheck --> Memory
    Reporter --> HTMLReport
    Reporter --> MDReport
    OLoop --> EvalTrace
    Memory --> OPrompt
    Guardrails --> Reporter
```

### Component Legend

| Symbol | Meaning |
|--------|---------|
| 🖥️ | User-facing interface |
| 🧠 | LLM-driven agent loop |
| 🔧 | Tool registry |
| 🔍/📊/✅/📝 | Specialized subagent |
| 🔐/🔄/👻/⚖️ | Quality guard |
| 💾 | Persistent storage |
| 📄/📝 | Output formats |

---

## 3. Request Lifecycle

A single research request flows through the system in **7 phases**.  Each phase is observable via the live activity feed in the web dashboard.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant WebUI as Web Dashboard
    participant Server as HTTP Server
    participant JobMgr as Job Manager
    participant Orch as Orchestrator
    participant Mem as Memory Layer
    participant Sub as Subagents
    participant Guard as Guardrails
    participant Out as Output

    User->>WebUI: Enter query + mode
    WebUI->>Server: POST /research {query, mode}
    Server->>JobMgr: Create job_id, spawn thread
    JobMgr->>Orch: run_deep_research(topic, mode)

    Orch->>Mem: _load_memory_context(topic)
    Mem-->>Orch: Prior findings (if any)
    Orch->>Orch: Build user prompt + system prompt

    alt mode == "business"
        Orch->>Sub: delegate_business_validation()
        Sub-->>Orch: PMF, TAM, competition, biz model
    else mode == "standard"
        Orch->>Sub: delegate_research(query 1)
        Sub-->>Orch: Findings + sources
        Orch->>Sub: delegate_research(query 2)
        Sub-->>Orch: Findings + sources
        Orch->>Sub: delegate_research(query N)
        Sub-->>Orch: Findings + sources
        Orch->>Sub: delegate_analysis(findings)
        Sub-->>Orch: Themes, insights, contradictions
        Orch->>Sub: delegate_factcheck(claims)
        Sub-->>Orch: Verified / disputed claims
    end

    Orch->>Sub: generate_report(...)
    Sub->>Guard: Run all guards
    Guard-->>Sub: Quality scores
    Sub-->>Orch: Markdown report

    Orch->>Mem: _auto_save_memory(topic, report)
    Orch->>Out: Compute tokens, cost, elapsed time
    Orch->>Out: save_eval_trace()
    Out-->>JobMgr: ResearchResult
    JobMgr-->>Server: {status: "complete", ...}
    Server-->>WebUI: 200 OK + job_id

    loop Poll every 2.2s
        WebUI->>Server: GET /status/:job_id
        Server-->>WebUI: {status, events[], progress}
    end

    WebUI->>User: Display report + TOC + activity log
```

### Phase Breakdown

#### Phase 1: Ingress (User → Server)
- User submits query via Web UI (`POST /research`), CLI, or Python API
- Server generates a `job_id` (SHA-256 hash), stores initial state, spawns a background thread
- Thread runs `run_deep_research()` or `run_business_validation_research()`

#### Phase 2: Memory Injection
- Orchestrator searches persistent memory for prior research on the same topic
- Relevant findings are injected into the system prompt as context
- This enables **compound learning** across sessions

#### Phase 3: Query Decomposition (Standard Mode Only)
- Orchestrator breaks the topic into 2–4 specific research queries
- Each query targets a different angle (market size, competition, technology, trends)
- Business mode skips this — it runs a single `delegate_business_validation` call

#### Phase 4: Subagent Delegation
- **Researcher**: Searches web, fetches pages, evaluates source credibility, saves findings to memory
- **Analyst**: Synthesizes raw findings into themes, patterns, contradictions, insights with confidence levels
- **Fact-Checker**: Verifies claims against web sources; assigns VERIFIED / LIKELY / UNVERIFIED / DISPUTED
- **Business Validator**: Runs PMF analysis, TAM/SAM/SOM sizing, competitive landscape, business model evaluation

Each subagent is a **separate `BetaToolRunner` instance** with its own tool set and system prompt.

#### Phase 5: Report Generation
- Reporter subagent combines all findings, analysis, and fact-check results
- Applies formatting rules: executive summary, citations, confidence levels, limitations, alternative viewpoints, actionable recommendations
- Guardrails run automatically during generation

#### Phase 6: Persistence
- Report auto-saved to `~/.deep-research/reports/<id>.html`
- Memory entry created with topic tags for future recall
- Eval trace saved for DSPy optimization

#### Phase 7: Delivery
- Client polls `/status/:job_id` every 2.2 seconds
- Receives live events ("Initializing...", "Running research subagent...", "Generating final report...")
- Final payload includes: report HTML, elapsed time, token counts, estimated cost

---

## 4. The Agent Harness

The **Agent Harness** is the core abstraction that wires together the Orchestrator, subagents, tools, and guardrails.  It is implemented as a **layered toolkit** rather than a rigid framework.

```mermaid
graph LR
    subgraph "Layer 4: Interfaces"
        CLI["CLI (cli.py)"]
        Web["Web Server (server.py)"]
        API["Python API (orchestrator.py)"]
    end

    subgraph "Layer 3: Orchestrator"
        ORCH["BetaToolRunner<br/>+ ORCHESTRATOR_TOOLS"]
        ORCH_PROMPT["System Prompt<br/>workflow, rules, memory, cost"]
    end

    subgraph "Layer 2: Subagents"
        RESEARCH["Researcher<br/>BetaToolRunner + RESEARCH_TOOLS"]
        ANALYSIS["Analyst<br/>BetaToolRunner + ANALYSIS_TOOLS"]
        FACT["Fact-Checker<br/>BetaToolRunner + FACT_CHECK_TOOLS"]
        REPORT["Reporter<br/>BetaToolRunner + REPORT_TOOLS"]
        BIZ["Business<br/>BetaToolRunner + BUSINESS_TOOLS"]
    end

    subgraph "Layer 1: Tools"
        WEB["web_search<br/>web_fetch<br/>evaluate_source"]
        MEM["memory_save<br/>memory_recall"]
        GUARD["source_credibility<br/>cross_consistency<br/>hallucination_detect<br/>bias_detect"]
        ANTHRO["anthropic_web_search<br/>(server-side tool)"]
    end

    subgraph "Layer 0: Infrastructure"
        ANTH["Anthropic API<br/>Claude Sonnet/Opus"]
        BRAVE["Brave Search API<br/>(optional fallback)"]
        DSPY["DSPy Optimizer<br/>BootstrapFewShot + MIPRO"]
    end

    CLI --> ORCH
    Web --> ORCH
    API --> ORCH
    ORCH --> RESEARCH
    ORCH --> ANALYSIS
    ORCH --> FACT
    ORCH --> REPORT
    ORCH --> BIZ
    RESEARCH --> WEB
    RESEARCH --> MEM
    RESEARCH --> ANTHRO
    ANALYSIS --> MEM
    ANALYSIS --> GUARD
    FACT --> WEB
    FACT --> GUARD
    REPORT --> MEM
    REPORT --> GUARD
    BIZ --> WEB
    BIZ --> MEM
    WEB --> ANTHRO
    WEB --> BRAVE
    GUARD --> ANTHRO
    DSPY --> ORCH
```

### 4.1 Orchestrator (The Conductor)

The Orchestrator is the **only** agent that coordinates.  It does not search the web or verify claims itself — it decides *which* subagent to call and with what arguments.

**Key Design Decisions:**

| Decision | Rationale |
|----------|-----------|
| `@beta_tool` decorated functions | Anthropic SDK handles the agentic loop natively |
| `_safe_delegate()` wrapper | Subagent failures return structured JSON instead of crashing the orchestrator |
| Context-var step emitter | Progress events flow across threads without polluting function signatures |
| Max 8–15 tool iterations | Prevents runaway loops and excessive API costs |

**Orchestrator Tools:**

```python
ORCHESTRATOR_TOOLS = [
    delegate_research,      # → Researcher subagent
    delegate_analysis,      # → Analyst subagent
    delegate_factcheck,     # → Fact-Checker subagent
    delegate_business_validation,  # → Business suite
    generate_report,        # → Reporter subagent
]
```

### 4.2 Subagent Pattern

Each subagent follows an identical **structural pattern**:

```python
def run_<name>_subagent(inputs...) -> output:
    client = Anthropic(api_key=config.anthropic_api_key)
    
    runner = BetaToolRunner(
        client=client,
        params={
            "model": config.model,
            "max_tokens": config.max_tokens,
            "system": <SPECIALIZED_INSTRUCTIONS>,
            "messages": [{"role": "user", "content": <TASK_PROMPT>}],
            "tools": [ANTHROPIC_SERVER_WEB_SEARCH],  # server-side search
        },
        tools=<SPECIALIZED_TOOLS>,  # client-side tools (memory, guards, fetch)
        max_iterations=config.subagent_max_iterations,
    )
    
    final_message = runner.until_done()
    return _extract_text(final_message)
```

**Why this works:**
- Each subagent has a **narrow, well-defined objective** (research → analyze → verify → report)
- The system prompt for each is **specialized** — no single prompt tries to do everything
- Server-side `anthropic_web_search` is always available as a fallback when Brave API is missing
- Client-side tools (memory, guards) are shared across subagents for consistency

### 4.3 Tool Registry

Tools are organized by subagent but share common infrastructure:

| Tool | Category | Purpose |
|------|----------|---------|
| `web_search` | Research | Brave Search API (optional) |
| `web_fetch` | Research | Scrape and extract page text |
| `evaluate_source` | Research | Score credibility (0–1) |
| `memory_save` | Memory | Store findings for cross-session recall |
| `memory_recall` | Memory | Retrieve past findings by keyword |
| `source_credibility` | Guard | Domain authority + content signals |
| `cross_consistency` | Guard | Require ≥2 independent sources |
| `hallucination_detect` | Guard | Flag unsupported stats, absolutes |
| `bias_detect` | Guard | Detect loaded language, echo chambers |
| `anthropic_web_search` | Infrastructure | Server-side search (no API key) |

### 4.4 Error Recovery

The harness implements **three tiers** of error handling:

1. **Subagent-level**: `_safe_delegate()` catches exceptions and returns JSON with `error: true` and `recoverable: true/false`
2. **Orchestrator-level**: The orchestrator sees the error JSON and can retry, skip, or abort
3. **Server-level**: Job manager catches all unhandled exceptions and marks the job as `status: "error"`

```python
def _is_recoverable(exc: Exception) -> bool:
    msg = str(exc).lower()
    transient = ["timeout", "rate limit", "429", "503", "connection"]
    return any(t in msg for t in transient)
```

---

## 5. Data Flow

### 5.1 Standard Research Flow

```
User Query
    │
    ▼
┌─────────────────┐
│  Memory Check   │ ──→ Prior findings (if any)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Query Decompose │ ──→ query_1, query_2, query_3
└────────┬────────┘
         │
    ┌────┴────┬────────┐
    ▼         ▼        ▼
 Research  Research  Research
    │         │        │
    └────┬────┘        │
         ▼             │
    ┌─────────┐        │
    │ Analyst │ ←───────┘
    └────┬────┘
         ▼
    ┌────────────┐
    │ Fact-Check │ ←── key claims from analysis
    └────┬───────┘
         ▼
    ┌─────────┐
    │ Reporter│ ←── findings + analysis + factcheck
    └────┬────┘
         ▼
    ┌─────────┐
    │ HTML/MD │
    └────┬────┘
         ▼
    ┌─────────┐
    │ Memory  │ ←── auto-save executive summary
    └─────────┘
```

### 5.2 Business Validation Flow

```
Product Description
    │
    ▼
┌──────────────────────────┐
│ delegate_business_validation│
│  ├─ PMF Analysis          │
│  ├─ TAM/SAM/SOM Sizing    │
│  ├─ Competitive Landscape │
│  └─ Business Model        │
└───────────┬──────────────┘
            │
            ▼
    ┌──────────────┐
    │ Fact-Check   │ ←── market size claims, competitor data
    └──────┬───────┘
           ▼
    ┌──────────────┐
    │ Reporter     │ ←── report_type='business_validation'
    └──────┬───────┘
           ▼
    ┌──────────────┐
    │ HTML Report  │
    └──────────────┘
```

---

## 6. Memory Architecture

Memory is **not** LLM-driven.  It is a deterministic, JSON-backed keyword search system.

```mermaid
graph LR
    A[User Query] --> B{Keyword Match}
    B -->|≥2 keyword matches| C[Retrieve Top-3 Entries]
    B -->|<2 matches| D[Skip Memory]
    C --> E[Inject into Orchestrator Prompt]
    F[Report Complete] --> G[Extract Summary]
    G --> H[SHA-256 Key]
    H --> I[Save to ~/.deep-research/memory/]
    I --> J[Update _index.json]
```

**Storage Format:**
```json
{
  "key": "research:abc123",
  "content": "Executive summary text...",
  "tags": ["market_size", "ai", "assistants"],
  "source": "auto-save",
  "timestamp": 1715689200.0,
  "mode": "standard"
}
```

**Why not vector DB?**
- The system is designed to run **locally** with zero external dependencies beyond the Anthropic API
- Keyword search is **deterministic** and fast for the typical research session count (< 1000 entries)
- No embedding model or vector store to install or maintain

---

## 7. Quality Guardrails

Guardrails run at **two levels**:

### 7.1 Inline (During Research)
- `evaluate_source()` scores every source on domain authority, content quality, and recency
- `hallucination_detect()` flags unsupported statistics and absolute language
- `bias_detect()` checks for loaded language and missing counterpoints

### 7.2 Post-Generation (On Reports)
- `cross_consistency()` ensures ≥2 independent sources for major claims
- Citation count check: reports with < 3 citations are flagged as low quality
- Confidence levels required for all key findings (high / medium / low)

### 7.3 Guardrail Flow

```mermaid
flowchart LR
    A[Source Found] --> B{evaluate_source}
    B -->|score > 0.6| C[Accept]
    B -->|score <= 0.6| D[Flag Low Credibility]
    C --> E[Claim Extracted]
    E --> F{hallucination_detect}
    F -->|clean| G[Include in Report]
    F -->|flagged| H[Send to Fact-Checker]
    H --> I{corroboration >= 2}
    I -->|yes| G
    I -->|no| J[Downgrade Confidence]
```

---

## 8. Cost & Performance Model

### Token Economics

```
Cost per run ≈ (input_tokens / 1M) × $3.00 + (output_tokens / 1M) × $15.00
```

Typical run: ~$0.06 (Claude Sonnet 4.6)

### Optimization Strategies

| Strategy | Mechanism |
|----------|-----------|
| **Query Decomposition** | 2–4 targeted queries instead of 1 broad one |
| **Subagent Iteration Limits** | `subagent_max_iterations` caps per-subagent loops |
| **Orchestrator Iteration Limits** | `max_tool_iterations` caps total orchestrator loops |
| **Memory Recall** | Reuses past findings to reduce redundant research |
| **DSPy Optimization** | Learns from successful traces to improve prompt efficiency |
| **Source Budget** | `MAX_SOURCES` limits sources fetched per sub-query |

### Performance Budget

```
Standard Research:    2–4 research calls + 1 analysis + 1 factcheck + 1 report = ~$0.04–$0.08
Business Validation:  1 business suite + 1 factcheck + 1 report = ~$0.05–$0.10
Simple Questions:     1 research call + 1 report = ~$0.02
```

---

## 9. Deployment Architecture

```mermaid
graph TB
    subgraph "User Machine"
        Browser["Browser<br/>http://localhost:8777"]
        Terminal["Terminal<br/>deep-research CLI"]
    end

    subgraph "Python Process"
        HTTPServer["HTTP Server<br/>ThreadingHTTPServer"]
        BackgroundThread["Background Thread<br/>run_deep_research()"]
        AnthropicClient["Anthropic Client<br/>BetaToolRunner"]
    end

    subgraph "Local Filesystem"
        Reports["~/.deep-research/reports/"]
        Memory["~/.deep-research/memory/"]
        Traces["~/.deep-research/traces/"]
    end

    subgraph "External APIs"
        AnthropicAPI["Anthropic API<br/>claude-sonnet-4-6"]
        BraveAPI["Brave Search API<br/>(optional)"]
    end

    Browser --> HTTPServer
    Terminal --> HTTPServer
    HTTPServer --> BackgroundThread
    BackgroundThread --> AnthropicClient
    AnthropicClient --> AnthropicAPI
    BackgroundThread --> BraveAPI
    BackgroundThread --> Reports
    BackgroundThread --> Memory
    BackgroundThread --> Traces
```

**Why single-process?**
- Zero deployment complexity — `python3 server.py` and it works
- No Docker, no Kubernetes, no database server
- All state is file-system backed
- Threads handle concurrent requests; no need for a separate worker pool

**Scaling Path:**
- To handle 10+ concurrent users: switch to `ThreadPoolExecutor` or `asyncio` workers
- To persist across restarts: the file-system stores already do this
- To add authentication: middleware in `BaseHTTPRequestHandler`

---

## 10. File Structure

```
deep-research-harness/
├── server.py                          # HTTP server + dashboard UI
├── src/deep_research/
│   ├── __init__.py                    # Package init, version
│   ├── config.py                      # Env vars + defaults
│   ├── tools.py                       # Tool implementations (search, fetch, memory, guards)
│   ├── agents.py                      # Subagent definitions (researcher, analyst, etc.)
│   ├── orchestrator.py                # Main orchestrator + ResearchResult
│   ├── guardrails.py                  # Quality guards (credibility, consistency, bias)
│   ├── business.py                    # Business analysis (PMF, TAM, competition)
│   ├── pipeline.py                    # DSPy optimization pipeline
│   ├── training.py                    # Eval trace computation + DSPy training
│   ├── search_test.py                 # Diagnostic: test search sources
│   ├── async_agents.py                # Async subagent variants (future use)
│   └── cli.py                         # CLI entry point
├── pyproject.toml
├── requirements.txt
├── start-server.sh
├── README.md
└── ARCHITECTURE.md                    # ← This file
```

---

## 11. Design Decisions Summary

| Decision | Chosen | Rejected | Reason |
|----------|--------|----------|--------|
| Orchestration | `BetaToolRunner` | LangChain / custom loop | Native Anthropic SDK, cleaner abstraction |
| Web Search | Anthropic server-side + Brave | Serper, Google CSE | Server-side needs no API key; Brave is free-tier friendly |
| Memory | JSON keyword index | Vector DB (Pinecone, Chroma) | Zero deps, deterministic, local-first |
| Subagents | 4 specialized agents | Single agent | Separation of concerns, specialization |
| UI | Raw HTML/JS in server.py | React/Vue/Next.js | Single file, no build step, zero dependencies |
| Persistence | File system | PostgreSQL / Redis | No deployment complexity |
| Optimization | DSPy | Manual prompt tuning | Automatic, metric-driven improvement |
| Error Handling | Structured JSON errors | Exceptions bubble up | Orchestrator can recover from subagent failures |

---

*Last updated: May 2026*
