# Co-Scientist Product Specification

## What Is This System?

An AI co-scientist where **LLMs (Claude and/or Gemini) do ALL the intellectual work**: searching literature, generating hypotheses, debating ideas, reviewing for correctness, ranking by quality, evolving better ideas, and synthesizing research overviews. Each "agent" is an LLM given a specialized role and tools. There is no hard-coded logic doing the science — the LLM reasons, searches, and decides at every step.

---

## How Every Agent Uses the LLM

**This is the critical point.** Every agent = an LLM call with a specialized system prompt + tools. The LLM does the thinking:

| Agent | What the LLM does | Tools the LLM can call |
|-------|-------------------|----------------------|
| **Supervisor** | LLM looks at system statistics and DECIDES what to do next: generate more hypotheses? run reviews? do a tournament? stop? | None (pure reasoning) |
| **Generation** | LLM searches the web for papers, reads them, reasons about gaps, and WRITES novel hypotheses grounded in literature | web_search, academic_search, read_paper_pdf |
| **Reflection** | LLM searches for evidence for/against a hypothesis, decomposes it into assumptions, checks each one, WRITES a structured review | web_search, academic_search, read_paper_pdf |
| **Ranking** | LLM reads two hypotheses side-by-side and JUDGES which is better in a simulated scientific debate (multi-turn for top hypotheses) | None (pure reasoning) |
| **Evolution** | LLM reads a top hypothesis + its critique, searches for ways to improve it, WRITES a better child hypothesis | web_search, academic_search, read_paper_pdf |
| **Meta-review** | LLM reads all reviews and tournament results, WRITES feedback for other agents + a research overview mapping the field | web_search, academic_search |
| **Proximity** | No LLM — pure TF-IDF math to compute hypothesis similarity | None |
| **Gap Mining** | LLM reads 100+ paper abstracts and IDENTIFIES unresolved research gaps | web_search, academic_search |

**"Agent" = LLM + system prompt + tools.** The LLM IS the agent. There is no separate logic.

---

## How Paper Search Works (Two Layers)

**Layer 1: Initial Corpus (Seed & Expand — runs once at start)**
Automated API calls (no LLM) build a starting library of ~100-150 papers:
1. OpenAlex: find top-cited paper → the "Seed"
2. Semantic Scholar: 50 recommended papers + 20 influential citations of the Seed (graph walk)
3. arXiv: 50 latest preprints (breaking news, last 48h)
4. Existing sources: Semantic Scholar keyword, OpenReview, PMLR, CVF
5. Deduplicate → ~100-150 papers with titles, abstracts, authors, PDF links

**Layer 2: Agent-Driven Search (runs during every agent call)**
When the Generation agent is creating a hypothesis about "capsid protein interactions", the LLM can:
- Call `academic_search("capsid protein binding mechanisms")` → get 10 more specific papers
- Call `read_paper_pdf("https://arxiv.org/pdf/...")` → read the full text of a relevant paper
- Call `web_search("capsid-forming PICIs 2024 breakthrough")` → find recent non-academic results

The LLM decides what to search for based on what it's working on. Each agent can search independently. This is exactly how the paper works — there's a base corpus, but agents actively search for MORE during their execution.

---

## Section-by-Section Paper Mapping

### Section 3.1: System Overview (4 components)

| Paper Component | Paper Reference | Our Implementation | Status |
|----------------|----------------|-------------------|--------|
| Natural language interface | "Scientists interact via natural language" | React chat UI + FastAPI backend (already built) | **Implemented** |
| Asynchronous task framework | "Supervisor agent manages worker task queue" | Supervisor agent with LLM-driven task scheduling (new) | **To build** |
| Specialized agents | "Generation, Reflection, Ranking, Evolution, Proximity, Meta-review" | All 6 agents present. Need: tools, 4 gen modes, 6 reflection passes | **Partially built** |
| Context memory | "Persistent context memory to store and retrieve states" | JSON state store exists. Need: shared memory accessible to all agents | **To enhance** |

### Section 3.2: Research Goal → Research Plan Configuration

| Paper | Our Implementation | Justification |
|-------|-------------------|---------------|
| "The system parses the goal to derive a research plan configuration — preferences, attributes, constraints, evaluation criteria" | **LLM parses the user's goal** into structured config: what kind of hypotheses to generate, evaluation criteria (novelty, feasibility), constraints. This config is stored in Context Memory and read by all agents. | The paper does this with Gemini. We do it with Claude/Gemini. The LLM extracts what the scientist wants. |

**Current codebase:** User provides goal as a string + optional constraints dict. No LLM parsing.
**Target:** LLM reads the goal and produces a structured research plan (what to prioritize, what to avoid, evaluation criteria).

### Section 3.3.1: Generation Agent

The paper describes **4 modes**. In each mode, the LLM does all the work:

#### Mode 1: Literature Exploration via Web Search
> *"The agent iteratively searches the web, retrieves and reads relevant research articles, and grounds its reasoning by summarizing prior work."*

**How the LLM does this:**
1. LLM receives the pre-ingested paper corpus (~100-150 papers) as context
2. LLM receives system prompt: "You are a research scientist. Search for papers related to [goal]."
3. LLM calls `academic_search("transformer architectures for low-light detection")` — searching BEYOND the initial corpus
4. Tool returns 10 additional paper titles + abstracts
5. LLM calls `read_paper_pdf("https://arxiv.org/pdf/2401.12345")` to read a promising paper's full text
6. Tool returns extracted text
7. LLM calls `web_search("latest advances in low-light vision 2025")` for recent developments
8. LLM synthesizes the initial corpus + newly searched papers and WRITES hypotheses grounded in literature

**Current codebase:** LLM gets pre-scraped paper abstracts. No searching, no reading.
**Target:** LLM has the initial corpus AND can search for more. Exactly like the paper.

#### Mode 2: Simulated Scientific Debates
> *"The Generation agent simulates scientific debates among experts by employing self-critique and self-play techniques."*

**How the LLM does this:**
1. LLM generates an initial hypothesis proposal
2. LLM takes on "Critic" role, argues AGAINST the hypothesis, searches for counter-evidence
3. LLM takes on "Proponent" role, defends and strengthens the hypothesis
4. 3 rounds of debate (configurable)
5. LLM synthesizes the strongest arguments into a refined hypothesis

**Current codebase:** Not implemented.
**Target:** Multi-turn LLM self-play debate. Each turn is a separate LLM call with tool access.

#### Mode 3: Iterative Assumption Identification
> *"The agent identifies testable intermediate assumptions, which, if proven true, can lead to novel scientific discovery."*

**How the LLM does this:**
1. LLM reasons about the research goal
2. LLM identifies plausible intermediate assumptions (e.g., "if X affects Y, then Z follows")
3. For each assumption, LLM identifies sub-assumptions through conditional reasoning
4. LLM aggregates the chain of assumptions into complete, testable hypotheses

**Current codebase:** Not implemented.
**Target:** LLM does chain-of-thought reasoning to build hypotheses from first principles.

#### Mode 4: Research Expansion
> *"The Generation agent reviews existing hypotheses and the research overview from Meta-review to identify previously unexplored areas."*

**How the LLM does this:**
1. LLM reads the Meta-review's research overview from Context Memory
2. LLM reads existing hypotheses to see what's been covered
3. LLM searches for adjacent research fields via `academic_search` and `web_search`
4. LLM generates hypotheses that bridge unexplored areas

**Current codebase:** Partially implemented (meta_feedback is passed but no active exploration).
**Target:** LLM actively searches for new directions based on meta-review guidance.

### Section 3.3.2: Reflection Agent (6 Sequential Passes)

Each pass is a **separate LLM call**. The LLM acts as a scientific peer reviewer:

| Pass | Paper Description | LLM's Job | Uses Search Tools? |
|------|------------------|-----------|-------------------|
| 1. Initial Review | "Quick screening for correctness, quality, novelty, safety" | LLM reads hypothesis and gives quick verdict. Rejects obvious garbage. | No |
| 2. Full Review | "Full review leveraging web searches to identify relevant articles" | **LLM searches for papers** that relate to this hypothesis. Checks novelty (has this been done?). Checks correctness (does literature support this?). | **Yes** — academic_search, web_search |
| 3. Deep Verification | "Decomposes hypothesis into constituent assumptions, each independently evaluated" | LLM breaks the hypothesis into sub-claims. For each: searches for evidence, evaluates if it holds. | **Yes** — academic_search, read_paper_pdf |
| 4. Observation Review | "Explores whether hypothesis can account for long-tail observations from prior experiments" | LLM searches for existing experimental results. Checks if hypothesis explains known phenomena. | **Yes** — academic_search |
| 5. Simulation Review | "Simulates the mechanism or proposed experiment step-by-step" | LLM does a thought experiment: what happens at each step? What could go wrong? | No |
| 6. Recurrent Review | "Adapts reviews based on tournament results and growing knowledge" | LLM reads tournament history + all prior reviews and gives a final assessment. | No |

**Current codebase:** All 6 passes done in ONE LLM call. LLM returns all 6 reviews at once.
**Target:** 6 SEPARATE LLM calls. Each pass builds on the results of prior passes. Passes 2-4 actively search for evidence. This is the paper's exact design.

**Why this matters:** In the current codebase, the "Full Review" can't actually search the web because it's part of a single JSON response. In our target, the Full Review is its own LLM call with tools — the LLM DECIDES to search for "has this been proposed before?" and gets real results.

### Section 3.3.3: Ranking Agent

> *"Elo-based tournament with pairwise comparisons facilitated by simulated scientific debates."*

**How the LLM does this:**
1. LLM receives two hypotheses (A and B) with full descriptions
2. LLM acts as a scientific judge: compares novelty, correctness, testability
3. For top-ranked hypotheses: 3-round debate (LLM argues for A, then for B, then decides)
4. For lower-ranked: single comparison
5. LLM outputs: winner (A or B) + rationale + confidence

**Current codebase:** Already well-implemented. Uses `llm.judge_pair()`.
**Target:** Keep as-is. This matches the paper.

### Section 3.3.4: Proximity Agent

> *"Computes similarity between research hypotheses and proposals, builds a proximity graph."*

**How it works:** TF-IDF vectors + cosine similarity. No LLM needed.

**Current codebase:** Already well-implemented.
**Target:** Keep as-is. This matches the paper.

### Section 3.3.5: Evolution Agent

> *"Continuously refines top-ranked hypotheses using several strategies."*

The paper describes 6 strategies. For each, the LLM does the intellectual work:

| Strategy | Paper Description | LLM's Job | Uses Search? |
|----------|------------------|-----------|-------------|
| Enhancement through grounding | "Generating search queries, retrieving and reading articles, suggesting improvements" | LLM searches for papers that support/extend the hypothesis, reads them, writes an improved version | **Yes** |
| Feasibility improvements | "Addresses issues, rectifies underlying problems with invalid assumptions" | LLM reads the critique, identifies practical problems, rewrites to fix them | Optionally |
| Inspiration from existing | "Creates new hypotheses inspired by existing top-ranked ones" | LLM reads multiple top hypotheses and creates new ones combining insights | No |
| Combination | "Directly combines best aspects of several top-ranking hypotheses" | LLM reads 2-3 top hypotheses and merges their best ideas | No |
| Simplification | "Simplifies hypotheses for easier verification and testing" | LLM strips complexity while preserving the core insight | No |
| Out-of-box thinking | "Explores out-of-the-box ideas by moving away from existing hypotheses" | LLM deliberately searches for unrelated fields and generates divergent ideas | **Yes** |

**Current codebase:** 5 strategies, no search capability.
**Target:** 6 strategies. LLM has tools for grounding enhancement and out-of-box thinking.

### Section 3.3.6: Meta-Review Agent

> *"Synthesizes insights from all reviews and scientific debates in tournament matches into a meta-review critique."*

**How the LLM does this (4 tasks):**

1. **Critique synthesis:** LLM reads all reviews + tournament results, identifies recurring issues
2. **Prompt feedback generation:** LLM writes guidance that gets appended to ALL other agents' prompts in the next iteration (the paper's key self-improvement mechanism)
3. **Research overview:** LLM searches for survey papers in the field, maps knowledge boundaries, suggests future directions
4. **Research contacts:** LLM identifies domain experts from the literature it has reviewed

**Current codebase:** Basic summary + prompt_feedback. No research overview, no contacts.
**Target:** Full 4-task meta-review matching the paper.

### Section 3.1 (cont.): Supervisor Agent

> *"The Supervisor agent manages the worker task queue, assigns specialized agents to these processes, and allocates computational resources."*

**How the LLM does this:**
1. LLM reads current state: how many hypotheses generated, how many reviewed, Elo distribution, tournament progress
2. LLM DECIDES what to do next: "We need more hypotheses" → schedule generation. "Too many unreviewed" → schedule reflection. "Elo scores stabilized" → stop.
3. LLM assigns weights to different agent tasks based on progress
4. This repeats until the LLM decides the system has converged

**Current codebase:** Fixed pipeline: generate → reflect → rank → evolve → meta_review × N iterations. No LLM decision-making about what to do next.
**Target:** LLM-driven supervisor that dynamically decides which agent to run. This is what the paper describes.

### Section 3.1 (cont.): Context Memory

> *"The co-scientist uses a persistent context memory to store and retrieve states of the agents and the system."*

**What goes in memory:**
- Supervisor statistics (written by Supervisor agent's LLM)
- Meta-review feedback (written by Meta-review agent's LLM) — this gets appended to ALL agent prompts
- Research overview (written by Meta-review agent's LLM)
- Agent search results and insights

**Current codebase:** JSON state store. Meta-review feedback only goes to Generation agent.
**Target:** Shared memory that ALL agents read from. Meta-review feedback appended to every agent's system prompt (the paper's exact mechanism for self-improvement).

### Section 3.5: Tool Use

> *"Web search and retrieval are primary tools. The co-scientist can also use domain-specific tools, open databases, and specialized AI models."*

| Tool | Paper's Tool | Our Implementation | Justification |
|------|-------------|-------------------|---------------|
| Web search | Google Search (via Gemini) | DuckDuckGo (free, no API key) + Gemini Google Search (when Gemini provider used) | DuckDuckGo for Claude. Gemini has native Google Search built in. |
| Academic search | Web search results | Semantic Scholar API + arXiv API + OpenAlex API | **Better than paper** — dedicated academic APIs return structured data with abstracts, citations, PDF links. Paper just uses Google. |
| PDF reading | Gemini reads PDFs natively | pdfplumber extracts text → feeds to LLM | Same capability. |
| Citation graph | Not described | Semantic Scholar recommended papers + influential citations | **Better than paper** — graph traversal finds related work beyond keyword matching. |
| Seed discovery | Not described | OpenAlex top-cited paper → graph expansion | **Better than paper** — finds the most important paper first, then expands. |

---

## Where We Match The Paper Exactly

| Component | Paper Section | Our Implementation |
|-----------|-------------|-------------------|
| Elo tournament with proximity-aware pairing | 3.3.3 | Already implemented, well tested |
| Multi-turn debate for top-25% hypotheses | 3.3.3 | Already implemented |
| Single-turn comparison for others | 3.3.3 | Already implemented |
| TF-IDF proximity graph | 3.3.4 | Already implemented |
| Elo K-factor=32, initial=1200 | 3.3.3 | Already implemented |
| Rank + recency weighting for pair selection | 3.3.3 | Already implemented (65/35 split) |
| Evolution creates new hypotheses (never modifies parents) | 3.3.5 | Already implemented |
| Meta-review feedback appended to agent prompts | 3.3.6 | Partially (only to Generation). Target: all agents |

## Where We Are Better Than The Paper

| Our Advantage | What the Paper Does | What We Do | Why It's Better |
|--------------|--------------------|-----------|--------------  |
| **Seed & Expand** | Keyword-based Google Search | Find top-cited paper (OpenAlex) → walk citation graph (Semantic Scholar) → get recommended papers | Finds papers that MATTER based on citation importance, not keyword overlap |
| **Multi-LLM** | Gemini 2.0 only | Claude (extended thinking, strong reasoning) + Gemini (native Google Search, fast) — user chooses per agent | Best of both worlds. Claude for deep reasoning, Gemini for fast search. |
| **Structured academic search** | Google Search returns web pages | Semantic Scholar returns structured data: title, abstract, authors, citation count, PDF link | Academic-quality results vs generic web results |
| **OpenAlex (250M+ works)** | Not used | Largest free academic database for seed discovery | More comprehensive paper discovery |
| **Full-text PDF reading** | Gemini reads PDFs natively in context | pdfplumber + LLM. Agents can read any open-access paper | Same capability, works with Claude |
| **Experiment execution** | Not in paper (paper focuses on hypothesis generation) | Lambda GPU execution, automated benchmarks, verdict engine | End-to-end: hypotheses → code → execution → verdict → paper |
| **Automated paper writing** | Not in paper | LaTeX generation + PDF compilation | Fully automated output |

---

## Multi-LLM: Why Both Claude AND Gemini

| Capability | Claude | Gemini |
|-----------|--------|--------|
| Extended thinking (deep reasoning) | Yes (Opus models) | No |
| Native Google Search | No | **Yes** (built into Gemini API) |
| Tool use (agent loops) | Yes (Anthropic tool_use) | Yes (google-genai function calling) |
| JSON structured output | Good (with schema hints) | Good (with response schema) |
| Context window | 200K tokens | 1M+ tokens (Gemini 2.0) |
| Cost for flash/fast model | ~$3/M tokens (Sonnet) | ~$0.10/M tokens (2.0 Flash) |

**Architecture:** `LLMProvider` abstract class. `ClaudeProvider` and `GeminiProvider` both implement it. Every agent takes an `LLMProvider` — it doesn't know or care which LLM is underneath.

**User configures per-agent:** Generation might use Claude (deep reasoning), while Meta-review might use Gemini Flash (fast, cheap, has Google Search). Or all Claude. Or all Gemini. User's choice.

**Gemini's killer feature:** Native Google Search grounding. When Gemini generates text with search grounding enabled, it automatically searches Google and grounds its response in real results. This is exactly what the paper uses. We're adding this back.

---

## Complete System Flow (What Actually Happens)

```
1. SCIENTIST inputs research goal: "Explore novel mechanisms of gene transfer in bacteria"
   ↓
2. LLM PARSES goal → research plan configuration
   (preferences, constraints, evaluation criteria)
   ↓
3. INGEST: Seed & Expand fills initial paper corpus (automated, no LLM)
   a. OpenAlex: find top-cited paper on "bacterial gene transfer" → Seed
   b. Semantic Scholar: get 50 recommended papers + 20 influential citations of Seed
   c. arXiv: get 50 latest preprints on the topic
   d. Existing sources: Semantic Scholar keyword, OpenReview, PMLR, CVF
   e. Result: ~100-150 high-quality papers (titles, abstracts, PDF links)
   ↓
4. GAP MINING: LLM reads paper abstracts + searches for survey papers
   → identifies 8 unresolved research gaps
   ↓
5. SUPERVISOR LOOP (LLM decides dynamically what to do):

   Iteration 1:
   ├── Supervisor LLM: "We have 0 hypotheses. Need generation."
   │   → Schedules: 5× Generation (modes: 2 lit exploration, 1 debate, 1 assumption, 1 expansion)
   │
   ├── Generation Agent (LLM + tools):
   │   LLM receives initial corpus of 150 papers as context
   │   Mode 1 (Lit Exploration): LLM ALSO searches "bacterial gene transfer mechanisms 2024"
   │   → reads 3 additional papers beyond the corpus → writes 2 novel hypotheses
   │   Mode 2 (Debate): LLM proposes hypothesis → argues against it → defends → refines
   │   Mode 3 (Assumptions): LLM identifies "if capsid proteins bind X, then Y" chains
   │   Mode 4 (Expansion): LLM reads meta-review, searches adjacent fields
   │   → Total: 5 new hypotheses
   │
   ├── Supervisor LLM: "5 unreviewed hypotheses. Need reflection."
   │   → Schedules: 5× Reflection
   │
   ├── Reflection Agent (LLM + tools), for each hypothesis:
   │   Pass 1: LLM quick-screens. "Plausible? Novel? Safe?"
   │   Pass 2: LLM searches "has this been proposed before?" → checks novelty against real literature
   │   Pass 3: LLM decomposes into sub-assumptions, searches evidence for each
   │   Pass 4: LLM searches for experimental observations this should explain
   │   Pass 5: LLM simulates the experiment step-by-step
   │   Pass 6: LLM gives final assessment considering everything
   │   → 5 ReviewBundles (each with 6 detailed review passes)
   │
   ├── Supervisor LLM: "5 reviewed hypotheses. Need ranking."
   │   → Schedules: 18 tournament matches
   │
   ├── Ranking Agent (LLM):
   │   For each match: LLM reads hypothesis A vs B, judges which is better
   │   Top hypotheses get 3-round debate. Others get 1-round.
   │   → Elo scores updated
   │
   ├── Supervisor LLM: "Tournament complete. Evolve top hypotheses."
   │   → Schedules: 4× Evolution (from top 20%)
   │
   ├── Evolution Agent (LLM + tools):
   │   Strategy 1: LLM searches for papers to strengthen hypothesis → writes improved child
   │   Strategy 2: LLM fixes feasibility issues identified in review
   │   Strategy 3: LLM combines two top hypotheses
   │   Strategy 4: LLM generates divergent out-of-box idea
   │   → 4 child hypotheses added to pool
   │
   ├── Meta-review Agent (LLM + tools):
   │   LLM reads all reviews + tournament results
   │   → writes critique + prompt_feedback + research_overview
   │   → writes to Context Memory (all agents see this next iteration)
   │
   Iteration 2-N: (Supervisor decides dynamically based on progress)
   │   Same agents, but now informed by meta-review feedback
   │   LLM improves with each iteration because it reads what went wrong
   │
   └── Supervisor LLM: "Elo scores stabilized. Top hypotheses are high quality. STOP."

6. CODE & EXECUTE: LLM generates experiment code → run on Lambda GPU
7. ANALYZE: LLM judges results → SUPPORTED/REFUTED/INCONCLUSIVE
8. WRITE PAPER: LLM generates LaTeX → compile PDF
9. DONE: Research overview + top hypotheses + paper delivered to scientist
```

---

## Implementation Phases

### Phase 1: LLM Provider Layer
**Files:** `llm/providers.py` (new), `llm/client.py` (modify), `config/settings.py` (modify)
- `LLMProvider` abstract class with `text()`, `json()`, `judge_pair()` — all with optional `tools` param
- `ClaudeProvider`: wraps existing ClaudeClient + adds Anthropic tool_use agentic loop
- `GeminiProvider`: google-genai SDK + native Google Search grounding + function calling
- Both support: plain text, structured JSON, tool use loops, conversation history

### Phase 2: Tools
**Files:** `tools/web_search.py`, `tools/academic_search.py`, `tools/pdf_reader.py`, `tools/gemini_search.py`, `tools/graph_expander.py`, `tools/registry.py` (all new)
- Each tool has: name, description, input schema, execute() method
- ToolRegistry formats tools for the appropriate LLM provider (Anthropic format vs Gemini format)
- Tools return text that gets injected into the LLM conversation

### Phase 3: Memory + Models
**Files:** `memory/context_memory.py` (new), `models/core.py` (modify), `research/openalex.py` (new)
- ContextMemory: read/write shared state, `get_agent_context()` prepends meta-review feedback
- New model fields: PaperSource.OPENALEX, PaperRecord.full_text, Hypothesis.generation_mode

### Phase 4: Agent Rewrites (most impactful)
**Files:** All agents in `agents/` (modify), `agents/supervisor.py` (new)
- Every agent constructor: `__init__(self, llm: LLMProvider, tools: ToolRegistry, memory: ContextMemory)`
- Generation: 4 modes, each is an LLM conversation with tools
- Reflection: 6 sequential LLM calls, passes 2-4 with tools
- Evolution: 6 strategies, 3 with tools
- Meta-review: 4 tasks including research overview (with tools)
- Supervisor: LLM-driven task scheduling loop

### Phase 5: Pipeline
**Files:** `orchestration/graph.py` (modify), `orchestration/pipeline.py` (modify), `research/ingestion.py` (modify)
- Replace fixed iteration loop with Supervisor-driven loop
- Seed & Expand in ingestion node
- Initialize providers + tools + memory at start

### Phase 6: Dependencies + Config
**Files:** `requirements.txt`, `.env.example`
- google-genai, duckduckgo-search, pdfplumber, semanticscholar, feedparser

---

## New Dependencies

| Package | Why | Cost |
|---------|-----|------|
| `google-genai` | Gemini LLM provider + native Google Search | Free tier available |
| `duckduckgo-search` | Web search for Claude (no API key needed) | Free |
| `pdfplumber` | Read paper PDFs (MIT license) | Free |
| `semanticscholar` | Citation graph traversal | Free (optional API key for rate limits) |
| `feedparser` | Parse arXiv Atom feeds | Free |
