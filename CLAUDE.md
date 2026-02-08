# Co-Scientist: AI Research Agent System

## What This Is

An AI co-scientist where **LLMs (Claude and/or Gemini) do ALL the intellectual work**: searching literature, generating hypotheses, debating ideas, reviewing for correctness, ranking by quality, evolving better ideas, and synthesizing research overviews. Inspired by Google's paper (arXiv:2502.18864v1) but with improvements.

Each "agent" is an LLM given a specialized system prompt + tools (web search, academic search, PDF reader). The LLM decides what to search, what to read, and what to write.

## Tech Stack

- **Backend:** Python, FastAPI, LangGraph, Pydantic
- **Frontend:** React, Vite, Tailwind CSS
- **LLMs:** Anthropic Claude (tool_use) + Google Gemini (native Google Search)
- **GPU:** Lambda Labs A100 (attach-only, SSH execution)
- **Ranking:** Microsoft TrueSkill (replaces Elo)
- **Paper sources:** arXiv, Semantic Scholar, OpenAlex, OpenReview, PMLR, CVF, DuckDuckGo

## Directory Structure

```
src/co_scientist/
├── llm/
│   ├── client.py              # Legacy ClaudeClient (still used by CodingAgent, VerdictEngine)
│   └── providers.py           # LLMProvider ABC + ClaudeProvider + GeminiProvider
├── tools/
│   ├── web_search.py          # DuckDuckGo (free, no API key)
│   ├── academic_search.py     # Semantic Scholar + arXiv + OpenAlex unified search
│   ├── pdf_reader.py          # Download + extract PDF text (pdfplumber)
│   ├── gemini_search.py       # Gemini 2.0 Flash with native Google Search
│   ├── graph_expander.py      # Seed & Expand: citation graph traversal
│   └── registry.py            # Assigns tools to agents by role
├── memory/
│   └── context_memory.py      # Shared memory: meta-review feedback → all agent prompts
├── agents/
│   ├── generation.py          # 4 modes: lit_exploration, debate, assumptions, expansion
│   ├── reflection.py          # 6 sequential passes, passes 2-4 with search tools
│   ├── ranking.py             # TrueSkill tournament + smart matchmaking + draw support
│   ├── proximity.py           # TF-IDF cosine similarity graph
│   ├── evolution.py           # 6 strategies: grounding, feasibility, combo, simplify, etc.
│   ├── meta_review.py         # 4 tasks: critique, feedback, overview, contacts
│   ├── supervisor.py          # LLM-driven dynamic orchestration (replaces fixed pipeline)
│   ├── coding.py              # Experiment code generation
│   ├── lab_manager.py         # Lambda GPU execution via SSH
│   └── paper_writer.py        # LaTeX paper assembly
├── models/
│   └── core.py                # All Pydantic models (see Data Models below)
├── config/
│   └── settings.py            # All env-var settings (see Configuration below)
├── orchestration/
│   ├── graph.py               # LangGraph state machine + PipelineNodes
│   ├── pipeline.py            # Entry point: creates run_id, invokes graph
│   └── state_store.py         # JSON state persistence
├── research/
│   ├── ingestion.py           # 6-source paper scraper
│   ├── gap_mining.py          # LLM identifies research gaps
│   └── openalex.py            # OpenAlex API client
├── analysis/
│   └── verdicts.py            # SUPPORTED/REFUTED/INCONCLUSIVE verdict engine
├── publishing/
│   └── latex_builder.py       # Jinja2 LaTeX template rendering
├── infra/
│   ├── lambda_api.py          # Lambda Labs API client
│   ├── ssh_executor.py        # Paramiko SSH + SFTP
│   └── cleanup.py             # Instance cleanup
├── api/
│   └── server.py              # FastAPI REST + WebSocket
└── cli/
    └── main.py                # Typer CLI
```

## Pipeline Flow

```
User Goal → [ingest] → [mine_gaps] → [supervisor_loop] → [code_and_execute] → [analyze] → [write_paper] → [compile_pdf] → Done

Where supervisor_loop internally runs:
  Supervisor LLM decides → Generation → Reflection → Proximity → Ranking → Evolution → Meta-review → repeat until converged
```

## Data Models (src/co_scientist/models/core.py)

### Hypothesis
The central object. Created by Generation/Evolution, reviewed by Reflection, ranked by Ranking.

```python
class Hypothesis(BaseModel):
    id: str                              # UUID4
    title: str
    description: str
    rationale: str
    proposal: str                        # Experimental design
    parent_id: Optional[str]             # Evolution lineage
    created_iteration: int
    citations: List[str]
    evidence: List[EvidenceItem]         # [{claim, source_id, source_url, confidence}]
    search_context: List[str]            # What the agent searched for
    generation_mode: str                 # literature_exploration|simulated_debate|assumption_identification|research_expansion|grounding_enhancement|...
    critique: str                        # Set by Reflection
    novelty_score: float                 # 0-1, set by Generation LLM
    testability_score: float             # 0-1
    feasibility_score: float             # 0-1
    elo_score: float = 1200.0            # Legacy Elo (backwards compat)
    trueskill_mu: float = 25.0           # TrueSkill quality estimate (primary)
    trueskill_sigma: float = 8.333       # TrueSkill uncertainty
    matches_played: int = 0
    status: HypothesisStatus             # PENDING → REVIEWED → RUNNING → COMPLETED → FAILED
```

### PaperRecord
```python
class PaperRecord(BaseModel):
    id: str
    title: str
    abstract: str
    authors: List[str]
    venue: Optional[str]
    published_date: Optional[str]
    url: Optional[str]
    full_text: Optional[str]             # Extracted PDF text
    citation_count: Optional[int]        # From OpenAlex/S2
    pdf_url: Optional[str]
    source: PaperSource                  # ARXIV|SEMANTIC_SCHOLAR|OPENALEX|OPENREVIEW|CVF|PMLR|WEB|OTHER
```

### ReviewBundle (6 passes)
```python
class ReviewBundle(BaseModel):
    hypothesis_id: str
    initial_review: ReviewPass           # Pass 1: quick screen (no tools)
    full_review: ReviewPass              # Pass 2: literature search (WITH tools)
    deep_verification: ReviewPass        # Pass 3: decompose assumptions (WITH tools)
    observation_review: ReviewPass       # Pass 4: check observations (WITH tools)
    simulation_review: ReviewPass        # Pass 5: thought experiment (no tools)
    recurrent_review: ReviewPass         # Pass 6: final assessment (no tools)

class ReviewPass(BaseModel):
    verdict: str                         # ACCEPT|REJECT|CONDITIONAL
    summary: str
    issues: List[str]
    strengths: List[str]
    risk_flags: List[str]
    confidence: float                    # 0-1
```

### TournamentMatch
```python
class TournamentMatch(BaseModel):
    hypothesis_a: str                    # Hypothesis ID
    hypothesis_b: str
    debate_depth: str                    # single-turn|multi-turn
    rationale: str
    winner: str                          # Hypothesis ID or "DRAW"
    is_draw: bool
    judge_confidence: float
    vote_breakdown: Dict[str, float]     # {"A": 0.6, "B": 0.3, "DRAW": 0.1}
    elo_delta_a: float
    elo_delta_b: float
    mu_delta_a: float                    # TrueSkill μ change
    mu_delta_b: float
    sigma_a_after: float                 # TrueSkill σ after match
    sigma_b_after: float
```

### MetaReview
```python
class MetaReview(BaseModel):
    summary: str                         # Task 1: recurring issues critique
    recurring_issues: List[str]
    prompt_feedback: str                 # Task 2: appended to ALL agent prompts next iteration
    research_overview: str               # Task 3: maps knowledge boundaries (with search)
    research_contacts: List[str]         # Task 4: domain expert names
```

### ResearchState (root state)
```python
class ResearchState(BaseModel):
    goal: str
    constraints: Dict[str, Any]
    papers: List[PaperRecord]            # From ingestion
    gaps: List[GapItem]                  # From gap mining
    hypotheses: List[Hypothesis]         # Accumulated across iterations
    reviews: List[ReviewBundle]          # One per reviewed hypothesis
    matches: List[TournamentMatch]       # Tournament history
    experiment_plans: List[ExperimentPlan]
    runs: List[ExperimentRun]
    verdicts: List[HypothesisVerdict]
    meta_review: Optional[MetaReview]
    supervisor_stats: Dict[str, Any]
    iteration: int
```

## Data Flow Between Stages

### Stage 1: Ingest
```
Input:  goal (str)
Output: state.papers (List[PaperRecord], ~100 papers)

Sources:
  Seed & Expand: OpenAlex seed → S2 recommendations + citations → arXiv recent
  Keyword: arXiv + Semantic Scholar + OpenReview + PMLR + CVF + OpenAlex
  Dedup by normalized title
```

### Stage 2: Mine Gaps
```
Input:  goal (str), state.papers (first 80, abstract[:500])
Output: state.gaps (List[GapItem], up to 8)
Side:   literature_review.md, gap_report.md
```

### Stage 3: Supervisor Loop (iterative)
The supervisor LLM dynamically schedules these sub-stages:

#### 3a: Generation
```
Input:  goal, gaps, papers, count, iteration, meta_feedback, existing_titles, constraints, mode
Output: List[Hypothesis] → appended to state.hypotheses
Tools:  web_search, academic_search, read_paper_pdf
Memory: Reads meta_review_feedback + research_overview from ContextMemory
```

#### 3b: Reflection
```
Input:  hypothesis (single), papers, constraints, state (for tournament history)
Output: ReviewBundle → appended to state.reviews
        hypothesis.status set to REVIEWED
        hypothesis.critique updated
Tools:  web_search, academic_search, read_paper_pdf (passes 2-4 only)
Memory: Reads agent context from ContextMemory
```

#### 3c: Proximity
```
Input:  List[Hypothesis]
Output: ProximityResult (similarity matrix + nearest neighbors)
        Not persisted — used immediately by Ranking
```

#### 3d: Ranking
```
Input:  List[Hypothesis], ProximityResult, num_matches
Output: List[TournamentMatch] → appended to state.matches
        Hypotheses updated in-place: trueskill_mu, trueskill_sigma, elo_score, matches_played

Match selection: 50% quality (closest μ) + 30% proximity + 20% uncertainty (highest σ)
Judging: LLM judge_pair() → winner A/B/DRAW
Rating: TrueSkill env.rate() updates μ and σ
Leaderboard: conservative = μ - 3σ (penalizes uncertainty)
```

#### 3e: Evolution
```
Input:  List[Hypothesis] (top 20% by Elo), List[ReviewBundle], iteration, constraints
Output: List[Hypothesis] (children) → appended to state.hypotheses
        Each child has parent_id set, generation_mode = strategy name
Tools:  web_search, academic_search, read_paper_pdf (strategies 0, 1, 5)
```

#### 3f: Meta-review
```
Input:  state.hypotheses (top 10 by Elo), state.reviews (last 20), state.matches (last 30), constraints
Output: MetaReview → state.meta_review

Side effects:
  ContextMemory["meta_review_feedback"] = prompt_feedback  (read by ALL agents next iteration)
  ContextMemory["research_overview"] = research_overview    (read by Generation expansion mode)
```

### Stage 4: Code & Execute
```
Input:  top-k hypotheses by Elo, constraints
Output: state.experiment_plans, state.runs
        Creates experiment.py + requirements.txt + run_benchmarks.py per hypothesis
        Uploads to Lambda GPU via SFTP, runs via SSH
```

### Stage 5: Analyze
```
Input:  top-k hypotheses, state.runs
Output: state.verdicts (SUPPORTED|REFUTED|INCONCLUSIVE with confidence)
Side:   analysis_report.md
```

### Stage 6: Write Paper
```
Input:  goal, papers, top-k hypotheses, verdicts, constraints
Output: paper/main.tex (via Jinja2 template)
Side:   compile_report.json, paper_metrics.json
```

### Stage 7: Compile PDF
```
Input:  paper/main.tex
Output: paper/main.pdf (pdflatex on Lambda)
```

## Shared Memory (ContextMemory)

All agents read from shared memory at the start of their execution. The meta-review agent writes to it after each iteration.

```
Keys stored:
  "meta_review_feedback" → str    # Appended to ALL agent system prompts
  "research_overview"    → str    # Maps knowledge boundaries
  "supervisor_stats"     → dict   # {hypotheses_generated, reviewed, unreviewed, matches, top_elo, avg_elo, iteration}

Access: memory.get_agent_context("generation") returns formatted string:
  === Context Memory (agent: generation) ===
  ## Meta-Review Feedback (apply to your work)
  {feedback}
  ## Research Overview
  {overview}
  ## System Statistics
  - Hypotheses generated: N
  ...

Persistence: run_dir/context_memory.json
```

## LLM Provider Interface

Every agent takes an `LLMProvider` that abstracts Claude vs Gemini:

```python
class LLMProvider(ABC):
    def text(self, system, prompt, tools=None, max_tool_rounds=6) -> str
    def json(self, system, prompt, schema_hint=None, tools=None) -> dict
    def judge_pair(self, hypothesis_a, hypothesis_b, debate_depth) -> dict
```

When `tools` are passed, the provider runs an agentic loop:
1. Send prompt + tool definitions to LLM
2. LLM calls tools (web_search, academic_search, read_paper_pdf)
3. Provider executes tool, sends results back
4. Repeat until LLM says "end_turn" (max 6 rounds)

## Tool Assignment by Agent

| Agent | web_search | academic_search | read_paper_pdf |
|-------|-----------|----------------|---------------|
| Generation | Yes | Yes | Yes |
| Reflection (passes 2-4) | Yes | Yes | Yes |
| Evolution (grounding, out-of-box) | Yes | Yes | Yes |
| Meta-review | Yes | Yes | No |
| Ranking | No | No | No |
| Proximity | No | No | No |

## Configuration (.env)

```bash
# Required
ANTHROPIC_API_KEY=sk-ant-...

# Optional (for Gemini support)
GEMINI_API_KEY=...
LLM_PROVIDER=claude              # claude|gemini|both
GEMINI_MODEL=gemini-2.0-flash

# Per-agent LLM (when LLM_PROVIDER=both)
GENERATION_LLM=claude
REFLECTION_LLM=claude
RANKING_LLM=claude

# Search
SEARCH_ENABLED=true
SEED_EXPAND_ENABLED=true

# Pipeline
MAX_ITERATIONS=3
TOP_K_HYPOTHESES=5
TOURNAMENT_MATCHES=18

# Lambda GPU
LAMBDA_API_KEY=...
LAMBDA_SSH_KEY_PATH=/path/to/key
```

## API Endpoints

```
POST   /api/run              Start research (body: {goal, options})
GET    /api/run/{id}          Get status
GET    /api/run/{id}/logs     Get saved logs
GET    /api/runs              List all runs
GET    /api/paper/{id}        Download PDF
DELETE /api/run/{id}          Cancel run
WS     /ws/logs/{id}          Real-time log stream
```

## Key Design Decisions

1. **TrueSkill over Elo** — tracks uncertainty (σ), supports draws, faster convergence
2. **6 sequential reflection passes** — each builds on prior, passes 2-4 actively search
3. **4 generation modes** — lit exploration, debate (self-play), assumption chains, expansion
4. **Seed & Expand** — citation graph > keyword search. Finds papers that matter.
5. **Multi-LLM** — Claude for deep reasoning, Gemini for Google Search. Per-agent config.
6. **Supervisor agent** — LLM decides what to do next (not a fixed pipeline)
7. **Context memory** — meta-review feedback flows to ALL agents via shared memory

## Dependencies

```
anthropic, google-genai, langgraph, pydantic, pydantic-settings,
fastapi, uvicorn, requests, paramiko, trueskill, duckduckgo-search/ddgs,
pdfplumber, semanticscholar, feedparser, scikit-learn, jinja2, numpy
```
