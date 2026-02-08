# Co-Scientist: AI Research Agent System

## What This Is

An AI co-scientist where **LLMs (Claude, Gemini, and/or OpenAI) do ALL the intellectual work**: searching literature, generating hypotheses, debating ideas, reviewing for correctness, ranking by quality, evolving better ideas, running experiments, analyzing results with real statistics, and writing publication-ready papers. Inspired by Google's paper (arXiv:2502.18864v1) but with significant improvements.

Each "agent" is an LLM given a specialized system prompt + tools (web search, academic search, PDF reader). The LLM decides what to search, what to read, and what to write.

**What makes this different from the Google paper:**
- TrueSkill (from Halo 2) replaces Elo for hypothesis ranking with draw support and smart matchmaking
- Novelty Gap Scoring (Devil's Advocate) prevents TrueSkill bias toward "safe" ideas
- Negative Knowledge extraction: reflection agents search for failed approaches and store known_failures
- Cross-Pollination: supervisor abstracts problem structure and searches unrelated fields for bridging hypotheses
- Expert-in-the-Loop: 3 API endpoints for feedback, hypothesis injection, and goal refinement mid-run
- Research Plan Configuration: supervisor LLM parses goal into structured domain/criteria/constraints/anti-goals
- Smart Evolution: strategy selected by weakness analysis from reviews, not round-robin
- Experiment Designer (PI Agent): produces 10-section research protocol documents, domain-adaptive
- Review Committee: 3-model parallel review board (Safety/Logic/Clarity) with veto logic
- Thompson Sampling (from ad optimization) for adaptive experiment scheduling
- Adversarial verdict tribunal instead of single-call analysis
- Cascading verification protocol (inspired by clinical trial phases)
- Conformal prediction for distribution-free coverage guarantees
- Multi-pass paper writing with TrueSkill-ranked section selection
- 30+ world-class prompts with CoT, expert personas, rubrics, and anti-hallucination guards

## Tech Stack

- **Backend:** Python, FastAPI, LangGraph, Pydantic
- **Frontend:** React, Vite, Tailwind CSS
- **LLMs:** Anthropic Claude (tool_use) + Google Gemini (native Google Search) + OpenAI GPT-4o (function calling)
- **GPU:** Lambda Labs (attach-only, SSH execution)
- **Hypothesis Ranking:** Microsoft TrueSkill (replaces Elo) + Novelty Gap Scoring
- **Experiment Scheduling:** Thompson Sampling (multi-armed bandit)
- **Statistics:** scipy, conformal prediction, bootstrap CI
- **Visualization:** matplotlib, seaborn (publication-quality figures)
- **Paper sources:** arXiv, Semantic Scholar, OpenAlex, OpenReview, PMLR, CVF, DuckDuckGo

## Directory Structure

```
src/co_scientist/
├── llm/
│   ├── client.py              # Legacy ClaudeClient (still used by some agents)
│   └── providers.py           # LLMProvider ABC + ClaudeProvider + GeminiProvider + OpenAIProvider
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
│   ├── reflection.py          # 6 sequential passes, passes 2-4 with search tools + negative knowledge
│   ├── ranking.py             # TrueSkill tournament + smart matchmaking + draw support + richer debate context
│   ├── proximity.py           # TF-IDF cosine similarity graph
│   ├── novelty.py             # Devil's Advocate: novelty gap scoring + composite quality-novelty blend
│   ├── evolution.py           # 6 strategies: grounding, feasibility, combo, simplify, etc. + smart selection
│   ├── meta_review.py         # 4 tasks: critique, feedback, overview, contacts
│   ├── supervisor.py          # LLM-driven dynamic orchestration + research plan parsing + expert-in-the-loop + cross-pollination
│   ├── experiment_designer.py # PI Agent: 10-section research protocols + ExperimentDesignerAgent (structured designs)
│   ├── review_committee.py    # 3-model parallel review board: Safety (Gemini) + Logic (OpenAI/Claude) + Clarity (Claude)
│   ├── coding.py              # Agentic code gen with tool access + self-debugging loop
│   ├── lab_manager.py         # Adaptive execution: pilot → debug → scale-up
│   ├── verdict_tribunal.py    # Adversarial verdict: prosecution vs defense vs judge panel
│   ├── visualization.py       # Auto-generates publication-quality figures from results
│   ├── paper_writer.py        # Multi-pass writing with simulated peer review
│   └── reproducibility.py     # Generates complete reproducibility packages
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
│   ├── verdicts.py            # Legacy single-call verdict engine (backwards compat)
│   ├── statistics.py          # Real statistical tests: t-test, Wilcoxon, bootstrap, conformal
│   └── scheduler.py           # Thompson Sampling experiment scheduler
├── publishing/
│   ├── latex_builder.py       # Jinja2 LaTeX template rendering
│   ├── bib_manager.py         # BibTeX generation + \cite{} management
│   └── figure_builder.py      # matplotlib/seaborn figure generation for papers
├── infra/
│   ├── lambda_api.py          # Lambda Labs API client
│   ├── ssh_executor.py        # Paramiko SSH + SFTP
│   └── cleanup.py             # Instance cleanup
├── api/
│   └── server.py              # FastAPI REST + WebSocket + expert-in-the-loop endpoints
└── cli/
    └── main.py                # Typer CLI
```

## Pipeline Flow

```
User Goal
  → [ingest]                    # Seed & Expand + keyword search
  → [mine_gaps]                 # LLM identifies research gaps
  → [supervisor_loop]           # LLM-driven iterative refinement with:
  │                             #   - Research plan parsing (goal → domain/criteria/constraints/anti-goals)
  │                             #   - Expert-in-the-loop polling (feedback, hypothesis injection, goal refinement)
  │                             #   - Novelty gap scoring (Devil's Advocate composite scores)
  │                             #   - Cross-pollination (structural abstraction → adjacent field search)
  │                             #   - Smart evolution (strategy by weakness analysis)
  │                             #   - Negative knowledge (reflection searches for failed approaches)
  ─────────────────────────────── POST-SUPERVISOR PIPELINE ───────────────────────────────
  → [experiment_design]         # PI Agent drafts 10-section protocol + Review Committee gates (max 2 revisions)
  → [adaptive_execute]          # Thompson Sampling scheduling + pilot → debug → scale
  → [statistical_analysis]      # Real statistics, conformal prediction, cross-hypothesis meta-analysis
  → [verdict_tribunal]          # Adversarial prosecution/defense/judge panel
  → [visualization]             # Auto-generated publication-quality figures
  → [multi_pass_paper]          # Outline → draft → peer review → revise → polish
  → [reproducibility_package]   # Docker + scripts + expected results
  → [compile_pdf]
  → Done
```

---

## Signature Innovations (the "sexy" stuff)

### 1. TrueSkill Tournament with Smart Matchmaking

**Replaces Elo.** TrueSkill (from Halo 2) models each hypothesis as a Gaussian (mu, sigma):
- mu (quality estimate): higher = better hypothesis
- sigma (uncertainty): lower = more confident in the rating
- **Draw support:** scientific debates often end in "both are valid" -- TrueSkill handles this natively
- **Conservative ranking:** mu - 3*sigma penalizes uncertainty, so untested hypotheses don't float to the top
- **Smart matchmaking:** picks the most informative pair to debate next (high sigma, similar mu)

The TournamentMatch model records TrueSkill deltas (mu_delta_a, mu_delta_b, sigma_a_after, sigma_b_after) alongside legacy Elo deltas for backwards compatibility.

**Richer debate context:** `judge_pair()` now sends critique, evidence items, known_failures, TrueSkill ratings, and novelty_distance to the judge -- not just title and description.

```python
@staticmethod
def _format_hypothesis_for_debate(h: Hypothesis, round_info: str) -> str:
    """Build rich context for tournament debates."""
    parts = [
        round_info,
        f"Title: {h.title}",
        f"Description: {h.description}",
        f"Proposal: {h.proposal}",
        f"Scores: novelty={h.novelty_score:.2f}, testability={h.testability_score:.2f}, feasibility={h.feasibility_score:.2f}",
        f"TrueSkill: mu={h.trueskill_mu:.1f}, sigma={h.trueskill_sigma:.2f}",
        f"Novelty distance: {h.novelty_distance:.2f}",
    ]
    if h.critique:
        parts.append(f"Critique: {h.critique[:300]}")
    if h.evidence:
        evidence_lines = [f"  - {e.claim} (confidence: {e.confidence:.2f})" for e in h.evidence[:3]]
        parts.append("Evidence:\n" + "\n".join(evidence_lines))
    if h.known_failures:
        parts.append("Known failures: " + "; ".join(h.known_failures[:3]))
    return "\n".join(parts)
```

### 2. Novelty Gap Scoring (Devil's Advocate)

**The problem:** TrueSkill naturally converges on "safe" ideas that are easy to defend in debates. Genuinely novel hypotheses (high risk, high reward) get penalized because they lack the evidence base of incremental work.

**The solution:** A composite score that blends quality with novelty:

```
composite = alpha * normalized_trueskill + (1 - alpha) * novelty_distance
```

- `novelty_distance` = 1 - max_cosine_similarity_to_any_seed_paper (TF-IDF). Range: 0 (identical to existing work) to 1 (completely novel).
- `alpha` is configurable (0.3 = breakthrough-seeking, 0.6 = balanced default, 0.8 = conservative/incremental)
- **alpha decays over iterations** toward a floor (default 0.4), so early iterations favor quality (build a solid base) and later iterations favor novelty (push boundaries)

```python
def compute_composite_scores(hypotheses, alpha=0.6, iteration=0, max_iterations=3, alpha_floor=0.4):
    effective_alpha = alpha - (alpha - alpha_floor) * (iteration / max_iterations)
    for h in hypotheses:
        normalized_ts = normalize(conservative_score(h.trueskill_mu, h.trueskill_sigma))
        h.composite_score = effective_alpha * normalized_ts + (1 - effective_alpha) * h.novelty_distance
```

### 3. Negative Knowledge Extraction

**The problem:** LLMs repeatedly propose ideas that have already been tried and failed. The system has no memory of what does NOT work.

**The solution:** Reflection Pass 2 (Full Review with search tools) now explicitly searches for failed approaches:
- Searches academic literature for papers that tried similar approaches and failed
- Stores discovered failures in `hypothesis.known_failures` (a list of strings)
- Known failures propagate to: evolution (avoid repeating), experiment design (discuss in limitations), ranking (richer debate context)

### 4. Cross-Pollination (The Stranger)

**The problem:** All hypotheses come from the same field. The system never discovers that a technique from computational biology could solve a computer vision problem.

**The solution:** The supervisor runs cross-pollination after iteration 0:
1. LLM abstracts the research problem into a domain-agnostic form (e.g., "optimizing 3D reconstruction from sparse 2D observations" becomes "inferring high-dimensional structure from low-dimensional projections")
2. LLM identifies 3 unrelated scientific fields that solve analogous structural problems
3. Generation agent runs in `research_expansion` mode with the cross-pollination context, producing bridging hypotheses

Controlled via `CROSS_POLLINATION_ENABLED` setting (default: true).

### 5. Expert-in-the-Loop

Three API endpoints let the scientist interact with the running pipeline:

| Endpoint | What it does |
|----------|-------------|
| `POST /api/run/{id}/feedback` | Inject feedback text. Appended to meta-review feedback so ALL agents see it next iteration. |
| `POST /api/run/{id}/hypothesis` | Inject a scientist's own hypothesis. Added to the pool and participates in ranking/reflection/evolution. |
| `POST /api/run/{id}/refine-goal` | Replace the research goal mid-run. All subsequent agent calls work toward the updated direction. |

The supervisor polls for pending expert input at the start of each iteration via `get_pending_expert_input(run_id)`.

### 6. Research Plan Configuration

**From the paper (Section 3.2):** The system parses the research goal into a structured plan.

The supervisor LLM acts as a "Chief Research Architect" and parses the goal into:
- `domain`: Primary research domain (e.g., 'molecular_biology', 'computer_vision')
- `evaluation_criteria`: Domain-specific criteria for evaluating hypotheses
- `constraints`: Hard constraints (explicit from user + inferred from domain)
- `preferences`: Soft preferences (methodology style, risk tolerance)
- `key_terms`: Technical terms for search queries
- `success_criteria`: What constitutes success, with domain-appropriate metrics
- `anti_goals`: What to explicitly AVOID (common pitfalls in this domain)

Stored in context memory so all agents can access it.

### 7. Smart Evolution (Weakness-Driven Strategy Selection)

**Before:** Strategies were assigned round-robin (grounding, feasibility, inspiration, ...).

**Now:** The evolution agent analyzes each parent hypothesis's review to identify its primary weakness, then selects the strategy that addresses it:

```python
def _select_strategy(self, parent, review):
    issues = review.full_review.issues + review.deep_verification.issues
    if "evidence" in issues: return "grounding_enhancement"
    if "feasib" in issues:   return "feasibility_improvement"
    if "novelty" in issues:  return "out_of_box"
    if "complex" in issues:  return "simplification"
    if "narrow" in issues:   return "combination"
    return "inspiration"  # default creative exploration
```

### 8. Experiment Designer (PI Agent) + Review Committee

**PI Agent:** Produces a comprehensive 10-section research protocol document in Markdown:
1. Abstract
2. Introduction
3. Related Work (citing papers from the corpus)
4. Methods (domain-adaptive: biology/CS-ML/social science)
5. Experimental Design (step-by-step protocol, controls, statistical analysis plan)
6. Expected Results (what supports/refutes/is inconclusive)
7. Limitations (including known failures from negative knowledge)
8. Discussion
9. Future Work
10. References

**Domain-adaptive:** detects biology vs CS/ML vs social science and adapts:
- Biology: reagents with CAS numbers, equipment, biological assets, "Vortex for 10s at 2000rpm" not "Mix well"
- CS/ML: exact hyperparameters, seeds, epochs, batch sizes, architecture details
- Social Science: survey design, sampling strategy, IRB considerations

**Review Committee:** 3-model parallel review board that gates the protocol:

| Reviewer | Model | Focus |
|----------|-------|-------|
| Safety Officer | Gemini (with Google Search) | Dangerous materials, data privacy, ethical concerns |
| Logician | OpenAI (falls back to Claude) | Experimental logic, controls, statistical plan, confounds |
| Clarity Critic | Claude | Vague or underspecified steps (reads as a "tired junior researcher") |

**Veto logic:** if ANY reviewer returns FAIL, the protocol is REJECTED. Max 2 revision rounds. Graceful degradation: works with 2/3 or 1/3 models available.

### 9. Thompson Sampling for Experiment Scheduling

TrueSkill solved "which hypothesis is best?" Thompson Sampling solves **"which hypothesis should get the next GPU-hour?"**

Each hypothesis is a slot machine arm with unknown reward, modeled as Beta(alpha, beta):
- alpha = prior successes (reflection score, novelty, evidence strength)
- beta = prior failures (critique severity, feasibility issues)

Each scheduling round: sample from each arm's posterior, pick the highest, run the experiment, update based on result. Mathematically optimal explore/exploit.

### 10. Cascading Verification Protocol

Drug development has Phase I/II/III/IV trials. We do the same:

```
Phase I  -- SANITY CHECK (2 min, synthetic data, 1 seed)
Phase II -- SIGNAL DETECTION (10 min, real data subset, 1 seed)
Phase III -- FULL VALIDATION (30 min, full data, 3 seeds)
Phase IV -- ROBUSTNESS (60 min, multiple datasets, 5 seeds, ablations)
```

Each phase gates the next. Weak hypotheses die early, freeing compute for strong ones.

### 11. Adversarial Verdict Tribunal

Instead of one LLM saying "SUPPORTED," we run a trial:
- **Prosecution Agent** (argues REFUTED): searches for counter-evidence, highlights failures
- **Defense Agent** (argues SUPPORTED): contextualizes results, cites supporting literature
- **Judge Panel** (3 independent LLMs): methodology expert, domain expert, statistics expert -- majority vote with dissenting opinions recorded

### 12. Conformal Prediction for Distribution-Free Guarantees

Standard CI assumes normality. Conformal prediction makes zero distributional assumptions:
```
Standard CI:  "mean +/- 1.96 * std/sqrt(n)"  (assumes Gaussian)
Conformal:    "with 95% coverage, true value in [a, b]"  (guaranteed, no assumptions)
```

### 13. World-Class Prompts

30+ prompts upgraded across all agents with:
- Chain-of-thought reasoning instructions
- Expert personas (e.g., "Senior Principal Investigator at a top-tier research institute")
- Rubrics with weighted criteria (Evidence Quality 30%, Novelty 25%, Feasibility 25%, Testability 20%)
- Anti-hallucination guards ("Only include constraints logically entailed by the research goal")
- Deliberation processes ("For EACH criterion, state which is stronger and WHY")

---

## Data Models (src/co_scientist/models/core.py)

### Core Models

#### Hypothesis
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
    generation_mode: str                 # literature_exploration|simulated_debate|assumption_identification|research_expansion|expert_injected
    critique: str                        # Set by Reflection
    novelty_score: float                 # 0-1, set by Generation LLM
    testability_score: float             # 0-1
    feasibility_score: float             # 0-1
    elo_score: float = 1200.0            # Legacy Elo (backwards compat)
    trueskill_mu: float = 25.0           # TrueSkill quality estimate (primary)
    trueskill_sigma: float = 8.333       # TrueSkill uncertainty
    matches_played: int = 0
    novelty_distance: float = 0.0        # Semantic distance from seed corpus (0-1, higher = more novel)
    composite_score: float = 0.0         # alpha * trueskill_conservative + (1-alpha) * novelty_distance
    known_failures: List[str] = []       # Failed approaches this relates to (negative knowledge)
    status: HypothesisStatus             # PENDING -> REVIEWED -> RUNNING -> COMPLETED -> FAILED
```

#### TournamentMatch
```python
class TournamentMatch(BaseModel):
    hypothesis_a: str
    hypothesis_b: str
    debate_depth: str                    # "single-turn" | "multi-turn"
    rationale: str
    winner: str                          # hypothesis ID or "DRAW"
    is_draw: bool = False                # TrueSkill draw support
    judge_confidence: float = 0.0
    vote_breakdown: Dict[str, float] = {}
    elo_delta_a: float = 0.0             # Legacy Elo delta
    elo_delta_b: float = 0.0
    mu_delta_a: float = 0.0              # TrueSkill mu change for A
    mu_delta_b: float = 0.0              # TrueSkill mu change for B
    sigma_a_after: float = 0.0           # TrueSkill sigma for A after match
    sigma_b_after: float = 0.0           # TrueSkill sigma for B after match
```

#### PaperRecord, ReviewBundle, MetaReview, ResearchState
(See `models/core.py` for full definitions)

### Post-Supervisor Pipeline Models

#### ExperimentDesign
```python
class SuccessCriterion(BaseModel):
    metric: str                          # "top1", "f1", "bleu", etc.
    threshold: float                     # e.g. 0.5
    direction: str = "higher_is_better"  # "higher_is_better" | "lower_is_better"

class AblationComponent(BaseModel):
    name: str                            # "attention_mechanism", "skip_connections", etc.
    description: str
    removable: bool = True

class ExperimentDesign(BaseModel):
    hypothesis_id: str
    phase: int = 1                       # I=pilot, II=main, III=ablation, IV=stress
    success_criteria: List[SuccessCriterion]
    ablation_components: List[AblationComponent]
    datasets: List[str]
    baselines: List[str]
    seeds: List[int]                     # [1, 2, 3] default
    metrics: List[str]
    timeout_seconds: int = 120
    command_template: str = "python experiment.py"
```

#### StatisticalAnalysis
```python
class ComparisonResult(BaseModel):
    baseline: str
    candidate_mean: float
    baseline_mean: float
    p_value: float
    effect_size: float
    ci_lower: float
    ci_upper: float
    significant: bool

class StatisticalAnalysis(BaseModel):
    hypothesis_id: str
    comparisons: List[ComparisonResult]
    ablations: List[AblationResult]
    conformal_lower: float
    conformal_upper: float
    conformal_coverage: float = 0.95
    overall_significant: bool
    summary: str
```

#### VerdictDeliberation
```python
class TribunalArgument(BaseModel):
    role: str                            # "prosecution" | "defense"
    argument: str
    evidence: List[str]
    confidence: float

class JudgeVote(BaseModel):
    judge_role: str                      # "methodology" | "domain" | "statistics"
    verdict: str                         # SUPPORTED | REFUTED | INCONCLUSIVE
    reasoning: str
    confidence: float

class VerdictDeliberation(BaseModel):
    hypothesis_id: str
    prosecution: TribunalArgument
    defense: TribunalArgument
    judge_votes: List[JudgeVote]
    final_verdict: str
    dissenting_opinions: List[str]
    confidence: float
```

#### PaperDraft
```python
class SectionDraft(BaseModel):
    section_name: str                    # "abstract" | "introduction" | "related_work" | ...
    content: str
    trueskill_mu: float
    trueskill_sigma: float

class PeerReview(BaseModel):
    reviewer_id: str
    section_name: str
    score: float                         # 1-10
    strengths: List[str]
    weaknesses: List[str]
    suggestions: List[str]

class PaperDraft(BaseModel):
    sections: List[SectionDraft]
    reviews: List[PeerReview]
    bib_entries: List[str]
    figure_paths: List[str]
    revision_count: int = 0
```

---

## Data Flow Between Stages

### Stages 1-2: Ingest -> Mine Gaps
```
Input:  user goal string
Output: ~100-150 PaperRecord objects + ~8 GapItem objects

1. Seed & Expand: OpenAlex top-cited → Semantic Scholar graph walk → arXiv latest
2. Keyword-based: Semantic Scholar + OpenReview + PMLR + CVF
3. Deduplicate by normalized title
4. Gap Mining: LLM reads 80+ abstracts → identifies unresolved gaps
```

### Stage 3: Supervisor Loop
```
Input:  papers, gaps, user goal
Output: ranked hypotheses with reviews, TrueSkill ratings, novelty scores

The supervisor LLM orchestrates dynamically:

  Step 0: Parse research plan (goal → domain, criteria, constraints, anti-goals)

  Each iteration:
    0. Poll for expert input (feedback, injected hypotheses, goal refinement)
    1. Calculate statistics (hypotheses count, review status, TrueSkill convergence)
    2. LLM decides tasks: which agents to run, in what order, with what params
    3. Execute tasks: generation → reflection → proximity → ranking → evolution → meta_review
    4. Compute novelty distances + composite scores (Devil's Advocate)
    5. Run cross-pollination (iteration > 0): abstract problem → search 3 unrelated fields
    6. Check terminal condition (max iterations, TrueSkill convergence, LLM stop signal)
```

### Stage 4: Experiment Design (PI Agent + Review Committee)
```
Input:  top hypothesis (by composite_score), papers, gaps, reviews, meta_review
Output: approved research protocol (Markdown, 10 sections)

1. PI Agent (ExperimentDesigner) drafts comprehensive protocol:
   - Full research context: papers, gaps, reviews, known failures, meta-review
   - Domain-adaptive: biology/CS-ML/social science
   - 10 sections: Abstract through References

2. Review Committee gates the protocol (3 reviewers in parallel):
   - Safety Officer (Gemini + Google Search)
   - Logician (OpenAI, falls back to Claude)
   - Clarity Critic (Claude)
   - Veto logic: ANY FAIL → REJECTED

3. If rejected: PI Agent revises based on consolidated feedback (max 2 attempts)
4. Protocol saved to run_dir/protocols/
```

### Stage 5: Adaptive Execution
```
Input:  experiment designs, compute budget
Output: experiment runs with per-phase results

Thompson Sampling scheduler decides execution order.
Cascading verification: Phase I (2min) → II (10min) → III (30min) → IV (60min).
Agentic self-debugging: code crash → read stderr → web_search fix → retry.
```

### Stage 6: Statistical Analysis
```
Input:  experiment runs, designs
Output: StatisticalAnalysis per hypothesis

Deterministic computations (no LLM):
  - Paired t-test / Wilcoxon / bootstrap CI per metric per baseline
  - Conformal prediction intervals (distribution-free)
  - Multiple comparison correction (Holm-Bonferroni)
  - Ablation decomposition
  - Power analysis
```

### Stage 7: Verdict Tribunal
```
Input:  statistical analyses, experiment runs, hypotheses
Output: VerdictDeliberation per hypothesis

Adversarial trial:
  - Prosecution argues REFUTED (with search tools for counter-evidence)
  - Defense argues SUPPORTED (contextualizes results)
  - 3 judges vote independently: SUPPORTED | REFUTED | PARTIAL | INCONCLUSIVE
```

### Stage 8: Visualization
```
Input:  statistical analyses, runs, hypotheses
Output: publication-quality figures (PDF, colorblind-safe)
```

### Stage 9: Multi-Pass Paper Writing
```
Pass 1: Outline  |  Pass 2: Draft (3 candidates per section, TrueSkill tournament)
Pass 3: Simulated peer review  |  Pass 4: Revision  |  Pass 5: Polish
```

### Stage 10: Reproducibility Package
```
Dockerfile, requirements.txt, scripts, expected_results.json, seeds, README
```

### Stage 11: Compile PDF
```
pdflatex → bibtex → pdflatex → pdflatex (with auto-fix on failure)
```

---

## Shared Memory (ContextMemory)

All agents read from shared memory at the start of their execution. The meta-review agent writes to it after each iteration.

```
Keys stored:
  "meta_review_feedback" → str    # Appended to ALL agent system prompts
  "research_overview"    → str    # Maps knowledge boundaries
  "supervisor_stats"     → dict   # {hypotheses_generated, reviewed, unreviewed, matches, top_elo, avg_elo, iteration}
  "research_plan"        → dict   # {domain, evaluation_criteria, constraints, preferences, key_terms, success_criteria, anti_goals}
  "cross_pollination_abstraction" → str  # Abstract problem structure + adjacent field queries
  "run_id"               → str    # For expert-in-the-loop polling
  "goal_refined"         → bool   # Set when expert refines the goal
  "protocol_rejection_feedback" → str  # If review committee rejects protocol
  "thompson_state"       → dict   # Thompson Sampling arm posteriors (alpha, beta per hypothesis)
  "phase_results"        → dict   # Per-hypothesis phase completion status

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

Every agent takes an `LLMProvider` that abstracts Claude, Gemini, and OpenAI:

```python
class LLMProvider(ABC):
    def text(self, system, prompt, tools=None, max_tool_rounds=6, temperature=None, max_tokens=None) -> str
    def json(self, system, prompt, schema_hint=None, tools=None) -> dict
    def judge_pair(self, hypothesis_a, hypothesis_b, debate_depth) -> dict
```

**Three providers:**

| Provider | Backend | Key Feature |
|----------|---------|-------------|
| `ClaudeProvider` | Anthropic API | tool_use agentic loop, extended thinking for Opus models |
| `GeminiProvider` | Google genai SDK | Native Google Search grounding (always enabled), function calling |
| `OpenAIProvider` | OpenAI SDK | Function calling, used by Review Committee's Logician |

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
| Evolution (grounding, feasibility, out-of-box) | Yes | Yes | Yes |
| Meta-review (task 3) | Yes | Yes | No |
| Ranking | No | No | No |
| Proximity | No | No | No |
| Novelty | No | No | No |
| **Experiment Designer (PI Agent)** | **Yes** | **Yes** | **Yes** |
| **Review Committee (Safety)** | **Yes** | **Yes** | No |
| **CodingAgent (upgraded)** | **Yes** | **Yes** | No |
| **Prosecution Agent** | **Yes** | **Yes** | **Yes** |
| **Defense Agent** | **Yes** | **Yes** | **Yes** |

## Configuration (.env)

```bash
# Required
ANTHROPIC_API_KEY=sk-ant-...

# Optional (for Gemini support)
GEMINI_API_KEY=...
LLM_PROVIDER=claude              # claude|gemini|both
GEMINI_MODEL=gemini-2.0-flash

# Optional (for OpenAI support -- used by Review Committee Logician)
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o
OPENAI_MAX_OUTPUT_TOKENS=4096
OPENAI_TEMPERATURE=0.2

# Per-agent LLM (when LLM_PROVIDER=both)
GENERATION_LLM=claude
REFLECTION_LLM=claude
RANKING_LLM=claude
EVOLUTION_LLM=claude
META_REVIEW_LLM=claude
SUPERVISOR_LLM=claude
EXPERIMENT_DESIGNER_LLM=claude
CODING_LLM=claude
VERDICT_TRIBUNAL_LLM=claude
VISUALIZATION_LLM=claude
PAPER_WRITER_LLM=claude
REPRODUCIBILITY_LLM=claude

# Search
SEARCH_ENABLED=true
SEED_EXPAND_ENABLED=true

# Generation modes
GENERATION_ENABLE_DEBATES=true
GENERATION_DEBATE_ROUNDS=3
GENERATION_ENABLE_EXPANSION=true
GENERATION_ENABLE_ASSUMPTIONS=true

# Novelty vs Quality Balance (Devil's Advocate)
NOVELTY_QUALITY_ALPHA=0.6         # 0.3=breakthrough, 0.6=balanced, 0.8=conservative
NOVELTY_ALPHA_FLOOR=0.4           # alpha decays toward this floor over iterations

# Cross-pollination
CROSS_POLLINATION_ENABLED=true

# Pipeline
MAX_ITERATIONS=3
TOP_K_HYPOTHESES=5
TOURNAMENT_MATCHES=18

# Reflection
REFLECTION_SEQUENTIAL_PASSES=true

# Experiment execution
EXPERIMENT_PHASE_I_TIMEOUT=120     # seconds (Phase I: sanity check)
EXPERIMENT_PHASE_II_TIMEOUT=600    # seconds (Phase II: signal detection)
EXPERIMENT_PHASE_III_TIMEOUT=1800  # seconds (Phase III: full validation)
EXPERIMENT_PHASE_IV_TIMEOUT=3600   # seconds (Phase IV: robustness)
MAX_DEBUG_RETRIES=3
EXPERIMENT_SIGNIFICANCE_LEVEL=0.05
CONFORMAL_COVERAGE=0.95

# Thompson Sampling
THOMPSON_ALPHA_PRIOR=1.0          # Uniform prior
THOMPSON_BETA_PRIOR=1.0

# Paper writing
PAPER_SECTION_CANDIDATES=3        # Versions per section for TrueSkill tournament
PAPER_NUM_REVIEWERS=3

# Lambda GPU
LAMBDA_API_KEY=...
LAMBDA_SSH_KEY_PATH=/path/to/key
```

## API Endpoints

```
POST   /api/run                      Start research (body: {goal, options})
GET    /api/run/{id}                  Get status
GET    /api/run/{id}/logs             Get saved logs
GET    /api/runs                      List all runs
GET    /api/paper/{id}                Download PDF
GET    /api/figures/{id}              Download figures archive
GET    /api/repro/{id}                Download reproducibility package
DELETE /api/run/{id}                  Cancel run
WS     /ws/logs/{id}                  Real-time log stream

# Expert-in-the-Loop
POST   /api/run/{id}/feedback         Inject expert feedback mid-run (body: {feedback})
POST   /api/run/{id}/hypothesis       Inject expert hypothesis (body: {title, description, rationale, proposal})
POST   /api/run/{id}/refine-goal      Refine research goal mid-run (body: {goal})
```

## Key Design Decisions

**Hypothesis Generation & Ranking:**
1. **TrueSkill over Elo** -- tracks uncertainty (sigma), supports draws, faster convergence, conservative mu-3*sigma ranking
2. **Novelty Gap Scoring** -- Devil's Advocate composite score prevents bias toward "safe" ideas; alpha decays over iterations
3. **Negative Knowledge** -- reflection agents search for failed approaches, stored as known_failures on hypotheses
4. **Cross-Pollination** -- supervisor abstracts problem structure, searches 3 unrelated fields, generates bridging hypotheses
5. **Smart Evolution** -- strategy selected by weakness analysis from reviews, not round-robin
6. **Richer Debate Context** -- judge_pair() sees critique, evidence, known failures, TrueSkill, novelty distance
7. **6 sequential reflection passes** -- each builds on prior, passes 2-4 actively search (including for negative knowledge)
8. **4 generation modes** -- lit exploration, debate (self-play), assumption chains, expansion
9. **Seed & Expand** -- citation graph > keyword search. Finds papers that matter.
10. **Multi-LLM** -- Claude for deep reasoning, Gemini for Google Search, OpenAI for Review Committee. Per-agent config.
11. **Supervisor agent** -- LLM decides what to do next (not a fixed pipeline) + research plan parsing + expert-in-the-loop
12. **Context memory** -- meta-review feedback flows to ALL agents via shared memory
13. **Research Plan Configuration** -- LLM parses goal into domain/criteria/constraints/preferences/anti-goals
14. **Expert-in-the-Loop** -- 3 API endpoints for mid-run feedback, hypothesis injection, goal refinement
15. **World-class prompts** -- 30+ prompts with CoT, expert personas, rubrics, anti-hallucination guards

**Experiment Design & Execution:**
16. **PI Agent + Review Committee** -- 10-section protocol with 3-model review board and veto logic
17. **Thompson Sampling** -- optimal explore/exploit for GPU-hour allocation across hypotheses
18. **Cascading verification** -- Phase I->IV like clinical trials; kill weak hypotheses early
19. **Agentic code debugging** -- LLM searches for fixes when experiments crash, retries autonomously

**Analysis & Publishing:**
20. **Real statistics** -- scipy t-tests, Wilcoxon, bootstrap CI, conformal prediction. Not LLM vibes.
21. **Adversarial verdicts** -- prosecution/defense/judge panel eliminates false positives
22. **Conformal prediction** -- distribution-free coverage guarantees on every metric
23. **TrueSkill for paper sections** -- tournament-optimized writing quality
24. **Simulated peer review** -- 3 AI reviewers critique before finalization
25. **Auto-visualization** -- publication-quality figures generated from results
26. **Reproducibility-first** -- every run produces a complete reproduction package

## Dependencies

```
# Core
anthropic, google-genai, openai, langgraph, pydantic, pydantic-settings,
fastapi, uvicorn, requests, paramiko, trueskill, python-dotenv

# Search & tools
duckduckgo-search, pdfplumber, semanticscholar, feedparser

# ML & statistics
scikit-learn, numpy, scipy, torch, torchvision

# Visualization
matplotlib, seaborn

# Publishing
jinja2, bibtexparser

# CLI
typer, rich

# Testing
pytest
```
