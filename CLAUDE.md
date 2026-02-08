# Co-Scientist: AI Research Agent System

## What This Is

An AI co-scientist where **LLMs (Claude and/or Gemini) do ALL the intellectual work**: searching literature, generating hypotheses, debating ideas, reviewing for correctness, ranking by quality, evolving better ideas, running experiments, analyzing results with real statistics, and writing publication-ready papers. Inspired by Google's paper (arXiv:2502.18864v1) but with significant improvements.

Each "agent" is an LLM given a specialized system prompt + tools (web search, academic search, PDF reader). The LLM decides what to search, what to read, and what to write.

**What makes this different from the Google paper:**
- TrueSkill (from Halo 2) replaces Elo for hypothesis ranking
- Thompson Sampling (from ad optimization) for adaptive experiment scheduling
- Adversarial verdict tribunal instead of single-call analysis
- Cascading verification protocol (inspired by clinical trial phases)
- Conformal prediction for distribution-free coverage guarantees
- Multi-pass paper writing with TrueSkill-ranked section selection

## Tech Stack

- **Backend:** Python, FastAPI, LangGraph, Pydantic
- **Frontend:** React, Vite, Tailwind CSS
- **LLMs:** Anthropic Claude (tool_use) + Google Gemini (native Google Search)
- **GPU:** Lambda Labs (attach-only, SSH execution)
- **Hypothesis Ranking:** Microsoft TrueSkill (replaces Elo)
- **Experiment Scheduling:** Thompson Sampling (multi-armed bandit)
- **Statistics:** scipy, conformal prediction, bootstrap CI
- **Visualization:** matplotlib, seaborn (publication-quality figures)
- **Paper sources:** arXiv, Semantic Scholar, OpenAlex, OpenReview, PMLR, CVF, DuckDuckGo

## Directory Structure

```
src/co_scientist/
├── llm/
│   ├── client.py              # Legacy ClaudeClient (still used by some agents)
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
│   ├── experiment_designer.py # Experiment design: variables, controls, power analysis, ablation plans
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
│   └── server.py              # FastAPI REST + WebSocket
└── cli/
    └── main.py                # Typer CLI
```

## Pipeline Flow

```
User Goal
  → [ingest]                    # Seed & Expand + keyword search (co-founder owns)
  → [mine_gaps]                 # LLM identifies research gaps (co-founder owns)
  → [supervisor_loop]           # LLM-driven iterative refinement (co-founder owns)
  ─────────────────────────────── WE OWN EVERYTHING BELOW ───────────────────────────────
  → [experiment_design]         # NEW: proper experimental design with controls + power analysis
  → [adaptive_execute]          # UPGRADED: Thompson Sampling scheduling + pilot → debug → scale
  → [statistical_analysis]      # NEW: real statistics, conformal prediction, cross-hypothesis meta-analysis
  → [verdict_tribunal]          # UPGRADED: adversarial prosecution/defense/judge panel
  → [visualization]             # NEW: auto-generated publication-quality figures
  → [multi_pass_paper]          # UPGRADED: outline → draft → peer review → revise → polish
  → [reproducibility_package]   # NEW: Docker + scripts + expected results
  → [compile_pdf]
  → Done
```

---

## Signature Innovations (the "sexy" stuff)

### 1. Thompson Sampling for Experiment Scheduling

**Analogy:** TrueSkill is to hypothesis ranking as Thompson Sampling is to experiment scheduling.

TrueSkill (from Halo 2) solved "which hypothesis is best?" by modeling each as a Gaussian (μ, σ) and running informative matches. We apply the same philosophy to compute allocation: **which hypothesis should get the next GPU-hour?**

Each hypothesis is a slot machine arm with unknown reward. We model the expected "scientific value" of running an experiment on hypothesis H as a Beta distribution Beta(α, β):
- α = prior successes (reflection score, novelty, evidence strength)
- β = prior failures (critique severity, feasibility issues)

Each scheduling round:
1. Sample θ_i ~ Beta(α_i, β_i) for each hypothesis
2. Pick the hypothesis with highest θ_i
3. Run the next experiment phase for that hypothesis
4. Update α_i, β_i based on the result

**Why this is better than "run all top-K equally":**
- Promising hypotheses naturally get more compute
- Weak hypotheses get killed early (after Phase I/II screening)
- Exploration/exploitation is mathematically optimal
- Compute budget is respected — you get the best science per GPU-hour

```python
class ThompsonScheduler:
    """Multi-armed bandit for experiment scheduling."""

    def __init__(self):
        self.arms: Dict[str, BetaArm] = {}  # hypothesis_id → Beta(α, β)

    def select_next(self) -> str:
        """Sample from each arm's posterior, return the winner."""
        samples = {hid: np.random.beta(arm.alpha, arm.beta)
                   for hid, arm in self.arms.items() if not arm.terminated}
        return max(samples, key=samples.get)

    def update(self, hypothesis_id: str, reward: float):
        """Update posterior after observing experiment result."""
        arm = self.arms[hypothesis_id]
        arm.alpha += reward        # success signal
        arm.beta += (1 - reward)   # failure signal
```

### 2. Cascading Verification Protocol (Clinical Trial Phases for CS)

**Analogy:** Drug development has Phase I/II/III/IV trials. Each gates the next. We do the same for hypothesis experiments.

```
Phase I  — SANITY CHECK (2 min, synthetic data, 1 seed)
  "Does the code run? Does the model learn at all?"
  Kill criteria: crash, NaN loss, 0% accuracy
  Expected survival: ~60% of hypotheses

Phase II — SIGNAL DETECTION (10 min, real data subset, 1 seed)
  "Does it beat a trivial baseline (random, majority class)?"
  Kill criteria: no improvement over trivial baseline
  Expected survival: ~40% of Phase I survivors

Phase III — FULL VALIDATION (30 min, full data, 3 seeds)
  "Does it beat strong baselines with statistical significance?"
  Kill criteria: p > 0.05 on primary metric
  Expected survival: ~50% of Phase II survivors

Phase IV — ROBUSTNESS (60 min, multiple datasets, 5 seeds, ablations)
  "Does it generalize? Which components matter?"
  No kill — all results reported, ablation analysis
```

**Impact:** A 5-hypothesis pipeline currently burns 5 × 45 min = 3.75 hours.
With cascading: 5 × 2 min + 3 × 10 min + 2 × 30 min + 1 × 60 min = **2.5 hours**, but with ablations, multi-seed stats, and robustness checks that the current pipeline doesn't produce.

### 3. Adversarial Verdict Tribunal

**Analogy:** The adversarial legal system. Instead of one LLM saying "SUPPORTED," we run a trial.

```
┌─────────────────────────────────────────────────┐
│              VERDICT TRIBUNAL                    │
│                                                  │
│  PROSECUTION AGENT (argues REFUTED)              │
│    • Searches for counter-evidence               │
│    • Highlights failed metrics                   │
│    • Challenges statistical validity             │
│    • Points out implementation vs idea confusion │
│                                                  │
│  DEFENSE AGENT (argues SUPPORTED)                │
│    • Highlights positive results                 │
│    • Contextualizes failures                     │
│    • Cites supporting literature                 │
│    • Argues for partial support                  │
│                                                  │
│  JUDGE PANEL (3 independent LLMs)                │
│    • Each reads both arguments                   │
│    • Each votes independently: SUPPORTED/REFUTED/│
│      PARTIAL/INCONCLUSIVE                        │
│    • Majority vote determines verdict            │
│    • Dissenting opinion recorded                 │
│    • Confidence = agreement level × evidence     │
│      strength                                    │
└─────────────────────────────────────────────────┘
```

**Why this is better:**
- Dramatically reduces false positives (prosecution catches LLM optimism bias)
- Produces richer analysis (both sides of the argument are documented)
- Dissenting opinions reveal nuance ("supported for small models but not large ones")
- Multiple judges reduce individual LLM bias
- The prosecution/defense arguments become content for the paper's Discussion section

### 4. TrueSkill Tournament for Paper Section Selection

**Analogy:** We already use TrueSkill to rank hypotheses. We apply the same system to rank *paper writing quality*.

For each paper section (Abstract, Introduction, Related Work, etc.):
1. Generate 3 candidate versions with different writing strategies
2. Run pairwise TrueSkill matches between candidates (LLM judge)
3. Select the winner (highest μ - 3σ)
4. The losing candidates' best elements are merged into the winner

This means the paper's quality is **tournament-optimized**, not single-shot.

```python
class SectionTournament:
    """TrueSkill tournament for paper section quality."""

    def run(self, section_name: str, candidates: List[str]) -> str:
        """Generate candidates, run tournament, return winner."""
        env = trueskill.TrueSkill(draw_probability=0.15)
        ratings = {i: env.create_rating() for i in range(len(candidates))}

        for i, j in itertools.combinations(range(len(candidates)), 2):
            winner = self.llm.judge_pair(candidates[i], candidates[j], ...)
            # Update TrueSkill ratings
            ...

        # Return the candidate with highest conservative score
        best = max(ratings, key=lambda i: ratings[i].mu - 3 * ratings[i].sigma)
        return candidates[best]
```

### 5. Conformal Prediction for Distribution-Free Guarantees

**Analogy:** Regular confidence intervals assume normality. Conformal prediction makes **zero distributional assumptions** — it works for any model, any metric, any distribution.

Given experiment results across seeds:
```
Standard CI:  "mean ± 1.96 × std/√n"  (assumes Gaussian — often wrong)
Conformal:    "with 95% coverage, the true value is in [a, b]"  (guaranteed, no assumptions)
```

We compute **split conformal prediction intervals** on every metric:
1. Split seeds into calibration set and test set
2. Compute nonconformity scores on calibration set
3. Use the (1-α) quantile of scores to construct prediction set
4. Result: guaranteed coverage regardless of distribution shape

**Why this matters:** When we say "accuracy is 0.73 ± 0.02 (95% CI)", that's a real guarantee, not an assumption. Reviewers notice.

### 6. Agentic Self-Debugging Code Loop

**Current problem:** CodingAgent generates code, LabManager runs it. If it crashes on GPU, that's it — recorded as FAILED.

**New approach:** The CodingAgent gets tool access and enters a debug loop:

```
Generate experiment code
  → Static validation (syntax, CLI flags, baseline coverage)
  → Pilot run on CPU (synthetic data, 1 epoch)
  → If crash:
      Read stderr
      web_search("pytorch {error_message} fix")
      academic_search("efficient {technique} implementation")
      Fix code
      Retry (up to 3×)
  → If pilot passes → submit for GPU execution
  → If GPU execution fails:
      Read stderr + stdout from remote
      Diagnose: OOM? CUDA error? numerical instability? timeout?
      Apply targeted fix
      Retry (up to 2×)
```

The agent can search StackOverflow, PyTorch docs, and paper implementations while debugging. This alone should 3-5x the experiment success rate.

### 7. Information-Theoretic Experiment Design

**Analogy:** Instead of "run CIFAR-10 and see what happens," compute which experiment configuration would tell us the MOST about whether the hypothesis is true.

The ExperimentDesignAgent uses **Expected Information Gain (EIG)** from Bayesian optimal experimental design:

```
EIG(experiment) = H(hypothesis) - E[H(hypothesis | outcome)]
```

In practice:
- LLM estimates: "If we run on CIFAR-10, a positive result is expected (low info). If we run on a harder dataset where our method's advantage should be bigger, the result is more informative."
- The agent designs experiments that **maximize information per GPU-minute**
- Ablation studies are ordered by expected information gain (test the most uncertain component first)

---

## Data Models (src/co_scientist/models/core.py)

### Existing Models (Stages 1-3, co-founder owns)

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
    generation_mode: str                 # literature_exploration|simulated_debate|assumption_identification|research_expansion|...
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

#### PaperRecord, ReviewBundle, TournamentMatch, MetaReview, ResearchState
(Unchanged — see co-founder's implementation)

### New Models (Stages 4+, we own)

#### ExperimentDesign
```python
class SuccessCriterion(BaseModel):
    metric: str                          # "top1", "f1", "bleu", etc.
    comparison: str                      # "greater_than" | "less_than" | "within"
    threshold: float                     # e.g. 0.05 for 5% improvement
    baseline: str                        # what to compare against
    significance_level: float = 0.05     # α for statistical test

class AblationComponent(BaseModel):
    name: str                            # "attention_mechanism", "skip_connections", etc.
    description: str
    removal_strategy: str                # "remove" | "replace_with_baseline" | "scale_to_zero"
    expected_impact: str                 # LLM's prediction of what happens without it

class ExperimentDesign(BaseModel):
    hypothesis_id: str
    experiment_type: str                 # "classification" | "regression" | "generation" | "retrieval"
    independent_variables: List[str]     # What we change
    dependent_variables: List[str]       # What we measure
    controlled_variables: List[str]      # What we hold constant
    success_criteria: List[SuccessCriterion]
    ablation_plan: List[AblationComponent]
    datasets: List[str]                  # Ordered by expected information gain
    baselines: List[str]
    compute_budget_minutes: int
    required_seeds: int                  # From power analysis
    phase: str                           # "screening" | "signal" | "validation" | "robustness"
```

#### StatisticalResult
```python
class ComparisonResult(BaseModel):
    metric: str
    candidate_mean: float
    candidate_std: float
    candidate_values: List[float]        # Per-seed values
    baseline_name: str
    baseline_mean: float
    baseline_std: float
    baseline_values: List[float]
    effect_size_cohens_d: float          # Standardized effect size
    p_value: float                       # From chosen test
    test_used: str                       # "paired_t" | "wilcoxon" | "bootstrap" | "permutation"
    significant: bool                    # p < α after correction
    ci_lower: float                      # Confidence interval
    ci_upper: float
    conformal_lower: float              # Conformal prediction band (distribution-free)
    conformal_upper: float
    conformal_coverage: float           # Target coverage (e.g. 0.95)

class AblationResult(BaseModel):
    component_name: str
    full_model_metric: float
    ablated_metric: float
    delta: float                         # How much removing this component costs
    relative_importance: float           # Normalized: this component's share of total performance

class StatisticalAnalysis(BaseModel):
    hypothesis_id: str
    comparisons: List[ComparisonResult]  # One per (metric, baseline) pair
    ablations: List[AblationResult]
    multiple_comparison_method: str      # "holm_bonferroni" | "benjamini_hochberg"
    any_significant: bool               # After correction
    primary_metric_supported: bool
    power_achieved: float               # Observed statistical power
```

#### VerdictDeliberation
```python
class TribunalArgument(BaseModel):
    role: str                            # "prosecution" | "defense"
    argument: str
    evidence_cited: List[str]
    key_points: List[str]

class JudgeVote(BaseModel):
    judge_id: str                        # "methodology_expert" | "domain_expert" | "statistics_expert"
    verdict: str                         # SUPPORTED | REFUTED | PARTIAL | INCONCLUSIVE
    confidence: float
    rationale: str
    conditions: List[str]               # "supported IF ..."

class VerdictDeliberation(BaseModel):
    hypothesis_id: str
    prosecution: TribunalArgument
    defense: TribunalArgument
    judge_votes: List[JudgeVote]
    final_verdict: str
    unanimous: bool
    majority_confidence: float
    dissenting_opinion: Optional[str]
    verdict_summary: str                 # 1-paragraph for the paper
```

#### PaperDraft
```python
class SectionDraft(BaseModel):
    section_name: str                    # "abstract" | "introduction" | "related_work" | ...
    candidates: List[str]               # Multiple generated versions
    selected_index: int                  # Winner of TrueSkill tournament
    trueskill_mu: float
    trueskill_sigma: float
    review_feedback: List[str]           # From simulated peer review

class PeerReview(BaseModel):
    reviewer_persona: str               # "methodology_expert" | "domain_expert" | "statistics_expert"
    overall_score: int                   # 1-10 (mimics conference scale)
    strengths: List[str]
    weaknesses: List[str]
    questions: List[str]
    missing_references: List[str]
    recommendation: str                  # "accept" | "weak_accept" | "weak_reject" | "reject"

class PaperDraft(BaseModel):
    sections: List[SectionDraft]
    bib_entries: List[str]               # BibTeX entries
    figures: List[str]                   # Paths to generated figure files
    peer_reviews: List[PeerReview]       # From simulated review
    revision_notes: List[str]            # Changes made in response to reviews
```

---

## Data Flow Between Stages

### Stages 1-3: Ingest → Mine Gaps → Supervisor Loop
(Co-founder owns — see their documentation)

### Stage 4: Experiment Design (NEW)
```
Input:  top-k hypotheses (by TrueSkill conservative score), papers, constraints
Output: List[ExperimentDesign] → state.experiment_designs

For each hypothesis, the ExperimentDesignAgent:
  1. Determines experiment type (not everything is image classification)
  2. Identifies independent/dependent/controlled variables
  3. Plans ablation studies (which components to isolate)
  4. Sets success criteria UPFRONT ("supported if top1 improves >3% with p<0.05")
  5. Computes required seeds via power analysis
  6. Orders datasets by expected information gain
  7. Estimates compute budget per phase

The agent has tool access: searches for standard benchmarks, evaluation protocols,
and baseline implementations relevant to the hypothesis domain.
```

### Stage 5: Adaptive Execution (UPGRADED)
```
Input:  List[ExperimentDesign], constraints, compute budget
Output: state.experiment_runs (with per-phase results)

Thompson Sampling scheduler decides execution order.

For each selected hypothesis:
  Phase I — SANITY CHECK (2 min, synthetic, 1 seed)
    CodingAgent generates experiment code (with tool access for debugging)
    Pilot run on CPU/tiny-GPU
    If crash → agentic debug loop (read stderr → search → fix → retry ×3)
    Kill if: crash after 3 retries, NaN loss, 0% accuracy

  Phase II — SIGNAL DETECTION (10 min, real data subset, 1 seed)
    Must beat trivial baseline
    Kill if: no improvement over random/majority
    Thompson Sampling updates posterior: high reward → more compute for this hypothesis

  Phase III — FULL VALIDATION (30 min, full data, 3 seeds)
    Run against all planned baselines
    Must show statistical significance (p < 0.05)
    Kill if: fails significance test on primary metric

  Phase IV — ROBUSTNESS (60 min, multiple datasets, 5 seeds, ablations)
    Cross-dataset generalization
    Ablation studies (remove each component, measure impact)
    Sensitivity analysis (vary hyperparameters)
    No kill — all results reported

Thompson Sampling continuously re-prioritizes: hypotheses that pass phases get more compute.
Hypotheses that fail early free budget for others.
```

### Stage 6: Statistical Analysis (NEW — replaces single-call VerdictEngine)
```
Input:  state.experiment_runs (all phases), experiment_designs
Output: state.statistical_analyses (List[StatisticalAnalysis])

Deterministic computations (no LLM involved):
  1. Per-hypothesis, per-metric:
     - Mean, std, per-seed values
     - Effect size (Cohen's d)
     - Appropriate test selection:
       * Paired t-test (if normal, n≥30)
       * Wilcoxon signed-rank (if non-normal or small n)
       * Bootstrap CI (always, as backup)
     - Conformal prediction intervals (distribution-free guarantees)
  2. Multiple comparison correction (Holm-Bonferroni across all tests)
  3. Ablation decomposition:
     - Relative importance of each component
     - Which components are necessary vs nice-to-have
  4. Cross-hypothesis meta-analysis:
     - Are there patterns? (e.g., "attention helps small models but hurts large ones")
     - Failure forensics: implementation bug vs wrong idea?
  5. Power analysis:
     - Was the experiment adequately powered?
     - How many more seeds would we need for significance?
```

### Stage 7: Verdict Tribunal (UPGRADED)
```
Input:  state.statistical_analyses, experiment_runs, hypotheses, papers
Output: state.verdict_deliberations (List[VerdictDeliberation])

For each hypothesis:
  1. PROSECUTION AGENT (LLM + tools, argues REFUTED):
     - Highlights failed metrics, statistical weaknesses
     - Searches for counter-evidence in literature
     - Challenges: "Is this the hypothesis or just hyperparameter tuning?"
     - Checks for data leakage, p-hacking, cherry-picking

  2. DEFENSE AGENT (LLM + tools, argues SUPPORTED):
     - Highlights successful metrics, ablation insights
     - Contextualizes failures ("expected for small dataset")
     - Cites supporting literature
     - Argues for partial support where applicable

  3. JUDGE PANEL (3 independent LLM calls):
     Judge 1 — Methodology Expert: experimental design soundness
     Judge 2 — Domain Expert: scientific plausibility, positioning
     Judge 3 — Statistics Expert: statistical validity, conformal bounds

     Each judge reads prosecution + defense + raw statistics.
     Each votes independently.
     Majority determines verdict.
     Dissenting opinion recorded.

  Verdict options: SUPPORTED | REFUTED | PARTIAL | INCONCLUSIVE
  PARTIAL is new: "supported for X but not Y" (common in real science)
```

### Stage 8: Visualization (NEW)
```
Input:  state.statistical_analyses, experiment_runs, hypotheses
Output: state.figures (List[FigurePath]) — saved to run_dir/figures/

Auto-generated figures:
  1. Comparison bar charts — candidate vs baselines with error bars + significance stars (*p<0.05, **p<0.01)
  2. Training curves — loss and metric over epochs (if training logs captured)
  3. Ablation heatmap — component importance matrix
  4. Radar/spider plots — multi-dimensional comparison (accuracy, params, latency, memory)
  5. Conformal prediction bands — metric ± conformal interval across seeds
  6. Hypothesis evolution tree — parent→child lineage with TrueSkill scores (from supervisor loop)
  7. Thompson Sampling trace — how compute was allocated across hypotheses over time

All figures output as PDF (vector) for LaTeX inclusion.
Matplotlib style: publication-ready, colorblind-safe palette, consistent fonts.
```

### Stage 9: Multi-Pass Paper Writing (UPGRADED)
```
Input:  everything (papers, hypotheses, statistical analyses, verdicts, figures)
Output: paper/main.tex + paper/references.bib + paper/figures/*.pdf

Pass 1 — OUTLINE:
  LLM creates section-by-section outline with key arguments, figure placements, citation targets.

Pass 2 — DRAFT:
  For each section, generate 3 candidate versions:
    Candidate A: Technical depth focus
    Candidate B: Narrative clarity focus
    Candidate C: Novelty emphasis focus
  Run TrueSkill tournament: pairwise LLM comparison → select winner by μ-3σ.

  Sections written:
    - Abstract (with quantitative results)
    - Introduction (problem → gap → contribution → results preview)
    - Related Work (proper \cite{} from generated .bib, positioned against our contribution)
    - Methodology (hypothesis description, architectural details)
    - Experimental Setup (datasets, baselines, metrics, compute — from ExperimentDesign)
    - Results (tables + figures integrated, statistical significance reported)
    - Ablation Study (from StatisticalAnalysis ablation results)
    - Discussion (prosecution/defense arguments repurposed here)
    - Conclusion + Future Work
    - Appendix (full hyperparameters, additional results, reproducibility details)

Pass 3 — SIMULATED PEER REVIEW:
  3 AI reviewers with different personas:
    Reviewer 1 (Methodology): "Is the experimental design sound?"
    Reviewer 2 (Domain): "Is this positioned correctly? Missing references?"
    Reviewer 3 (Clarity): "Can a reader follow this? Are claims supported by evidence?"
  Each outputs: score (1-10), strengths, weaknesses, questions, recommendation.

Pass 4 — REVISION:
  LLM reads all reviews and revises the paper:
    - Addresses each weakness
    - Answers each question (adds clarification to paper)
    - Adds missing references
    - Tones down unsupported claims

Pass 5 — POLISH:
  Final pass for consistency, grammar, LaTeX formatting, figure/table references.

BibTeX: generated from all cited PaperRecord objects, with proper keys.
```

### Stage 10: Reproducibility Package (NEW)
```
Input:  all experiment code, configs, results
Output: run_dir/reproducibility/

Contents:
  - Dockerfile (exact environment: Python version, CUDA version, all pinned deps)
  - requirements.txt (pinned versions, not ranges)
  - All experiment scripts
  - download_data.sh (dataset download commands)
  - run_all.sh (one-command full reproduction)
  - expected_results.json (what results should look like, within conformal bounds)
  - hardware_specs.json (GPU model, memory, CUDA version, driver version)
  - random_seeds.json (all seeds used)
  - README.md (how to reproduce, expected runtime, cost estimate)
```

### Stage 11: Compile PDF
```
Input:  paper/main.tex, paper/references.bib, paper/figures/*.pdf
Output: paper/main.pdf

Compilation: pdflatex → bibtex → pdflatex → pdflatex (proper bibliography resolution)
If compilation fails: LLM reads the .log, fixes LaTeX errors, retries (up to 3×)
Remote compilation on Lambda if local pdflatex unavailable.
```

---

## Shared Memory (ContextMemory)

All agents read from shared memory at the start of their execution. The meta-review agent writes to it after each iteration.

```
Keys stored:
  "meta_review_feedback" → str    # Appended to ALL agent system prompts
  "research_overview"    → str    # Maps knowledge boundaries
  "supervisor_stats"     → dict   # {hypotheses_generated, reviewed, unreviewed, matches, top_elo, avg_elo, iteration}
  "thompson_state"       → dict   # Thompson Sampling arm posteriors (α, β per hypothesis)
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
| Meta-review (task 3) | Yes | Yes | No |
| Ranking | No | No | No |
| Proximity | No | No | No |
| **Experiment Designer** | **Yes** | **Yes** | **Yes** |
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

# Experiment execution
EXPERIMENT_PHASE_I_TIMEOUT_MIN=2
EXPERIMENT_PHASE_II_TIMEOUT_MIN=10
EXPERIMENT_PHASE_III_TIMEOUT_MIN=30
EXPERIMENT_PHASE_IV_TIMEOUT_MIN=60
EXPERIMENT_MAX_DEBUG_RETRIES=3
EXPERIMENT_SIGNIFICANCE_LEVEL=0.05
EXPERIMENT_CONFORMAL_COVERAGE=0.95

# Thompson Sampling
THOMPSON_PRIOR_ALPHA=1.0          # Uniform prior
THOMPSON_PRIOR_BETA=1.0

# Paper writing
PAPER_SECTION_CANDIDATES=3        # Versions per section for TrueSkill tournament
PAPER_NUM_REVIEWERS=3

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
GET    /api/figures/{id}      Download figures archive
GET    /api/repro/{id}        Download reproducibility package
DELETE /api/run/{id}          Cancel run
WS     /ws/logs/{id}          Real-time log stream
```

## Key Design Decisions

**Hypothesis Generation & Ranking (co-founder):**
1. **TrueSkill over Elo** — tracks uncertainty (σ), supports draws, faster convergence
2. **6 sequential reflection passes** — each builds on prior, passes 2-4 actively search
3. **4 generation modes** — lit exploration, debate (self-play), assumption chains, expansion
4. **Seed & Expand** — citation graph > keyword search. Finds papers that matter.
5. **Multi-LLM** — Claude for deep reasoning, Gemini for Google Search. Per-agent config.
6. **Supervisor agent** — LLM decides what to do next (not a fixed pipeline)
7. **Context memory** — meta-review feedback flows to ALL agents via shared memory

**Experimentation & Analysis (we own):**
8. **Thompson Sampling** — optimal explore/exploit for GPU-hour allocation across hypotheses
9. **Cascading verification** — Phase I→IV like clinical trials; kill weak hypotheses early
10. **Agentic code debugging** — LLM searches for fixes when experiments crash, retries autonomously
11. **Real statistics** — scipy t-tests, Wilcoxon, bootstrap CI, conformal prediction. Not LLM vibes.
12. **Adversarial verdicts** — prosecution/defense/judge panel eliminates false positives
13. **Conformal prediction** — distribution-free coverage guarantees on every metric
14. **TrueSkill for paper sections** — tournament-optimized writing quality
15. **Simulated peer review** — 3 AI reviewers critique before finalization
16. **Auto-visualization** — publication-quality figures generated from results
17. **Reproducibility-first** — every run produces a complete reproduction package

## Dependencies

```
# Core
anthropic, google-genai, langgraph, pydantic, pydantic-settings,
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
