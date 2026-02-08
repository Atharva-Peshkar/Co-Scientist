# Co-Scientist System Workflow

## System Architecture Diagram

```
                         ┌──────────────────────────────────────────────────────────┐
                         │                    FRONTEND (React + Vite)               │
                         │  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
                         │  │ ChatInterface │  │  LogViewer   │  │   Sidebar     │  │
                         │  │  (user goal)  │  │  (real-time) │  │ (run history) │  │
                         │  └──────┬───────┘  └──────▲───────┘  └───────────────┘  │
                         └─────────┼─────────────────┼─────────────────────────────┘
                                   │ POST /api/run   │ WS /ws/logs/{run_id}
                         ┌─────────▼─────────────────┼─────────────────────────────┐
                         │           FastAPI Server (api/server.py)                 │
                         │  REST endpoints + WebSocket + Expert-in-the-Loop:       │
                         │  POST /feedback, /hypothesis, /refine-goal               │
                         └─────────┬───────────────────────────────────────────────┘
                                   │
                         ┌─────────▼───────────────────────────────────────────────┐
                         │        LangGraph State Machine (orchestration/graph.py)  │
                         │                                                          │
                         │   ┌─────────┐     ┌───────────┐     ┌──────────┐        │
                         │   │ START   │────▶│  INGEST   │────▶│MINE GAPS │        │
                         │   └─────────┘     │  (papers) │     │(LLM gaps)│        │
                         │                   └───────────┘     └────┬─────┘        │
                         │                                          │               │
                         │         ┌────────────────────────────────▼──────┐        │
                         │         │     SUPERVISOR LOOP (LLM-driven)     │        │
                         │         │                                       │        │
                         │         │  Research Plan Parsing (goal→config)  │        │
                         │         │  Expert-in-the-Loop Polling           │        │
                         │         │                                       │        │
                         │         │  ┌──────────┐    ┌──────────────┐     │        │
                         │         │  │ GENERATE │───▶│   REFLECT    │     │        │
                         │         │  │(4 modes, │    │(6-pass review│     │        │
                         │         │  │ tools)   │    │+ neg. knowl.)│     │        │
                         │         │  └──────────┘    └──────┬───────┘     │        │
                         │         │                         │             │        │
                         │         │  ┌──────────┐    ┌──────▼───────┐     │        │
                         │         │  │  EVOLVE  │◀───│    RANK      │     │        │
                         │         │  │ (smart   │    │(TrueSkill    │     │        │
                         │         │  │ strategy)│    │+ TF-IDF prox)│     │        │
                         │         │  └────┬─────┘    └──────────────┘     │        │
                         │         │       │                               │        │
                         │         │  ┌────▼──────────┐  ┌─────────────┐  │        │
                         │         │  │  META-REVIEW  │  │  NOVELTY    │  │        │
                         │         │  │  (feedback)   │  │  SCORING    │  │        │
                         │         │  └───────────────┘  │(Devil's Adv)│  │        │
                         │         │                     └─────────────┘  │        │
                         │         │  ┌────────────────────────────────┐  │        │
                         │         │  │      CROSS-POLLINATION        │  │        │
                         │         │  │  (abstract→3 fields→bridging) │  │        │
                         │         │  └────────────────────────────────┘  │        │
                         │         │                                       │        │
                         │         │  Terminal: max_iter / sigma < 2.0 /   │        │
                         │         │           LLM stop / expert stop      │        │
                         │         └──────────────────────────────────────┘        │
                         │                        │                                │
                         │         ┌──────────────▼───────────────────┐             │
                         │         │      POST-SUPERVISOR PIPELINE    │             │
                         │         │                                   │             │
                         │         │  ┌────────────────┐               │             │
                         │         │  │ EXPERIMENT     │               │             │
                         │         │  │ DESIGN         │               │             │
                         │         │  │ (PI Agent +    │               │             │
                         │         │  │  Review Cmte)  │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ ADAPTIVE       │               │             │
                         │         │  │ EXECUTE        │               │             │
                         │         │  │ (Thompson +    │               │             │
                         │         │  │  cascading)    │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ STATISTICAL    │               │             │
                         │         │  │ ANALYSIS       │               │             │
                         │         │  │ (t-test, conf.)│               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ VERDICT        │               │             │
                         │         │  │ TRIBUNAL       │               │             │
                         │         │  │ (pros/def/     │               │             │
                         │         │  │  3 judges)     │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ VISUALIZATION  │               │             │
                         │         │  │ (pub-quality)  │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ MULTI-PASS     │               │             │
                         │         │  │ PAPER WRITING  │               │             │
                         │         │  │ (TrueSkill     │               │             │
                         │         │  │  tournaments)  │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │ REPRODUCIBILITY│               │             │
                         │         │  │ PACKAGE        │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │  COMPILE PDF   │               │             │
                         │         │  │  (pdflatex)    │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         └──────────┼────────────────────────┘             │
                         │                    │                                      │
                         │              ┌─────▼─────┐                                │
                         │              │    END    │                                │
                         │              └───────────┘                                │
                         └──────────────────────────────────────────────────────────┘
```

## Detailed Agent Interaction Flow

```
Research Goal (user input)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 1: LITERATURE INGESTION                       │
│                                                      │
│   Seed & Expand (if enabled):                        │
│     ├── OpenAlex: top-cited paper -> Seed            │
│     ├── Semantic Scholar: 50 recommended + 20 cites  │
│     └── arXiv: 50 latest preprints                   │
│                                                      │
│   Keyword-based ingestion:                           │
│     ├── Semantic Scholar   (REST, up to 20 papers)   │
│     ├── OpenReview         (search, up to 20 papers) │
│     ├── PMLR               (HTML scrape, filtered)   │
│     └── CVF                (HTML scrape, filtered)   │
│   Deduplicate by normalized title                    │
│   Result: ~100-150 PaperRecord objects               │
│                                                      │
│   GapMiningService.identify_gaps(goal, papers)       │
│     └── LLM analyzes 80+ papers -> 8 GapItems       │
│         (impact_score, testability_score)             │
│                                                      │
│   Output: literature_review.md, gap_report.md        │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 2: SUPERVISOR LOOP (LLM-driven orchestration) │
│                                                      │
│  Step 0: Parse Research Plan (Section 3.2)           │
│  ┌─ LLM parses goal -> domain, criteria,       ─┐   │
│  │  constraints, preferences, key_terms,          │   │
│  │  success_criteria, anti_goals                  │   │
│  │  Stored in Context Memory                      │   │
│  └────────────────────────────────────────────────┘   │
│                                                      │
│  Each iteration:                                     │
│  0. Expert-in-the-Loop polling                       │
│  ┌─ Check for: feedback, injected hypotheses,  ─┐   │
│  │  goal refinement from /api/run/{id}/* endpoints│   │
│  └────────────────────────────────────────────────┘   │
│                                                      │
│  1. Calculate statistics                             │
│  ┌─ hypotheses_generated, reviewed, unreviewed, ─┐   │
│  │  tournament_matches, top_trueskill_mu,         │   │
│  │  avg_trueskill_sigma, iteration                │   │
│  └────────────────────────────────────────────────┘   │
│                                                      │
│  2. LLM decides tasks (dynamic scheduling)           │
│                                                      │
│  ┌─ GENERATE ──────────────────────────────────┐     │
│  │ GenerationAgent.run(goal, gaps, papers,     │     │
│  │   count, mode, meta_feedback, constraints)  │     │
│  │ • 4 modes: lit_exploration, simulated_debate│     │
│  │   assumption_identification, research_expansion│   │
│  │ • Generates 2x count, picks best count      │     │
│  │ • World-class prompts with CoT + rubrics    │     │
│  │ • Deduplicates by normalized title          │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ REFLECT ───────────────────────────────────┐     │
│  │ ReflectionAgent.run(hypothesis, papers)     │     │
│  │ For each PENDING hypothesis, 6 passes:      │     │
│  │   1. Initial review (quick screen)          │     │
│  │   2. Full review + negative knowledge       │     │
│  │      (searches for FAILED approaches)       │     │
│  │   3. Deep verification (assumption decomp.) │     │
│  │   4. Observation review (empirical check)   │     │
│  │   5. Simulation review (step-by-step sim.)  │     │
│  │   6. Recurrent/tournament review            │     │
│  │ Status: PENDING -> REVIEWED                 │     │
│  │ Known failures stored on hypothesis         │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ RANK ──────────────────────────────────────┐     │
│  │ 1. ProximityAgent: TF-IDF cosine similarity │     │
│  │ 2. RankingAgent.run_tournament():           │     │
│  │    • Smart matchmaking (most informative     │     │
│  │      pairs: high sigma, similar mu)          │     │
│  │    • Rich debate context: critique, evidence,│     │
│  │      known_failures, novelty_distance,       │     │
│  │      TrueSkill mu/sigma                      │     │
│  │    • Multi-turn debate (3 rounds) for top25% │     │
│  │    • Single-turn debate for others           │     │
│  │    • TrueSkill update (draw support):        │     │
│  │      mu, sigma updated per match             │     │
│  │    • Conservative ranking: mu - 3*sigma      │     │
│  │    • Legacy Elo also updated (backwards compat)│   │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ NOVELTY SCORING ──────────────────────────┐      │
│  │ compute_novelty_distances():               │      │
│  │   TF-IDF: hypothesis vs seed papers        │      │
│  │   novelty_distance = 1 - max_similarity    │      │
│  │ compute_composite_scores():                │      │
│  │   effective_alpha decays over iterations    │      │
│  │   composite = alpha*quality + (1-alpha)*nov │      │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ EVOLVE ────────────────────────────────────┐     │
│  │ EvolutionAgent.run(top 20% by TrueSkill)   │     │
│  │ Smart strategy selection (by weakness):     │     │
│  │   weak evidence -> grounding_enhancement    │     │
│  │   low feasibility -> feasibility_improvement│     │
│  │   low novelty -> out_of_box                 │     │
│  │   overcomplicated -> simplification         │     │
│  │   narrow scope -> combination               │     │
│  │   default -> inspiration                    │     │
│  │ Max 4 children per iteration                │     │
│  │ parent_id tracks lineage                    │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ CROSS-POLLINATION (iteration > 0) ────────┐     │
│  │ Supervisor abstracts problem structure      │     │
│  │ Identifies 3 unrelated fields               │     │
│  │ Generation agent produces 2 bridging hyps   │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ META-REVIEW ───────────────────────────────┐     │
│  │ MetaReviewAgent.run()                       │     │
│  │ • Summarizes recurring issues               │     │
│  │ • Generates prompt_feedback for next iter   │     │
│  │ • Creates research_overview                 │     │
│  │ • Identifies research contacts              │     │
│  │ • iteration++                               │     │
│  └──────────────────────────┬──────────────────┘     │
│                             │                        │
│          ┌──────────────────┴──────────────┐         │
│          │ Terminal conditions:            │         │
│          │ • iter >= max_iterations        │         │
│          │ • TrueSkill sigma < 2.0 (conv.)│         │
│          │ • LLM signals stop             │         │
│          │ • Elo convergence (top ~ avg)  │         │
│          │                                │         │
│          │ MET  -> proceed to Phase 3     │         │
│          │ !MET -> loop back              │         │
│          └─────────────────────────────────┘         │
└─────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 3: EXPERIMENT DESIGN (PI Agent + Committee)   │
│                                                      │
│  ExperimentDesigner.draft_protocol(hypothesis,       │
│    papers, gaps, reviews, meta_review, goal)         │
│    • 10-section research protocol in Markdown        │
│    • Domain-adaptive (biology/CS-ML/social science)  │
│    • Full research context: papers, gaps, reviews,   │
│      known failures, meta-review                     │
│    • Uses search tools for verification              │
│                                                      │
│  ReviewCommittee.review_protocol(protocol)           │
│    • Safety Officer (Gemini + Google Search)          │
│    • Logician (OpenAI, falls back to Claude)          │
│    • Clarity Critic (Claude)                          │
│    • Veto logic: ANY FAIL -> REJECTED                │
│    • Max 2 revision rounds                           │
│                                                      │
│  If rejected: PI revises based on committee feedback │
│  Protocol saved to run_dir/protocols/                │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 4: ADAPTIVE EXPERIMENT EXECUTION              │
│                                                      │
│  Thompson Sampling scheduler selects next hypothesis │
│    Sample from Beta(alpha, beta) posteriors           │
│    Pick highest -> allocate compute                  │
│                                                      │
│  CodingAgent.build_experiment_plan(hypothesis)       │
│    • Generates experiment.py (validated)             │
│    • Uses search tools for debugging                 │
│    • Benchmarks: cifar10, cifar100, svhn, stl10,     │
│      fashion_mnist, synthetic                        │
│    • Integrity: CLI flags, JSON output, no faking    │
│                                                      │
│  Cascading Verification:                             │
│    Phase I  (2 min):  Sanity check (synthetic, 1 seed)│
│    Phase II (10 min): Signal detection (real, 1 seed) │
│    Phase III (30 min): Full validation (3 seeds)      │
│    Phase IV (60 min): Robustness (5 seeds, ablations) │
│    Kill criteria at each phase gate                   │
│                                                      │
│  LabManagerAgent.execute()                           │
│    • Attach to pre-existing Lambda GPU instance      │
│    • Upload via SFTP (Paramiko)                      │
│    • Run: venv -> pip install -> python experiment    │
│    • Parse JSON metrics from stdout                  │
│    • Agentic self-debugging on crash (up to 3x)     │
│                                                      │
│  Thompson Sampling updates posteriors after each run  │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 5: STATISTICAL ANALYSIS                       │
│                                                      │
│  StatisticsEngine.analyze_hypothesis()               │
│    • Paired t-test / Wilcoxon signed-rank            │
│    • Bootstrap confidence intervals                  │
│    • Conformal prediction intervals (dist.-free)     │
│    • Multiple comparison correction (Holm-Bonferroni)│
│    • Effect size (Cohen's d)                         │
│    • Ablation decomposition                          │
│                                                      │
│  Output: StatisticalAnalysis per hypothesis          │
│    • ComparisonResult per (metric, baseline) pair    │
│    • Conformal lower/upper bounds                    │
│    • overall_significant flag                        │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 6: VERDICT TRIBUNAL                           │
│                                                      │
│  VerdictTribunalAgent.deliberate_batch()             │
│    • PROSECUTION AGENT (argues REFUTED):             │
│      Searches for counter-evidence, highlights       │
│      failed metrics, challenges statistical validity │
│    • DEFENSE AGENT (argues SUPPORTED):               │
│      Highlights positives, contextualizes failures,  │
│      cites supporting literature                     │
│    • JUDGE PANEL (3 independent LLMs):               │
│      Methodology expert, Domain expert, Stats expert │
│      Each votes independently                        │
│      Majority determines verdict                     │
│      Dissenting opinions recorded                    │
│                                                      │
│  Verdicts: SUPPORTED | REFUTED | PARTIAL | INCONCL.  │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 7: VISUALIZATION + PAPER + REPRODUCIBILITY    │
│                                                      │
│  VisualizationAgent.generate_figures()               │
│    • Comparison bar charts with error bars           │
│    • Ablation heatmaps                               │
│    • Conformal prediction bands                      │
│    • Publication-quality PDF, colorblind-safe         │
│                                                      │
│  PaperWriterAgent.write()                            │
│    • Pass 1: Outline                                 │
│    • Pass 2: Draft (3 candidates/section, TrueSkill) │
│    • Pass 3: Simulated peer review (3 AI reviewers)  │
│    • Pass 4: Revision (address all feedback)         │
│    • Pass 5: Polish (grammar, LaTeX formatting)      │
│    • BibTeX generation from cited PaperRecords       │
│                                                      │
│  ReproducibilityAgent.generate()                     │
│    • Dockerfile, requirements.txt, scripts           │
│    • expected_results.json, random_seeds.json        │
│    • README.md                                       │
│                                                      │
│  Compile PDF (pdflatex -> bibtex -> pdflatex x2)     │
│                                                      │
│  Output: paper/main.tex, main.pdf, figures/,         │
│          reproducibility/, analysis_report.md         │
└─────────────────────────────────────────────────────┘
```

## Data Flow Summary

```
User Goal
    |
    v
Papers (~150) --> Gaps (8) --> Research Plan Config
    |                              |
    v                              v
Supervisor Loop <-- Expert Input (feedback/hypotheses/goal)
    |
    |-- Generate (4 modes, tools) --> Hypotheses
    |-- Reflect (6 passes, negative knowledge) --> Reviews + known_failures
    |-- Proximity (TF-IDF) --> Similarity matrix
    |-- Rank (TrueSkill, smart matchmaking, rich context) --> mu/sigma scores
    |-- Novelty Scoring (TF-IDF vs corpus) --> novelty_distance, composite_score
    |-- Evolve (smart strategy selection) --> Child hypotheses
    |-- Cross-Pollinate (abstract -> 3 fields -> bridge) --> Bridging hypotheses
    |-- Meta-review --> Feedback to all agents
    |
    v
Top Hypothesis (by composite_score)
    |
    v
PI Agent Protocol (10 sections, domain-adaptive)
    |-- Review Committee (Safety/Logic/Clarity, veto logic)
    |-- Revision loop (max 2 rounds)
    |
    v
Thompson Sampling --> Cascading Execution (Phase I/II/III/IV)
    |
    v
Statistical Analysis (t-test, conformal, ablation)
    |
    v
Verdict Tribunal (prosecution/defense/3 judges)
    |
    v
Visualization (publication-quality figures)
    |
    v
Multi-Pass Paper (outline -> draft -> peer review -> revise -> polish)
    |
    v
Reproducibility Package (Docker, scripts, expected results)
    |
    v
Compile PDF --> Done
```

## LLM Provider Assignment

```
┌─────────────────────────────────────────────────────┐
│ 3 LLM Providers (LLMProvider ABC)                    │
│                                                      │
│  ClaudeProvider     GeminiProvider    OpenAIProvider  │
│  (Anthropic API)    (Google genai)    (OpenAI SDK)   │
│  tool_use loops     Google Search     function calls │
│  extended thinking  grounding         o1 reasoning   │
│                                                      │
│ Per-agent assignment via .env:                        │
│  GENERATION_LLM=claude                               │
│  REFLECTION_LLM=claude                               │
│  RANKING_LLM=claude                                  │
│  SUPERVISOR_LLM=claude                               │
│  ...                                                 │
│                                                      │
│ Review Committee uses ALL THREE:                     │
│  Safety Officer  -> Gemini (Google Search)            │
│  Logician        -> OpenAI (falls back to Claude)    │
│  Clarity Critic  -> Claude                           │
└─────────────────────────────────────────────────────┘
```
