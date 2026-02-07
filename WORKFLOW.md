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
                         │  REST endpoints + WebSocket log broadcasting            │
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
                         │         │     ITERATIVE LOOP (N iterations)     │        │
                         │         │                                       │        │
                         │         │  ┌──────────┐    ┌──────────────┐     │        │
                         │         │  │ GENERATE │───▶│   REFLECT    │     │        │
                         │         │  │(hypotheses│    │(6-pass review│     │        │
                         │         │  │ from LLM) │    │ per hyp.)   │     │        │
                         │         │  └──────────┘    └──────┬───────┘     │        │
                         │         │                         │             │        │
                         │         │  ┌──────────┐    ┌──────▼───────┐     │        │
                         │         │  │  EVOLVE  │◀───│    RANK      │     │        │
                         │         │  │ (breed   │    │(Elo tourney  │     │        │
                         │         │  │ children)│    │+ TF-IDF prox)│     │        │
                         │         │  └────┬─────┘    └──────────────┘     │        │
                         │         │       │                               │        │
                         │         │  ┌────▼──────────┐                    │        │
                         │         │  │  META-REVIEW  │──┐ iteration++    │        │
                         │         │  │  (feedback)   │  │                 │        │
                         │         │  └───────────────┘  │                 │        │
                         │         │       ▲             │                 │        │
                         │         │       └─────────────┘ if iter < max  │        │
                         │         └──────────────────────────────────────┘        │
                         │                        │ if iter >= max                  │
                         │         ┌──────────────▼───────────────────┐             │
                         │         │      POST-LOOP PIPELINE          │             │
                         │         │                                   │             │
                         │         │  ┌────────────────┐               │             │
                         │         │  │ CODE & EXECUTE │               │             │
                         │         │  │ (gen code, SSH │               │             │
                         │         │  │  to Lambda GPU)│               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │    ANALYZE     │               │             │
                         │         │  │  (verdicts:    │               │             │
                         │         │  │  SUPPORTED/    │               │             │
                         │         │  │  REFUTED/      │               │             │
                         │         │  │  INCONCLUSIVE) │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │  WRITE PAPER   │               │             │
                         │         │  │ (LaTeX+Jinja2) │               │             │
                         │         │  └───────┬────────┘               │             │
                         │         │          │                        │             │
                         │         │  ┌───────▼────────┐               │             │
                         │         │  │  COMPILE PDF   │               │             │
                         │         │  │  (remote)      │               │             │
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
│   ResearchIngestionService.ingest(goal)              │
│     ├── arXiv API         (XML, up to 20 papers)     │
│     ├── Semantic Scholar   (REST, up to 20 papers)   │
│     ├── OpenReview         (search, up to 20 papers) │
│     ├── PMLR               (HTML scrape, filtered)   │
│     └── CVF                (HTML scrape, filtered)   │
│   Deduplicate by (title, source)                     │
│   Result: ~60-100 PaperRecord objects                │
│                                                      │
│   GapMiningService.identify_gaps(goal, papers)       │
│     └── LLM analyzes 80 papers → 8 GapItems         │
│         (impact_score, testability_score)             │
│                                                      │
│   Output: literature_review.md, gap_report.md        │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 2: ITERATIVE HYPOTHESIS REFINEMENT            │
│ (repeats for max_iterations, default 3)             │
│                                                      │
│  ┌─ GENERATE ──────────────────────────────────┐     │
│  │ GenerationAgent.run(goal, gaps, papers,     │     │
│  │   count=5, meta_feedback, existing_titles)  │     │
│  │ • Generates 2x count, picks best count      │     │
│  │ • Deduplicates by normalized title          │     │
│  │ • Each hypothesis has evidence, scores      │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ REFLECT ───────────────────────────────────┐     │
│  │ ReflectionAgent.run(hypothesis, papers)     │     │
│  │ For each PENDING hypothesis, 6 passes:      │     │
│  │   1. Initial review (quick screen)          │     │
│  │   2. Full review (comprehensive)            │     │
│  │   3. Deep verification (assumption decomp.) │     │
│  │   4. Observation review (empirical check)   │     │
│  │   5. Simulation review (step-by-step sim.)  │     │
│  │   6. Recurrent/tournament review            │     │
│  │ Status: PENDING → REVIEWED                  │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ RANK ──────────────────────────────────────┐     │
│  │ 1. ProximityAgent: TF-IDF cosine similarity │     │
│  │ 2. RankingAgent.run_tournament():           │     │
│  │    • Proximity-aware pair sampling          │     │
│  │      (65% rank + 35% recency + 5% base)    │     │
│  │    • Multi-turn debate (3 rounds) for top25%│     │
│  │    • Single-turn debate for others          │     │
│  │    • Elo update: K=32, formula:             │     │
│  │      E_a = 1/(1+10^((R_b-R_a)/400))        │     │
│  │      Δ = K*(S_a - E_a)                      │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ EVOLVE ────────────────────────────────────┐     │
│  │ EvolutionAgent.run(top 20% by Elo)          │     │
│  │ Strategies (round-robin):                   │     │
│  │   • grounding_enhancement                   │     │
│  │   • feasibility_improvement                 │     │
│  │   • combination                             │     │
│  │   • simplification                          │     │
│  │   • divergent_idea                          │     │
│  │ Max 4 children per iteration                │     │
│  │ parent_id tracks lineage                    │     │
│  └──────────────────────────┬──────────────────┘     │
│                             ▼                        │
│  ┌─ META-REVIEW ───────────────────────────────┐     │
│  │ MetaReviewAgent.run()                       │     │
│  │ • Summarizes recurring issues               │     │
│  │ • Generates prompt_feedback for next iter   │     │
│  │ • Creates research_overview                 │     │
│  │ • iteration++                               │     │
│  └──────────────────────────┬──────────────────┘     │
│                             │                        │
│          ┌──────────────────┴──────────────┐         │
│          │ iter < max?                     │         │
│          │ YES → loop back to GENERATE     │         │
│          │ NO  → proceed to Phase 3        │         │
│          └─────────────────────────────────┘         │
└─────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 3: EXPERIMENT EXECUTION                       │
│                                                      │
│  CodingAgent.build_experiment_plan(hypothesis)       │
│    • Generates experiment.py (8 attempts, validated) │
│    • Benchmarks: cifar10, cifar100, svhn, stl10,     │
│      fashion_mnist, synthetic                        │
│    • Baselines: candidate, small_cnn, resnet18_small,│
│      mobilenetv2_tiny                                │
│    • Integrity: CLI flags, JSON output, no faking    │
│                                                      │
│  LabManagerAgent.execute(hypothesis, workspace)      │
│    • Attach to pre-existing Lambda GPU instance      │
│    • Upload via SFTP (Paramiko)                      │
│    • Run: venv → pip install → python run_benchmarks │
│    • Parse JSON metrics from stdout                  │
│    • 45-minute timeout                               │
└─────────────────────────┬───────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────┐
│ PHASE 4: ANALYSIS & PAPER                           │
│                                                      │
│  VerdictEngine.evaluate(hypotheses, runs)            │
│    • LLM judges: SUPPORTED / REFUTED / INCONCLUSIVE │
│    • Confidence calibration:                         │
│      final = 0.7*raw_model + 0.3*health_score        │
│      health degrades for: failed runs, no metrics,   │
│      NaN/inf values, stderr errors, empty stdout     │
│                                                      │
│  PaperWriterAgent.write(goal, papers, hypotheses)    │
│    • Jinja2 LaTeX template rendering                 │
│    • Sections: Abstract, Intro, Related Work,        │
│      Methodology, Hypotheses, Setup, Results,        │
│      Verdict Summary, Conclusion                     │
│                                                      │
│  Compile PDF (pdflatex, 2 passes on Lambda)          │
│                                                      │
│  Output: paper/main.tex, main.pdf                    │
│          analysis_report.md, state.json              │
└─────────────────────────────────────────────────────┘
```

## Data Flow Summary

```
User Goal ──▶ Papers ──▶ Gaps ──▶ Hypotheses ──▶ Reviews ──▶ Elo Scores
                                       │                         │
                                       ◀──── Evolution ◀─────────┘
                                       │
                                       ▼
                              Experiment Plans ──▶ GPU Runs ──▶ Verdicts ──▶ Paper (PDF)
```
