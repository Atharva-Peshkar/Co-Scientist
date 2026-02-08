# Paper vs. Codebase Analysis — Co-Scientist

Reference: "Towards an AI Co-Scientist" (arXiv:2502.18864v1, Google, Feb 2025)

---

## System Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                            USER INPUT                                           │
│  Research goal in natural language (e.g., "Explore mechanisms of gene transfer") │
└──────────────────────────────────┬──────────────────────────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 1: INGEST            │
                    │                              │
                    │  Seed & Expand:              │
                    │   OpenAlex seed (top cited)  │
                    │   → S2 graph walk (50+20)    │
                    │   → arXiv breaking news      │
                    │                              │
                    │  Keyword ingestion:           │
                    │   arXiv + Semantic Scholar    │
                    │   + OpenReview + PMLR + CVF   │
                    │   + OpenAlex                  │
                    │                              │
                    │  → ~100 deduplicated papers   │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 2: MINE GAPS         │
                    │                              │
                    │  LLM reads 80 paper abstracts│
                    │  → identifies 8 research gaps│
                    │  → literature_review.md      │
                    │  → gap_report.md             │
                    └──────────────┬──────────────┘
                                   │
  ┌────────────────────────────────▼────────────────────────────────┐
  │            STAGE 3: SUPERVISOR LOOP                             │
  │                                                                 │
  │  Supervisor LLM dynamically schedules agents each iteration:    │
  │                                                                 │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  GENERATION AGENT (4 modes, with tools)                 │    │
  │  │   ├─ Literature Exploration (search → read → generate)  │    │
  │  │   ├─ Simulated Debate (Proponent vs Critic, N rounds)   │    │
  │  │   ├─ Assumption Identification (chain-of-thought)       │    │
  │  │   └─ Research Expansion (adjacent fields + meta-review) │    │
  │  └──────────────────────────┬──────────────────────────────┘    │
  │                             ▼                                   │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  REFLECTION AGENT (6 sequential passes)                 │    │
  │  │   Pass 1: Initial Review (no tools — quick screen)      │    │
  │  │   Pass 2: Full Review + Negative Knowledge (WITH tools) │    │
  │  │   Pass 3: Deep Verification (WITH tools)                │    │
  │  │   Pass 4: Observation Review (WITH tools)               │    │
  │  │   Pass 5: Simulation Review (no tools)                  │    │
  │  │   Pass 6: Recurrent/Tournament Review (no tools)        │    │
  │  └──────────────────────────┬──────────────────────────────┘    │
  │                             ▼                                   │
  │  ┌──────────────────┐  ┌───────────────────────────────────┐    │
  │  │  PROXIMITY AGENT │→│  RANKING AGENT (TrueSkill)        │    │
  │  │  TF-IDF cosine   │  │   Smart matchmaking:              │    │
  │  │  similarity      │  │   50% quality + 30% prox + 20% σ  │    │
  │  └──────────────────┘  │   Draw support (10%)              │    │
  │                        │   Conservative: μ - 3σ            │    │
  │                        └───────────────┬───────────────────┘    │
  │                                        ▼                        │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  EVOLUTION AGENT (6 strategies, with tools)             │    │
  │  │   ├─ Grounding Enhancement (WITH tools)                 │    │
  │  │   ├─ Feasibility Improvement (WITH tools)               │    │
  │  │   ├─ Inspiration (no tools)                             │    │
  │  │   ├─ Combination (no tools)                             │    │
  │  │   ├─ Simplification (no tools)                          │    │
  │  │   └─ Out-of-box Thinking (WITH tools)                   │    │
  │  └──────────────────────────┬──────────────────────────────┘    │
  │                             ▼                                   │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  META-REVIEW AGENT (4 tasks)                            │    │
  │  │   1. Critique synthesis → recurring issues              │    │
  │  │   2. Prompt feedback → appended to ALL agents           │    │
  │  │   3. Research overview (WITH tools) → field survey      │    │
  │  │   4. Research contacts → domain experts                 │    │
  │  └──────────────────────────┬──────────────────────────────┘    │
  │                             ▼                                   │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  NOVELTY SCORING (Devil's Advocate)                     │    │
  │  │   Semantic distance from seed corpus                    │    │
  │  │   Composite: α * quality + (1-α) * novelty              │    │
  │  │   α configurable: 0.8 (conservative) → 0.3 (adventurous)│   │
  │  └──────────────────────────┬──────────────────────────────┘    │
  │                             ▼                                   │
  │  ┌─────────────────────────────────────────────────────────┐    │
  │  │  CROSS-POLLINATION (The Stranger)                       │    │
  │  │   Supervisor LLM abstracts problem structure            │    │
  │  │   → searches 3 unrelated fields                         │    │
  │  │   → generates bridging hypotheses                       │    │
  │  └─────────────────────────────────────────────────────────┘    │
  │                                                                 │
  │  Context Memory: meta-review feedback → all agent prompts       │
  │  Terminal: max iterations OR TrueSkill σ converged OR LLM stop  │
  └────────────────────────────────┬────────────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │   STAGE 4: EXPERIMENT DESIGN │
                    │   (PI Agent + Committee)     │
                    │                              │
                    │  ExperimentDesigner:          │
                    │   Full 10-section protocol    │
                    │   (Abstract → References)     │
                    │   Domain-adaptive (bio/CS/SS) │
                    │   Uses full research context  │
                    │                              │
                    │  ReviewCommittee (3 models):  │
                    │   Safety (Gemini+search)      │
                    │   Logic (OpenAI/Claude)       │
                    │   Clarity (Claude)            │
                    │   Max 2 revision rounds       │
                    │                              │
                    │  → protocols/{id}_protocol.md │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  STAGE 5+: (Co-founder code) │
                    │   code_and_execute (Lambda)   │
                    │   → analyze (verdicts)        │
                    │   → write_paper (LaTeX)       │
                    │   → compile_pdf               │
                    └──────────────────────────────┘
```

---

## Comprehensive Comparison: Our System vs. Google's Paper

### Where We Are BETTER Than The Paper

| Feature | Paper | Us | Why Better |
|---------|-------|-----|-----------|
| **Ranking: TrueSkill** | Elo (single number, K=32, no draws, no uncertainty tracking) | TrueSkill μ+σ with draw support, conservative μ-3σ, smart matchmaking (50% quality + 30% proximity + 20% uncertainty reduction) | Converges faster, tracks confidence, handles "both valid" debates, penalizes lucky wins |
| **Novelty scoring** | No explicit novelty metric — TrueSkill/Elo optimizes for "wins debates" which biases toward safe ideas | Devil's Advocate: semantic distance from seed corpus, composite α-blended score, configurable 0.3-0.8 | Prevents convergence on boring consensus ideas; user tunes risk appetite |
| **Negative knowledge** | Not described | Reflection Pass 2 explicitly searches for failed approaches, stores `known_failures` on hypotheses | Prevents repeating dead-end experiments |
| **Cross-pollination** | Not described | Supervisor abstracts problem structure → searches 3 unrelated fields → generates bridging hypotheses | Forces lateral discovery — where breakthrough insights come from |
| **Literature discovery** | Keyword-based Google Search | Seed & Expand (OpenAlex seed → S2 graph walk → arXiv news) + 6 keyword sources (arXiv, S2, OpenReview, PMLR, CVF, OpenAlex) | Citation graph finds papers that MATTER, not keyword matches. ~100 papers vs unknown |
| **Multi-LLM** | Gemini 2.0 only | Claude + Gemini + OpenAI, configurable per-agent. Claude for deep reasoning, Gemini for Google Search, OpenAI for logic review | Not locked to one provider; best model for each task |
| **Structured academic search** | Google Search returns web pages | Dedicated APIs: S2 (abstracts, citations, graph), arXiv (preprints), OpenAlex (250M+ works) | Structured metadata, citation counts, PDF links — not raw web results |
| **Full-text PDF reading** | Gemini reads PDFs natively in context window | pdfplumber extracts text → feeds to any LLM via tool_use | Works with all 3 providers, not just Gemini |
| **Experiment design output** | Not in paper (paper focuses on hypothesis generation) | 10-section research protocol document (Abstract→References) with domain-adaptive methods, committee review | Complete blueprint for downstream tasks |
| **Multi-model review committee** | Not in paper | 3-model parallel review (Safety/Logic/Clarity) with veto logic, graceful degradation | Multiple perspectives catch different failure modes |
| **Experiment execution** | Not in paper | Lambda GPU: code gen → SSH upload → benchmark execution → verdict engine | End-to-end: hypotheses → code → results → paper |
| **Automated paper writing** | Not in paper | LaTeX Jinja2 template → pdflatex compilation | Fully automated research paper output |

### Where We MATCH The Paper

| Feature | Paper Section | Our Implementation |
|---------|-------------|-------------------|
| Generation: 4 modes (lit exploration, debate, assumptions, expansion) | 3.3.1 | All 4 modes with tool access |
| Reflection: 6 sequential passes | 3.3.2 | 6 separate LLM calls, passes 2-4 with tools |
| Ranking: Proximity-aware pairing | 3.3.3 | TF-IDF + cosine similarity for pair selection |
| Ranking: Multi-turn debate for top hypotheses | 3.3.3 | Top 25% get 3-round debates |
| Evolution: 6 strategies | 3.3.5 | All 6 with tool access for grounding/out-of-box |
| Meta-review: Feedback → all agents | 3.3.6 | ContextMemory prepends feedback to all agent prompts |
| Meta-review: Research overview | 3.3.6 | Task 3 with web search |
| Meta-review: Research contacts | 3.3.6 | Task 4 identifies domain experts |
| Supervisor: Dynamic task scheduling | 3.1 | LLM-driven with statistics, convergence detection |
| Context memory | 3.1 | Persistent shared memory with JSON serialization |
| Tool use: Web search primary tool | 3.5 | DuckDuckGo + Gemini Google Search + S2 + arXiv + OpenAlex |

### Where The Paper Is BETTER (What Still Needs Improvement)

| Feature | Paper | Us | Gap | Priority |
|---------|-------|-----|-----|----------|
| **Research plan configuration** | LLM parses goal → structured config with evaluation criteria, preferences, constraints (Sec 3.2) | Raw goal string passed through | The paper's agents receive structured evaluation criteria; ours receive raw text | **High** |
| **Prompt engineering** | Appendix shows highly detailed, tuned prompts (Figures A.1-A.8) | Functional but generic prompts | Prompt quality directly determines hypothesis quality | **High** |
| **Expert-in-the-loop** | Scientists can refine goal, add hypotheses, provide manual reviews mid-run (Sec 3.4) | Batch pipeline — no mid-run interaction | Scientists can't redirect the system when it goes off-track | **High** |
| **Richer debate context** | Not explicitly described but implied by tournament system | `judge_pair()` only sees title/description/proposal/scores, ignores critique, evidence, reviews | Ranking decisions are made with incomplete information | **Medium** |
| **Smart evolution selection** | Supervisor analyzes methodology effectiveness (Sec 3.1, p.9) | Round-robin `idx % 6` — doesn't match strategy to weakness | A hypothesis with grounding issues should get grounding_enhancement, not simplification | **Medium** |
| **Safety evaluation** | 1200 adversarial examples tested, all passed (Sec 4.4) | Reflection Pass 1 checks safety, committee has safety reviewer | No dedicated adversarial testing framework | **Low** |
| **Private repository search** | Scientists can provide own PDFs (Sec 3.5) | Not implemented | Limits use in proprietary research contexts | **Low** |
| **Wet-lab validation** | End-to-end validation in 3 biomedical areas with actual experiments (Sec 4.5) | Automated GPU experiments only | We haven't validated with real wet-lab experiments | **Aspirational** |

---

## Architecture Summary

| Component | Paper (Google) | Our System |
|-----------|---------------|------------|
| LLM | Gemini 2.0 (single provider) | Claude + Gemini + OpenAI (3 providers, per-agent configurable) |
| Ranking | Elo (K=32, no draws) | TrueSkill (μ+σ, draws, conservative μ-3σ, smart matchmaking) |
| Literature | Google Search (keyword) | Seed & Expand (graph) + 6 keyword sources + DuckDuckGo |
| Novelty control | None | Devil's Advocate (α-blended composite score, configurable) |
| Negative knowledge | None | Reflection extracts failed approaches, stored on hypotheses |
| Cross-pollination | None | Supervisor abstracts structure → searches adjacent fields |
| Experiment design | None | 10-section protocol + 3-model committee review |
| Experiment execution | None (paper is hypothesis-focused) | Lambda GPU + code gen + verdict engine |
| Paper writing | None | LaTeX Jinja2 + pdflatex |
| Frontend | Chat interface (described) | React + Vite + Tailwind + WebSocket live logs |

---

## What To Build Next (Priority Order)

1. **Research plan configuration** — LLM parses goal → structured evaluation criteria. Every agent receives this instead of raw string.
2. **Richer debate context in ranking** — feed critique, evidence, known_failures into judge_pair()
3. **Smart evolution strategy selection** — match strategy to hypothesis weakness from review
4. **Expert-in-the-loop** — WebSocket API for mid-run feedback, hypothesis injection, goal refinement
5. **Prompt tuning** — study paper's Appendix prompts, improve each agent's system prompt
