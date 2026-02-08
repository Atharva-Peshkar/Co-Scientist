# Co-Scientist Product Specification

## What Is This System?

An AI co-scientist where **LLMs (Claude, Gemini, and/or OpenAI) do ALL the intellectual work**: searching literature, generating hypotheses, debating ideas, reviewing for correctness, ranking by quality, evolving better ideas, and synthesizing research overviews. Each "agent" is an LLM given a specialized role and tools. There is no hard-coded logic doing the science -- the LLM reasons, searches, and decides at every step.

---

## How Every Agent Uses the LLM

**This is the critical point.** Every agent = an LLM call with a specialized system prompt + tools. The LLM does the thinking:

| Agent | What the LLM does | Tools the LLM can call |
|-------|-------------------|----------------------|
| **Supervisor** | LLM looks at system statistics, parses the research goal into a structured plan, polls for expert input, decides what to do next, and triggers cross-pollination | None (pure reasoning) |
| **Generation** | LLM searches the web for papers, reads them, reasons about gaps, and WRITES novel hypotheses grounded in literature. 4 modes: lit exploration, debate, assumptions, expansion | web_search, academic_search, read_paper_pdf |
| **Reflection** | LLM searches for evidence for/against a hypothesis, decomposes it into assumptions, checks each one, searches for FAILED approaches (negative knowledge), WRITES a structured review | web_search, academic_search, read_paper_pdf |
| **Ranking** | LLM reads two hypotheses side-by-side (with full context: critique, evidence, known failures, TrueSkill, novelty distance) and JUDGES which is better. Draw support. TrueSkill replaces Elo. | None (pure reasoning) |
| **Novelty** | No LLM -- pure TF-IDF math to compute semantic distance from seed corpus. Composite score: alpha * quality + (1-alpha) * novelty | None |
| **Evolution** | LLM reads a top hypothesis + its critique, analyzes weaknesses to select the right strategy, searches for ways to improve it, WRITES a better child hypothesis | web_search, academic_search, read_paper_pdf |
| **Meta-review** | LLM reads all reviews and tournament results, WRITES feedback for other agents + a research overview mapping the field | web_search, academic_search |
| **Experiment Designer** | LLM reads the winning hypothesis + full research context, WRITES a comprehensive 10-section research protocol (domain-adaptive) | web_search, academic_search, read_paper_pdf |
| **Review Committee** | 3 LLMs in parallel (Gemini/OpenAI/Claude) review the protocol for safety, logic, and clarity. Veto logic. | web_search (Safety Officer only) |
| **Proximity** | No LLM -- pure TF-IDF math to compute hypothesis similarity | None |
| **Gap Mining** | LLM reads 100+ paper abstracts and IDENTIFIES unresolved research gaps | web_search, academic_search |

**"Agent" = LLM + system prompt + tools.** The LLM IS the agent. There is no separate logic.

---

## How Paper Search Works (Two Layers)

**Layer 1: Initial Corpus (Seed & Expand -- runs once at start)**
Automated API calls (no LLM) build a starting library of ~100-150 papers:
1. OpenAlex: find top-cited paper -> the "Seed"
2. Semantic Scholar: 50 recommended papers + 20 influential citations of the Seed (graph walk)
3. arXiv: 50 latest preprints (breaking news, last 48h)
4. Existing sources: Semantic Scholar keyword, OpenReview, PMLR, CVF
5. Deduplicate -> ~100-150 papers with titles, abstracts, authors, PDF links

**Layer 2: Agent-Driven Search (runs during every agent call)**
When the Generation agent is creating a hypothesis about "capsid protein interactions", the LLM can:
- Call `academic_search("capsid protein binding mechanisms")` -> get 10 more specific papers
- Call `read_paper_pdf("https://arxiv.org/pdf/...")` -> read the full text of a relevant paper
- Call `web_search("capsid-forming PICIs 2024 breakthrough")` -> find recent non-academic results

The LLM decides what to search for based on what it's working on. Each agent can search independently.

---

## Section-by-Section Paper Mapping

### Section 3.1: System Overview (4 components)

| Paper Component | Paper Reference | Our Implementation | Status |
|----------------|----------------|-------------------|--------|
| Natural language interface | "Scientists interact via natural language" | React chat UI + FastAPI backend | **Implemented** |
| Asynchronous task framework | "Supervisor agent manages worker task queue" | SupervisorAgent with LLM-driven task scheduling, research plan parsing, expert-in-the-loop polling, cross-pollination | **Implemented** |
| Specialized agents | "Generation, Reflection, Ranking, Evolution, Proximity, Meta-review" | All 6 agents + Novelty + Experiment Designer + Review Committee. Full tool access, 4 gen modes, 6 reflection passes, smart evolution | **Implemented** |
| Context memory | "Persistent context memory to store and retrieve states" | ContextMemory with shared keys: meta-review feedback, research plan, cross-pollination abstraction, expert input. Accessible to all agents. | **Implemented** |

### Section 3.2: Research Goal -> Research Plan Configuration

| Paper | Our Implementation | Status |
|-------|-------------------|--------|
| "The system parses the goal to derive a research plan configuration -- preferences, attributes, constraints, evaluation criteria" | Supervisor LLM acts as "Chief Research Architect", parses goal into: domain, evaluation_criteria, constraints, preferences, key_terms, success_criteria, anti_goals. Stored in context memory, read by all agents. | **Implemented** |

### Section 3.3.1: Generation Agent (4 Modes)

| Mode | Paper Description | Our Implementation | Status |
|------|------------------|-------------------|--------|
| Literature Exploration | "Iteratively searches the web, retrieves and reads relevant articles" | LLM receives paper corpus + searches beyond it with tools. World-class prompt with expert persona + anti-hallucination | **Implemented** |
| Simulated Debate | "Self-critique and self-play techniques" | LLM generates initial hypothesis, takes Critic role (with tools), then Proponent role. Configurable debate rounds. | **Implemented** |
| Assumption Identification | "Identifies testable intermediate assumptions" | LLM reasons about goal, identifies chains of conditional assumptions, aggregates into testable hypotheses | **Implemented** |
| Research Expansion | "Reviews existing hypotheses and research overview to identify unexplored areas" | LLM reads meta-review + existing hypotheses, searches adjacent fields. Cross-pollination context injected. | **Implemented** |

### Section 3.3.2: Reflection Agent (6 Sequential Passes)

| Pass | LLM's Job | Uses Search Tools? | Status |
|------|-----------|-------------------|--------|
| 1. Initial Review | Quick screening for correctness, quality, novelty, safety | No | **Implemented** |
| 2. Full Review | **Searches for related papers AND failed approaches (negative knowledge)**. Checks novelty against real literature. | **Yes** -- academic_search, web_search | **Implemented** |
| 3. Deep Verification | Decomposes hypothesis into sub-assumptions, searches evidence for each | **Yes** -- academic_search, read_paper_pdf | **Implemented** |
| 4. Observation Review | Searches for existing experimental results this should explain | **Yes** -- academic_search | **Implemented** |
| 5. Simulation Review | Thought experiment: what happens at each step? What could go wrong? | No | **Implemented** |
| 6. Recurrent Review | Reads tournament history + all prior reviews, gives final assessment | No | **Implemented** |

Each pass is a separate LLM call. Each builds on prior passes. Pass 2 now extracts negative knowledge (known_failures).

### Section 3.3.3: Ranking Agent

| Paper | Our Implementation | Status |
|-------|-------------------|--------|
| "Elo-based tournament with pairwise comparisons" | **TrueSkill replaces Elo.** mu + sigma Gaussian model. Draw support. Conservative ranking (mu - 3*sigma). Smart matchmaking (most informative pair). Richer debate context (critique, evidence, known failures, novelty distance). | **Implemented (better than paper)** |

### Section 3.3.4: Proximity Agent

| Paper | Our Implementation | Status |
|-------|-------------------|--------|
| "Computes similarity between hypotheses, builds proximity graph" | TF-IDF vectors + cosine similarity. No LLM needed. | **Implemented** |

### Section 3.3.5: Evolution Agent (6 Strategies)

| Strategy | LLM's Job | Uses Search? | Strategy Selection | Status |
|----------|-----------|-------------|-------------------|--------|
| Grounding Enhancement | Searches for papers to strengthen hypothesis, writes improved child | **Yes** | Selected when review flags weak evidence | **Implemented** |
| Feasibility Improvement | Reads critique, identifies practical problems, rewrites to fix | **Yes** | Selected when review flags impracticality | **Implemented** |
| Inspiration | Reads multiple top hypotheses, creates new ones combining insights | No | Default creative exploration | **Implemented** |
| Combination | Reads 2-3 top hypotheses and merges their best ideas | No | Selected when review flags narrow scope | **Implemented** |
| Simplification | Strips complexity while preserving core insight | No | Selected when review flags overcomplexity | **Implemented** |
| Out-of-box Thinking | Deliberately searches unrelated fields for divergent ideas | **Yes** | Selected when review flags low novelty | **Implemented** |

**Smart strategy selection:** evolution agent analyzes the parent's review to identify its primary weakness, then picks the strategy that addresses it (not round-robin).

### Section 3.3.6: Meta-Review Agent (4 Tasks)

| Task | Our Implementation | Status |
|------|-------------------|--------|
| Critique synthesis | Reads all reviews + tournament results, identifies recurring issues | **Implemented** |
| Prompt feedback generation | Writes guidance appended to ALL agent prompts next iteration | **Implemented** |
| Research overview | Searches for survey papers, maps knowledge boundaries | **Implemented** |
| Research contacts | Identifies domain experts from literature | **Implemented** |

### Section 3.1 (cont.): Supervisor Agent

| Paper | Our Implementation | Status |
|-------|-------------------|--------|
| "Manages the worker task queue, assigns specialized agents, allocates resources" | Full LLM-driven orchestration: research plan parsing (Section 3.2), expert-in-the-loop polling, dynamic task scheduling, novelty scoring, cross-pollination, terminal condition detection (max iterations, TrueSkill convergence, LLM stop signal) | **Implemented** |

### Section 3.1 (cont.): Context Memory

| Paper | Our Implementation | Status |
|-------|-------------------|--------|
| "Persistent context memory to store and retrieve states" | ContextMemory with 10+ keys: meta-review feedback, research plan, cross-pollination abstraction, expert input, supervisor stats, Thompson state, protocol rejection feedback. All agents read from it. Persisted as JSON. | **Implemented** |

### Section 3.5: Tool Use

| Tool | Paper's Tool | Our Implementation | Status |
|------|-------------|-------------------|--------|
| Web search | Google Search (via Gemini) | DuckDuckGo (free, no API key) + Gemini Google Search (when Gemini provider used) | **Implemented** |
| Academic search | Web search results | Semantic Scholar API + arXiv API + OpenAlex API (**better than paper**) | **Implemented** |
| PDF reading | Gemini reads PDFs natively | pdfplumber extracts text -> feeds to LLM | **Implemented** |
| Citation graph | Not described | Semantic Scholar recommended papers + influential citations (**better than paper**) | **Implemented** |
| Seed discovery | Not described | OpenAlex top-cited paper -> graph expansion (**better than paper**) | **Implemented** |

---

## Where We Match The Paper Exactly

| Component | Paper Section | Status |
|-----------|-------------|--------|
| TrueSkill tournament with proximity-aware pairing + draw support | 3.3.3 | **Implemented (upgraded from Elo)** |
| Multi-turn debate (3 rounds) for top-25% hypotheses | 3.3.3 | **Implemented** |
| Single-turn comparison for others | 3.3.3 | **Implemented** |
| TF-IDF proximity graph | 3.3.4 | **Implemented** |
| Rank + recency weighting for pair selection | 3.3.3 | **Implemented** |
| Evolution creates new hypotheses (never modifies parents) | 3.3.5 | **Implemented** |
| Meta-review feedback appended to ALL agent prompts | 3.3.6 | **Implemented** |
| Research plan configuration from goal | 3.2 | **Implemented** |
| 4 generation modes (lit, debate, assumptions, expansion) | 3.3.1 | **Implemented** |
| 6 sequential reflection passes with tools | 3.3.2 | **Implemented** |
| 6 evolution strategies with tool access | 3.3.5 | **Implemented** |
| LLM-driven supervisor (dynamic task scheduling) | 3.1 | **Implemented** |
| Context memory accessible to all agents | 3.1 | **Implemented** |

## Where We Are Better Than The Paper

| Our Advantage | What the Paper Does | What We Do | Why It's Better |
|--------------|--------------------|-----------|--------------  |
| **TrueSkill** | Elo (no uncertainty, no draws) | TrueSkill with mu/sigma, draw support, conservative ranking, smart matchmaking | Tracks confidence in ratings, faster convergence, prevents position bias |
| **Novelty Gap Scoring** | No mechanism to fight convergence bias | Composite score: alpha * quality + (1-alpha) * novelty. Alpha decays over iterations. | Prevents "safe" ideas from dominating; balances exploration/exploitation |
| **Negative Knowledge** | No memory of failures | Reflection Pass 2 searches for failed approaches, stores as known_failures | Avoids repeating mistakes; enriches experiment design limitations |
| **Cross-Pollination** | All hypotheses from same field | Supervisor abstracts problem, searches 3 unrelated fields, generates bridging hypotheses | Enables breakthrough discoveries from interdisciplinary connections |
| **Expert-in-the-Loop** | No mid-run scientist interaction | 3 API endpoints: feedback, hypothesis injection, goal refinement | Scientists can steer the system in real-time |
| **Smart Evolution** | Round-robin strategy assignment | Weakness analysis from reviews -> targeted strategy selection | Each hypothesis gets the improvement it actually needs |
| **3-Model Review Committee** | No protocol review | Gemini (safety) + OpenAI (logic) + Claude (clarity) with veto | Multi-perspective review catches more issues |
| **PI Agent Protocols** | No research protocols | 10-section domain-adaptive documents with full research context | Complete experimental blueprint for execution |
| **Seed & Expand** | Keyword-based Google Search | Find top-cited paper (OpenAlex) -> walk citation graph (Semantic Scholar) -> get recommended papers | Finds papers that MATTER based on citation importance |
| **Multi-LLM** | Gemini 2.0 only | Claude + Gemini + OpenAI -- user chooses per agent | Best of each: Claude for reasoning, Gemini for search, OpenAI for logic review |
| **Structured academic search** | Google Search returns web pages | Semantic Scholar returns structured data: title, abstract, authors, citation count, PDF link | Academic-quality results vs generic web results |
| **World-class prompts** | Standard prompts | 30+ prompts with CoT, expert personas, rubrics, anti-hallucination guards | Dramatically better LLM output quality |
| **Experiment execution** | Not in paper (focuses on hypothesis generation) | Lambda GPU execution, automated benchmarks, cascading verification, Thompson Sampling | End-to-end: hypotheses -> code -> execution -> verdict -> paper |
| **Automated paper writing** | Not in paper | Multi-pass LaTeX generation + simulated peer review + PDF compilation | Fully automated publication-quality output |

---

## Multi-LLM: Why Claude, Gemini, AND OpenAI

| Capability | Claude | Gemini | OpenAI |
|-----------|--------|--------|--------|
| Extended thinking (deep reasoning) | Yes (Opus models) | No | Yes (o1 models) |
| Native Google Search | No | **Yes** (built into Gemini API) | No |
| Tool use (agent loops) | Yes (Anthropic tool_use) | Yes (function calling) | Yes (function calling) |
| JSON structured output | Good (with schema hints) | Good (with response schema) | Good (with function calling) |
| Context window | 200K tokens | 1M+ tokens (Gemini 2.0) | 128K tokens |
| Cost for flash/fast model | ~$3/M tokens (Sonnet) | ~$0.10/M tokens (2.0 Flash) | ~$2.50/M tokens (GPT-4o) |

**Architecture:** `LLMProvider` abstract class. `ClaudeProvider`, `GeminiProvider`, and `OpenAIProvider` all implement it. Every agent takes an `LLMProvider` -- it doesn't know or care which LLM is underneath.

**Per-agent configuration:** Generation might use Claude (deep reasoning), while Meta-review might use Gemini Flash (fast, cheap, has Google Search), while Review Committee Logician uses OpenAI (independent perspective). User's choice via `.env`.

**Review Committee uses all three:** Safety Officer (Gemini with Google Search), Logician (OpenAI), Clarity Critic (Claude). Each brings a different model's perspective for more robust review.

---

## Complete System Flow (What Actually Happens)

```
1. SCIENTIST inputs research goal: "Explore novel mechanisms of gene transfer in bacteria"
   |
2. LLM PARSES goal -> research plan configuration
   (domain, evaluation_criteria, constraints, preferences, key_terms, success_criteria, anti_goals)
   |
3. INGEST: Seed & Expand fills initial paper corpus (automated, no LLM)
   a. OpenAlex: find top-cited paper on "bacterial gene transfer" -> Seed
   b. Semantic Scholar: get 50 recommended papers + 20 influential citations of Seed
   c. arXiv: get 50 latest preprints on the topic
   d. Existing sources: Semantic Scholar keyword, OpenReview, PMLR, CVF
   e. Result: ~100-150 high-quality papers (titles, abstracts, PDF links)
   |
4. GAP MINING: LLM reads paper abstracts + searches for survey papers
   -> identifies 8 unresolved research gaps
   |
5. SUPERVISOR LOOP (LLM decides dynamically what to do):

   Iteration 1:
   +-- Supervisor LLM: "We have 0 hypotheses. Need generation."
   |   -> Schedules: 5x Generation (modes: 2 lit exploration, 1 debate, 1 assumption, 1 expansion)
   |
   +-- Generation Agent (LLM + tools):
   |   LLM receives initial corpus of 150 papers as context
   |   Mode 1 (Lit Exploration): LLM ALSO searches beyond the corpus -> writes novel hypotheses
   |   Mode 2 (Debate): LLM proposes hypothesis -> argues against it -> defends -> refines
   |   Mode 3 (Assumptions): LLM identifies "if X then Y" chains
   |   Mode 4 (Expansion): LLM reads meta-review, searches adjacent fields
   |   -> Total: 5 new hypotheses
   |
   +-- Supervisor LLM: "5 unreviewed hypotheses. Need reflection."
   |   -> Schedules: 5x Reflection
   |
   +-- Reflection Agent (LLM + tools), for each hypothesis:
   |   Pass 1: LLM quick-screens. "Plausible? Novel? Safe?"
   |   Pass 2: LLM searches for related papers AND failed approaches (negative knowledge)
   |   Pass 3: LLM decomposes into sub-assumptions, searches evidence for each
   |   Pass 4: LLM searches for experimental observations this should explain
   |   Pass 5: LLM simulates the experiment step-by-step
   |   Pass 6: LLM gives final assessment considering everything
   |   -> 5 ReviewBundles (each with 6 detailed review passes) + known_failures
   |
   +-- Supervisor LLM: "5 reviewed hypotheses. Need ranking."
   |   -> Schedules: proximity + 18 tournament matches
   |
   +-- Ranking Agent (LLM):
   |   For each match: LLM reads rich context (critique, evidence, known failures, novelty)
   |   Smart matchmaking picks most informative pairs
   |   Top hypotheses get 3-round debate. Others get 1-round.
   |   -> TrueSkill scores updated. Draw support.
   |
   +-- Novelty Scoring (no LLM):
   |   Compute novelty_distance for each hypothesis (TF-IDF vs seed corpus)
   |   Compute composite_score = alpha * quality + (1-alpha) * novelty
   |
   +-- Supervisor LLM: "Tournament complete. Evolve top hypotheses."
   |   -> Schedules: 4x Evolution (strategy by weakness analysis)
   |
   +-- Evolution Agent (LLM + tools):
   |   For each parent: analyze review -> select targeted strategy
   |   Weak evidence -> grounding_enhancement (search for papers)
   |   Low novelty -> out_of_box (search unrelated fields)
   |   Overcomplicated -> simplification
   |   -> 4 child hypotheses added to pool
   |
   +-- Cross-Pollination (iteration > 0):
   |   Supervisor abstracts problem structure
   |   Identifies 3 unrelated fields with analogous problems
   |   Generation agent produces 2 bridging hypotheses
   |
   +-- Meta-review Agent (LLM + tools):
   |   LLM reads all reviews + tournament results
   |   -> writes critique + prompt_feedback + research_overview
   |   -> writes to Context Memory (all agents see this next iteration)
   |
   +-- Expert-in-the-Loop check:
   |   Poll for: feedback, injected hypotheses, goal refinement
   |
   Iteration 2-N: (Supervisor decides dynamically based on progress)
   |   Same agents, but now informed by meta-review feedback + novelty scores
   |
   +-- Supervisor LLM: "TrueSkill sigma converged. Top hypotheses are high quality. STOP."

6. EXPERIMENT DESIGN: PI Agent drafts 10-section protocol
   -> Review Committee reviews (Safety/Logic/Clarity, max 2 revision rounds)
   -> Approved protocol saved to disk

7. ADAPTIVE EXECUTE: Thompson Sampling schedules experiments
   -> Cascading phases (I/II/III/IV)
   -> Agentic self-debugging on failures

8. STATISTICAL ANALYSIS: t-tests, conformal prediction, ablation decomposition

9. VERDICT TRIBUNAL: Prosecution vs Defense vs 3 judges

10. VISUALIZATION: Publication-quality figures (PDF, colorblind-safe)

11. MULTI-PASS PAPER: Outline -> Draft (TrueSkill tournament) -> Peer Review -> Revision -> Polish

12. REPRODUCIBILITY: Dockerfile, scripts, expected results

13. COMPILE PDF: pdflatex with auto-fix

14. DONE: Research overview + top hypotheses + paper delivered to scientist
```

---

## Implementation Status

All features described in this document are **implemented**. The codebase is complete and functional.

### Implemented Components

| Component | File(s) | Status |
|-----------|---------|--------|
| LLM Provider Layer (Claude + Gemini + OpenAI) | `llm/providers.py` | **Done** |
| Tools (web_search, academic_search, pdf_reader, gemini_search, graph_expander, registry) | `tools/` | **Done** |
| Context Memory (shared state, all agents read) | `memory/context_memory.py` | **Done** |
| Generation Agent (4 modes, tools, world-class prompts) | `agents/generation.py` | **Done** |
| Reflection Agent (6 sequential passes, tools, negative knowledge) | `agents/reflection.py` | **Done** |
| Ranking Agent (TrueSkill, draw support, smart matchmaking, richer debate context) | `agents/ranking.py` | **Done** |
| Proximity Agent (TF-IDF similarity) | `agents/proximity.py` | **Done** |
| Novelty Agent (Devil's Advocate, composite scores, alpha decay) | `agents/novelty.py` | **Done** |
| Evolution Agent (6 strategies, smart selection by weakness analysis) | `agents/evolution.py` | **Done** |
| Meta-review Agent (4 tasks, tools) | `agents/meta_review.py` | **Done** |
| Supervisor Agent (research plan parsing, expert-in-the-loop, cross-pollination, terminal detection) | `agents/supervisor.py` | **Done** |
| Experiment Designer / PI Agent (10-section protocols, domain-adaptive) | `agents/experiment_designer.py` | **Done** |
| Review Committee (3-model parallel review, veto logic) | `agents/review_committee.py` | **Done** |
| Coding Agent (agentic code gen, self-debugging) | `agents/coding.py` | **Done** |
| Lab Manager (adaptive execution, cascading phases) | `agents/lab_manager.py` | **Done** |
| Verdict Tribunal (adversarial prosecution/defense/judges) | `agents/verdict_tribunal.py` | **Done** |
| Visualization Agent (publication-quality figures) | `agents/visualization.py` | **Done** |
| Paper Writer (multi-pass, TrueSkill tournaments, peer review) | `agents/paper_writer.py` | **Done** |
| Reproducibility Agent (Docker, scripts, expected results) | `agents/reproducibility.py` | **Done** |
| Statistical Analysis (t-test, Wilcoxon, bootstrap, conformal) | `analysis/statistics.py` | **Done** |
| Thompson Sampling Scheduler | `analysis/scheduler.py` | **Done** |
| LangGraph State Machine (full pipeline, experiment_design node) | `orchestration/graph.py` | **Done** |
| FastAPI Server (REST, WebSocket, expert-in-the-loop endpoints) | `api/server.py` | **Done** |
| Expert-in-the-Loop (feedback, hypothesis injection, goal refinement) | `api/server.py` + `agents/supervisor.py` | **Done** |
| Research Ingestion (Seed & Expand, 6 sources) | `research/ingestion.py` + `tools/graph_expander.py` | **Done** |
| LaTeX Builder + BibTeX + Figure Builder | `publishing/` | **Done** |
| Lambda GPU Infrastructure | `infra/` | **Done** |

---

## Dependencies

| Package | Why | Cost |
|---------|-----|------|
| `anthropic` | Claude LLM provider | API key required |
| `google-genai` | Gemini LLM provider + native Google Search | Free tier available |
| `openai` | OpenAI LLM provider (Review Committee Logician) | API key required |
| `duckduckgo-search` | Web search for Claude (no API key needed) | Free |
| `pdfplumber` | Read paper PDFs (MIT license) | Free |
| `semanticscholar` | Citation graph traversal | Free (optional API key for rate limits) |
| `feedparser` | Parse arXiv Atom feeds | Free |
| `trueskill` | TrueSkill ranking (replaces Elo) | Free |
| `langgraph` | State machine orchestration | Free |
| `pydantic` + `pydantic-settings` | Data models + configuration | Free |
| `fastapi` + `uvicorn` | REST API + WebSocket server | Free |
| `scikit-learn` | TF-IDF for novelty/proximity | Free |
| `scipy` | Statistical tests | Free |
| `numpy` | Numerical computing | Free |
| `matplotlib` + `seaborn` | Publication-quality figures | Free |
| `jinja2` + `bibtexparser` | LaTeX template rendering + bibliography | Free |
| `paramiko` | SSH/SFTP for Lambda GPU | Free |
| `typer` + `rich` | CLI interface | Free |
