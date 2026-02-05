# Team Build Contract

This file defines how both contributors can start in parallel without collisions.

## Shared Goal

Build a no-mock co-scientist that can:
1. take a research prompt,
2. run deep literature and gap analysis,
3. generate and rank hypotheses with paper-aligned tournament logic,
4. generate experiment code and execute on Lambda via SSH,
5. validate hypotheses from benchmark results,
6. generate a CVPR-style LaTeX paper.

## Paper-Aligned Rules (Must Keep)

1. Elo-based tournament ranking.
2. New hypotheses start at Elo 1200.
3. Top candidates get multi-turn debate.
4. Lower candidates get single-turn comparison.
5. Proximity graph informs matchup sampling.
6. Reflection and meta-review feed iterative improvement.

## Branch Plan

- Core branch: `core/science-pipeline`
- Infra branch: `infra/execution-pipeline`
- Integration branch: `integration/e2e`

## Interface Contracts

### Input contract
- `research_goal.json`
- `constraints.json`

### Experiment contract
- planner output: `outputs/<run_id>/experiment_plan.yaml`
- executor output: `outputs/<run_id>/run_results.json`

### Paper contract
- writer input: `run_results.json + analysis_report.json + top_hypotheses.json`
- writer output: `outputs/<run_id>/paper/main.tex` and compiled PDF

## First Parallel Tasks

### Science pipeline stream
1. improve hypothesis quality and review prompts
2. strengthen ranking and evolution logic
3. build verdict confidence calibration

### Infra pipeline stream
1. harden Lambda lifecycle and cleanup
2. harden SSH upload/execute/retry
3. benchmark runners and artifact collection
4. compile and package paper artifacts

## Integration Checklist

1. End-to-end prompt -> benchmarks -> verdict -> LaTeX PDF works.
2. Cleanup always terminates active Lambda instances.
3. Every key claim has source provenance.
4. Tournament logs include matchup rationale and Elo deltas.
