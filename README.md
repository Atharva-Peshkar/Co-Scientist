# Co-Scientist

Autonomous AI co-scientist pipeline powered by Codex 5.3.

## Current State

This branch bootstraps a real end-to-end foundation with:
- paper-aligned scientific agents
- Elo tournament ranking with proximity-aware pairing
- deep literature ingestion and gap mining
- experiment plan generation
- Lambda API + SSH execution services
- CVPR-style LaTeX paper assembly

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Run pipeline:

```bash
co-scientist run \
  --goal "Design a new vision transformer architecture for robust low-light detection" \
  --constraints "Budget <= $50/day; must benchmark on COCO and ExDark"
```

## Environment Variables

See `.env.example` for required values.

Notes:
- Use a real Codex model id for `CO_SCI_MODEL` (default: `gpt-5.2-codex`).

## Collaboration

Use `TEAM_START.md` as the parallel build contract and first task list.
