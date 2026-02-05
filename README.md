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
- Use a real Codex model id for `CO_SCI_MODEL` (default: `codex-mini-latest`).
- Remote execution: attach to an existing Lambda instance only.
  - Set `LAMBDA_INSTANCE_CONTEXT_PATH` (a markdown file containing `**Instance ID:**` and `**Public IP:**`), and `LAMBDA_SSH_KEY_PATH`.
  - If the context file omits the public IP, set `LAMBDA_API_KEY` so the agent can resolve the IP from the instance id.
  - Instance termination is disabled by policy.

## Collaboration

Use `TEAM_START.md` as the parallel build contract and first task list.
