# Co-Scientist

Autonomous AI co-scientist pipeline powered by Claude (Anthropic).

## Current State

This repo provides a full end-to-end pipeline with a live frontend:
- paper-aligned scientific agents
- Elo tournament ranking with proximity-aware pairing
- deep literature ingestion and gap mining
- experiment plan generation
- Lambda API + SSH execution services
- LaTeX paper assembly (single-column article template)
- React frontend with live logs, history replay, and PDF viewing

## Quick Start (Local)

### 1) Backend API (FastAPI)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install fastapi uvicorn[standard]
cp .env.example .env
uvicorn co_scientist.api.server:app --reload --port 8000
```

The API serves:
- `POST /api/run` to start a run
- `GET /api/runs` for history
- `GET /api/run/{run_id}/logs` for saved logs
- `GET /api/paper/{run_id}` for the compiled PDF

### 2) Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000

### 3) Run from the UI

- Click **New Research** and submit a prompt
- Watch logs stream live in the right panel
- When complete, open the PDF from the chat bubble
- Click a history item to replay logs (from `outputs/run_*/frontend_logs.json`)

## CLI Run (Optional)

You can also run the pipeline via CLI:

```bash
co-scientist run \
  --goal "Design a new vision transformer architecture for robust low-light detection" \
  --constraints "Budget <= $50/day; must benchmark on COCO and ExDark"
```

## Environment Variables

See `.env.example` for required values.

Notes:
- Use a Claude model id for `CO_SCI_MODEL` (default: `claude-sonnet-4-5-20250929`).
- `PAPER_TEMPLATE_PATH` is set to `templates/paper/main.tex.j2` (single-column article).
- Remote execution: attach to an existing Lambda instance only.
  - Set `LAMBDA_INSTANCE_CONTEXT_PATH` (a markdown file containing `**Instance ID:**` and `**Public IP:**`), and `LAMBDA_SSH_KEY_PATH`.
  - If the context file omits the public IP, set `LAMBDA_API_KEY` so the agent can resolve the IP from the instance id.
  - Instance termination is disabled by policy.

## Collaboration

Use `TEAM_START.md` as the parallel build contract and first task list.
