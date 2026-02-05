# Co-Founder Start Guide

This is the fastest path to start contributing immediately.

## 1. Pull latest main

```bash
git checkout main
git pull origin main
```

## 2. Setup local environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill `.env` values for:
- `OPENAI_API_KEY`
- `CO_SCI_MODEL` (use a Codex model id, default is fine)
- Lambda execution (choose one):
  - Launch-on-demand: `LAMBDA_API_KEY`, `LAMBDA_SSH_KEY_NAME`, `LAMBDA_SSH_KEY_PATH`, `LAMBDA_INSTANCE_TYPE` (if needed)
  - Attach to existing: `LAMBDA_HOST` + `LAMBDA_SSH_KEY_PATH` (optional: `LAMBDA_EXISTING_INSTANCE_ID`)

## 3. Start here in code

Primary orchestration:
- `src/co_scientist/orchestration/pipeline.py`

Execution stack:
- `src/co_scientist/infra/lambda_api.py`
- `src/co_scientist/infra/ssh_executor.py`
- `src/co_scientist/agents/lab_manager.py`

Benchmark/code generation:
- `src/co_scientist/agents/coding.py`

Paper assembly:
- `src/co_scientist/agents/paper_writer.py`
- `src/co_scientist/publishing/latex_builder.py`
- `templates/cvpr/main.tex.j2`

## 4. First tasks to pick up now

1. Harden Lambda lifecycle reliability in `lab_manager.py`.
2. Harden SSH retries/timeouts and upload robustness.
3. Add benchmark adapter structure and result parsing standardization.
4. Add artifact capture flow (`stdout`, `stderr`, metrics, checkpoints, plots).
5. Add PDF compile + export bundle command.

## 5. Run command

```bash
co-scientist run \
  --goal "Design a new robust vision architecture for low-light object detection" \
  --constraints '{"budget":"50/day","benchmarks":["COCO","ExDark"]}'
```

Use `--no-execute-remote` only if doing local dry checks.

## 6. Coordination contract

Follow `TEAM_START.md` for shared interfaces and integration checklist.
