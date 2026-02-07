from __future__ import annotations

import json
from typing import Optional

import typer
from rich import print

from co_scientist.config import get_settings
from co_scientist.orchestration import CoScientistPipeline
from co_scientist.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


@app.command("run")
def run_pipeline(
    goal: str = typer.Option(..., help="Research goal / problem statement"),
    constraints: str = typer.Option("", help="JSON string or plain text constraints"),
    execute_remote: bool = typer.Option(True, "--execute-remote/--no-execute-remote", help="Run experiments on Lambda"),
) -> None:
    configure_logging()
    settings = get_settings()

    if "claude" not in (settings.co_sci_model or "").lower():
        raise typer.BadParameter(
            "CO_SCI_MODEL must be a Claude-family model (example: claude-sonnet-4-5-20250929)"
        )

    parsed_constraints = _parse_constraints(constraints)
    pipeline = CoScientistPipeline(settings)
    run_id, state = pipeline.run(goal=goal, constraints=parsed_constraints, execute_remote=execute_remote)

    print(f"[green]Run complete:[/green] {run_id}")
    print(f"Top hypotheses: {len(state.hypotheses)}")
    print(f"Reviews: {len(state.reviews)}")
    print(f"Tournament matches: {len(state.matches)}")
    print(f"Experiment runs: {len(state.runs)}")


@app.command("cleanup")
def cleanup_instances(
    terminate: bool = typer.Option(False, "--terminate", help="Actually terminate instances (dangerous)"),
) -> None:
    from co_scientist.infra.cleanup import main as cleanup_main

    cleanup_main(terminate=terminate)


def _parse_constraints(raw: str) -> dict:
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
        return {"text": raw}
    except Exception:
        return {"text": raw}


if __name__ == "__main__":
    app()
