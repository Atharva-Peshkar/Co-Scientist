from __future__ import annotations

from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Keep Settings hermetic by default (tests/library usage should not implicitly read .env).
    # The CLI entrypoint uses get_settings(), which loads .env via python-dotenv.
    model_config = SettingsConfigDict(extra="ignore")

    co_sci_model: str = Field(default="claude-sonnet-4-5-20250929", alias="CO_SCI_MODEL")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_timeout_sec: float = Field(default=120.0, alias="ANTHROPIC_TIMEOUT_SEC")
    anthropic_max_output_tokens: int = Field(default=4096, alias="ANTHROPIC_MAX_OUTPUT_TOKENS")
    anthropic_temperature: float = Field(default=0.2, alias="ANTHROPIC_TEMPERATURE")

    max_iterations: int = Field(default=3, alias="MAX_ITERATIONS")
    top_k_hypotheses: int = Field(default=5, alias="TOP_K_HYPOTHESES")
    tournament_matches: int = Field(default=18, alias="TOURNAMENT_MATCHES")
    tournament_k_factor: int = Field(default=32, alias="TOURNAMENT_K_FACTOR")

    max_daily_budget_usd: float = Field(default=50.0, alias="MAX_DAILY_BUDGET_USD")
    max_job_timeout_min: int = Field(default=45, alias="MAX_JOB_TIMEOUT_MIN")

    lambda_api_key: Optional[str] = Field(default=None, alias="LAMBDA_API_KEY")
    lambda_api_base: str = Field(default="https://cloud.lambdalabs.com/api/v1", alias="LAMBDA_API_BASE")
    lambda_instance_type: str = Field(default="gpu_1x_a100_sxm4", alias="LAMBDA_INSTANCE_TYPE")
    lambda_region: Optional[str] = Field(default=None, alias="LAMBDA_REGION")
    lambda_ssh_key_name: Optional[str] = Field(default=None, alias="LAMBDA_SSH_KEY_NAME")
    lambda_ssh_key_path: Optional[str] = Field(default=None, alias="LAMBDA_SSH_KEY_PATH")
    lambda_username: str = Field(default="ubuntu", alias="LAMBDA_USERNAME")
    lambda_instance_context_path: Path = Field(
        default=Path("keys/lambda-gh200-instance-v2.md"),
        alias="LAMBDA_INSTANCE_CONTEXT_PATH",
    )
    lambda_target_instance_id: Optional[str] = Field(default=None, alias="LAMBDA_TARGET_INSTANCE_ID")
    lambda_target_instance_ip: Optional[str] = Field(default=None, alias="LAMBDA_TARGET_INSTANCE_IP")

    run_root: Path = Field(default=Path("outputs"), alias="RUN_ROOT")
    paper_template_path: Path = Field(default=Path("templates/paper/main.tex.j2"), alias="PAPER_TEMPLATE_PATH")
    # Backwards compat alias
    cvpr_template_path: Path = Field(default=Path("templates/paper/main.tex.j2"), alias="CVPR_TEMPLATE_PATH")


def get_settings() -> Settings:
    load_dotenv()
    return Settings()
