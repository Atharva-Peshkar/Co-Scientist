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

    # -- LLM Provider Selection -----------------------------------------------
    llm_provider: str = Field(default="claude", alias="LLM_PROVIDER")  # "claude" | "gemini" | "both"

    # -- Claude (Anthropic) ---------------------------------------------------
    co_sci_model: str = Field(default="claude-sonnet-4-5-20250929", alias="CO_SCI_MODEL")
    anthropic_api_key: Optional[str] = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_timeout_sec: float = Field(default=120.0, alias="ANTHROPIC_TIMEOUT_SEC")
    anthropic_max_output_tokens: int = Field(default=4096, alias="ANTHROPIC_MAX_OUTPUT_TOKENS")
    anthropic_temperature: float = Field(default=0.2, alias="ANTHROPIC_TEMPERATURE")

    # -- Gemini (Google) ------------------------------------------------------
    gemini_model: str = Field(default="gemini-2.0-flash", alias="GEMINI_MODEL")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")
    gemini_max_output_tokens: int = Field(default=4096, alias="GEMINI_MAX_OUTPUT_TOKENS")
    gemini_temperature: float = Field(default=0.2, alias="GEMINI_TEMPERATURE")

    # -- OpenAI ---------------------------------------------------------------
    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")
    openai_max_output_tokens: int = Field(default=4096, alias="OPENAI_MAX_OUTPUT_TOKENS")
    openai_temperature: float = Field(default=0.2, alias="OPENAI_TEMPERATURE")

    # -- Per-agent LLM assignment (when provider="both") ----------------------
    generation_llm: str = Field(default="claude", alias="GENERATION_LLM")
    reflection_llm: str = Field(default="claude", alias="REFLECTION_LLM")
    ranking_llm: str = Field(default="claude", alias="RANKING_LLM")
    evolution_llm: str = Field(default="claude", alias="EVOLUTION_LLM")
    meta_review_llm: str = Field(default="claude", alias="META_REVIEW_LLM")
    supervisor_llm: str = Field(default="claude", alias="SUPERVISOR_LLM")
    experiment_designer_llm: str = Field(default="claude", alias="EXPERIMENT_DESIGNER_LLM")
    coding_llm: str = Field(default="claude", alias="CODING_LLM")
    verdict_tribunal_llm: str = Field(default="claude", alias="VERDICT_TRIBUNAL_LLM")
    visualization_llm: str = Field(default="claude", alias="VISUALIZATION_LLM")
    paper_writer_llm: str = Field(default="claude", alias="PAPER_WRITER_LLM")
    reproducibility_llm: str = Field(default="claude", alias="REPRODUCIBILITY_LLM")

    # -- Search & Tools -------------------------------------------------------
    search_enabled: bool = Field(default=True, alias="SEARCH_ENABLED")
    search_max_tool_rounds: int = Field(default=6, alias="SEARCH_MAX_TOOL_ROUNDS")
    search_openalex_email: str = Field(default="", alias="SEARCH_OPENALEX_EMAIL")
    search_semantic_scholar_api_key: Optional[str] = Field(default=None, alias="SEARCH_SEMANTIC_SCHOLAR_API_KEY")
    search_pdf_max_pages: int = Field(default=20, alias="SEARCH_PDF_MAX_PAGES")
    search_pdf_max_size_mb: int = Field(default=50, alias="SEARCH_PDF_MAX_SIZE_MB")
    seed_expand_enabled: bool = Field(default=True, alias="SEED_EXPAND_ENABLED")
    seed_expand_max_papers: int = Field(default=100, alias="SEED_EXPAND_MAX_PAPERS")

    # -- Reflection -----------------------------------------------------------
    reflection_sequential_passes: bool = Field(default=True, alias="REFLECTION_SEQUENTIAL_PASSES")

    # -- Generation -----------------------------------------------------------
    generation_enable_debates: bool = Field(default=True, alias="GENERATION_ENABLE_DEBATES")
    generation_debate_rounds: int = Field(default=3, alias="GENERATION_DEBATE_ROUNDS")
    generation_enable_expansion: bool = Field(default=True, alias="GENERATION_ENABLE_EXPANSION")
    generation_enable_assumptions: bool = Field(default=True, alias="GENERATION_ENABLE_ASSUMPTIONS")

    # -- Novelty vs Quality Balance -------------------------------------------
    # α controls the balance: 0.0 = pure novelty, 1.0 = pure quality (TrueSkill)
    # 0.6 = balanced default (slightly favors quality for safety)
    # Incremental researchers: set to 0.8. Breakthrough seekers: set to 0.3.
    novelty_quality_alpha: float = Field(default=0.6, alias="NOVELTY_QUALITY_ALPHA")
    # α decays toward this floor as iterations progress (explore more over time)
    novelty_alpha_floor: float = Field(default=0.4, alias="NOVELTY_ALPHA_FLOOR")
    # Enable cross-pollination (structural abstraction → search adjacent fields)
    cross_pollination_enabled: bool = Field(default=True, alias="CROSS_POLLINATION_ENABLED")

    # -- Pipeline -------------------------------------------------------------
    max_iterations: int = Field(default=3, alias="MAX_ITERATIONS")
    top_k_hypotheses: int = Field(default=5, alias="TOP_K_HYPOTHESES")
    tournament_matches: int = Field(default=18, alias="TOURNAMENT_MATCHES")
    tournament_k_factor: int = Field(default=32, alias="TOURNAMENT_K_FACTOR")

    # -- Experiment Phases ------------------------------------------------------
    experiment_phase_i_timeout: int = Field(default=120, alias="EXPERIMENT_PHASE_I_TIMEOUT")
    experiment_phase_ii_timeout: int = Field(default=600, alias="EXPERIMENT_PHASE_II_TIMEOUT")
    experiment_phase_iii_timeout: int = Field(default=1800, alias="EXPERIMENT_PHASE_III_TIMEOUT")
    experiment_phase_iv_timeout: int = Field(default=3600, alias="EXPERIMENT_PHASE_IV_TIMEOUT")
    max_debug_retries: int = Field(default=3, alias="MAX_DEBUG_RETRIES")

    # -- Statistical Analysis -------------------------------------------------
    experiment_significance_level: float = Field(default=0.05, alias="EXPERIMENT_SIGNIFICANCE_LEVEL")
    conformal_coverage: float = Field(default=0.95, alias="CONFORMAL_COVERAGE")

    # -- Thompson Sampling Priors ---------------------------------------------
    thompson_alpha_prior: float = Field(default=1.0, alias="THOMPSON_ALPHA_PRIOR")
    thompson_beta_prior: float = Field(default=1.0, alias="THOMPSON_BETA_PRIOR")

    # -- Paper Writing --------------------------------------------------------
    paper_section_candidates: int = Field(default=3, alias="PAPER_SECTION_CANDIDATES")
    paper_num_reviewers: int = Field(default=3, alias="PAPER_NUM_REVIEWERS")

    max_daily_budget_usd: float = Field(default=50.0, alias="MAX_DAILY_BUDGET_USD")
    max_job_timeout_min: int = Field(default=45, alias="MAX_JOB_TIMEOUT_MIN")

    lambda_api_key: Optional[str] = Field(default=None, alias="LAMBDA_API_KEY")
    lambda_api_base: str = Field(default="https://cloud.lambdalabs.com/api/v1", alias="LAMBDA_API_BASE")
    lambda_instance_type: str = Field(default="gpu_1x_a100_sxm4", alias="LAMBDA_INSTANCE_TYPE")
    lambda_region: Optional[str] = Field(default=None, alias="LAMBDA_REGION")
    lambda_ssh_key_name: Optional[str] = Field(default=None, alias="LAMBDA_SSH_KEY_NAME")
    lambda_ssh_key_path: Optional[str] = Field(default=None, alias="LAMBDA_SSH_KEY_PATH")
    lambda_reuse_instance_id: Optional[str] = Field(default=None, alias="LAMBDA_REUSE_INSTANCE_ID")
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
