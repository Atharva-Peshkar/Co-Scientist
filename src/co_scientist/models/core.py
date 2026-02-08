from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class HypothesisStatus(str, Enum):
    PENDING = "PENDING"
    REVIEWED = "REVIEWED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class PaperSource(str, Enum):
    ARXIV = "arxiv"
    OPENREVIEW = "openreview"
    CVF = "cvf"
    PMLR = "pmlr"
    SEMANTIC_SCHOLAR = "semanticscholar"
    ACL = "acl"
    OPENALEX = "openalex"
    WEB = "web"
    OTHER = "other"


class PaperRecord(BaseModel):
    id: str
    title: str
    abstract: str
    authors: List[str] = Field(default_factory=list)
    venue: Optional[str] = None
    published_date: Optional[str] = None
    url: Optional[str] = None
    full_text: Optional[str] = None
    citation_count: Optional[int] = None
    pdf_url: Optional[str] = None
    source: PaperSource = PaperSource.OTHER


class EvidenceItem(BaseModel):
    claim: str
    source_id: str
    source_url: str
    source_date: Optional[str] = None
    confidence: float = 0.0


class Hypothesis(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    title: str
    description: str
    rationale: str
    proposal: str
    parent_id: Optional[str] = None
    created_iteration: int = 0
    citations: List[str] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    search_context: List[str] = Field(default_factory=list)
    generation_mode: str = "standard"
    critique: str = ""
    novelty_score: float = 0.0
    testability_score: float = 0.0
    feasibility_score: float = 0.0
    elo_score: float = 1200.0
    # TrueSkill rating (preferred over Elo)
    trueskill_mu: float = 25.0
    trueskill_sigma: float = 8.333
    matches_played: int = 0
    # Novelty metrics
    novelty_distance: float = 0.0       # Semantic distance from seed corpus (0-1, higher = more novel)
    composite_score: float = 0.0        # α * trueskill_conservative + (1-α) * novelty_distance
    # Negative knowledge
    known_failures: List[str] = Field(default_factory=list)  # Failed approaches this relates to
    status: HypothesisStatus = HypothesisStatus.PENDING


class ReviewPass(BaseModel):
    verdict: str
    summary: str
    issues: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    risk_flags: List[str] = Field(default_factory=list)
    confidence: float = 0.0


class ReviewBundle(BaseModel):
    hypothesis_id: str
    initial_review: ReviewPass
    full_review: ReviewPass
    deep_verification: ReviewPass
    observation_review: ReviewPass
    simulation_review: ReviewPass
    recurrent_review: ReviewPass


class TournamentMatch(BaseModel):
    hypothesis_a: str
    hypothesis_b: str
    debate_depth: str
    rationale: str
    winner: str  # hypothesis ID or "DRAW"
    is_draw: bool = False
    judge_confidence: float = 0.0
    vote_breakdown: Dict[str, float] = Field(default_factory=dict)
    elo_delta_a: float = 0.0
    elo_delta_b: float = 0.0
    # TrueSkill deltas
    mu_delta_a: float = 0.0
    mu_delta_b: float = 0.0
    sigma_a_after: float = 0.0
    sigma_b_after: float = 0.0


class GapItem(BaseModel):
    title: str
    description: str
    impact_score: float
    testability_score: float


class ExperimentPlan(BaseModel):
    hypothesis_id: str
    benchmark_tasks: List[str] = Field(default_factory=list)
    baselines: List[str] = Field(default_factory=list)
    seeds: List[int] = Field(default_factory=lambda: [1, 2, 3])
    metrics: List[str] = Field(default_factory=list)
    command_matrix: List[str] = Field(default_factory=list)


class ExperimentArtifact(BaseModel):
    path: str
    artifact_type: str


class ExperimentRun(BaseModel):
    hypothesis_id: str
    instance_id: Optional[str] = None
    instance_ip: Optional[str] = None
    status: str
    stdout: str = ""
    stderr: str = ""
    metrics: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[ExperimentArtifact] = Field(default_factory=list)
    duration_sec: Optional[float] = None
    cost_usd: Optional[float] = None


class HypothesisVerdict(BaseModel):
    hypothesis_id: str
    verdict: str
    confidence: float
    raw_model_confidence: float = 0.0
    calibration_notes: List[str] = Field(default_factory=list)
    reasoning: str


class MetaReview(BaseModel):
    summary: str
    recurring_issues: List[str] = Field(default_factory=list)
    prompt_feedback: str = ""
    research_overview: str = ""
    research_contacts: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Post-supervisor pipeline models
# ---------------------------------------------------------------------------


class SuccessCriterion(BaseModel):
    metric: str
    threshold: float
    direction: str = "higher_is_better"  # "higher_is_better" | "lower_is_better"


class AblationComponent(BaseModel):
    name: str
    description: str
    removable: bool = True


class ExperimentDesign(BaseModel):
    hypothesis_id: str
    phase: int = 1  # I=pilot, II=main, III=ablation, IV=stress
    success_criteria: List[SuccessCriterion] = Field(default_factory=list)
    ablation_components: List[AblationComponent] = Field(default_factory=list)
    datasets: List[str] = Field(default_factory=list)
    baselines: List[str] = Field(default_factory=list)
    seeds: List[int] = Field(default_factory=lambda: [1, 2, 3])
    metrics: List[str] = Field(default_factory=list)
    timeout_seconds: int = 120
    command_template: str = "python experiment.py"


class ComparisonResult(BaseModel):
    baseline: str
    candidate_mean: float
    baseline_mean: float
    p_value: float
    effect_size: float
    ci_lower: float
    ci_upper: float
    significant: bool


class AblationResult(BaseModel):
    component_removed: str
    full_score: float
    ablated_score: float
    delta: float
    relative_drop_pct: float


class StatisticalAnalysis(BaseModel):
    hypothesis_id: str
    comparisons: List[ComparisonResult] = Field(default_factory=list)
    ablations: List[AblationResult] = Field(default_factory=list)
    conformal_lower: float = 0.0
    conformal_upper: float = 0.0
    conformal_coverage: float = 0.95
    overall_significant: bool = False
    summary: str = ""


class TribunalArgument(BaseModel):
    role: str  # "prosecution" | "defense"
    argument: str
    evidence: List[str] = Field(default_factory=list)
    confidence: float = 0.0


class JudgeVote(BaseModel):
    judge_role: str  # "methodology" | "domain" | "statistics"
    verdict: str  # "SUPPORTED" | "REFUTED" | "INCONCLUSIVE"
    reasoning: str
    confidence: float = 0.0


class VerdictDeliberation(BaseModel):
    hypothesis_id: str
    prosecution: TribunalArgument
    defense: TribunalArgument
    judge_votes: List[JudgeVote] = Field(default_factory=list)
    final_verdict: str = "INCONCLUSIVE"
    dissenting_opinions: List[str] = Field(default_factory=list)
    confidence: float = 0.0


class SectionDraft(BaseModel):
    section_name: str
    content: str
    trueskill_mu: float = 25.0
    trueskill_sigma: float = 8.333


class PeerReview(BaseModel):
    reviewer_id: str
    section_name: str
    score: float  # 1-10
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)


class PaperDraft(BaseModel):
    sections: List[SectionDraft] = Field(default_factory=list)
    reviews: List[PeerReview] = Field(default_factory=list)
    bib_entries: List[str] = Field(default_factory=list)
    figure_paths: List[str] = Field(default_factory=list)
    revision_count: int = 0


class ResearchState(BaseModel):
    goal: str
    constraints: Dict[str, Any] = Field(default_factory=dict)
    papers: List[PaperRecord] = Field(default_factory=list)
    gaps: List[GapItem] = Field(default_factory=list)
    hypotheses: List[Hypothesis] = Field(default_factory=list)
    reviews: List[ReviewBundle] = Field(default_factory=list)
    matches: List[TournamentMatch] = Field(default_factory=list)
    experiment_plans: List[ExperimentPlan] = Field(default_factory=list)
    runs: List[ExperimentRun] = Field(default_factory=list)
    verdicts: List[HypothesisVerdict] = Field(default_factory=list)
    meta_review: Optional[MetaReview] = None
    supervisor_stats: Dict[str, Any] = Field(default_factory=dict)
    iteration: int = 0
    # Post-supervisor pipeline state
    experiment_designs: List[ExperimentDesign] = Field(default_factory=list)
    statistical_analyses: List[StatisticalAnalysis] = Field(default_factory=list)
    verdict_deliberations: List[VerdictDeliberation] = Field(default_factory=list)
    paper_draft: Optional[PaperDraft] = None
    figure_paths: List[str] = Field(default_factory=list)
    thompson_state: Dict[str, Any] = Field(default_factory=dict)
