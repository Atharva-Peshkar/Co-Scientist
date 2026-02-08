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
