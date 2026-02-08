"""Thompson Sampling scheduler for adaptive experiment ordering.

Pure math — no LLM calls. Uses Beta-Bernoulli Thompson Sampling
to prioritize hypotheses that are more likely to succeed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class BetaArm:
    """A single arm in the Thompson Sampling bandit."""
    hypothesis_id: str
    alpha: float = 1.0  # successes + prior
    beta: float = 1.0   # failures + prior
    phase: int = 1       # current experiment phase
    pulls: int = 0
    terminated: bool = False

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


class ThompsonScheduler:
    """Thompson Sampling scheduler for ordering hypothesis experiments.

    Each hypothesis is a Beta-Bernoulli arm. Success = phase gate passed,
    failure = phase gate failed. The scheduler samples from each arm's
    posterior and selects the arm with the highest sample.
    """

    def __init__(self, alpha_prior: float = 1.0, beta_prior: float = 1.0) -> None:
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.arms: Dict[str, BetaArm] = {}
        self._rng = np.random.default_rng(seed=None)

    def register(self, hypothesis_id: str) -> None:
        """Register a new hypothesis as a bandit arm."""
        if hypothesis_id not in self.arms:
            self.arms[hypothesis_id] = BetaArm(
                hypothesis_id=hypothesis_id,
                alpha=self.alpha_prior,
                beta=self.beta_prior,
            )

    def select_next(self) -> Optional[str]:
        """Select the next hypothesis to experiment on via Thompson Sampling.

        Returns None if all arms are terminated.
        """
        active = {k: v for k, v in self.arms.items() if not v.terminated}
        if not active:
            return None

        best_id = None
        best_sample = -1.0
        for arm_id, arm in active.items():
            sample = float(self._rng.beta(arm.alpha, arm.beta))
            if sample > best_sample:
                best_sample = sample
                best_id = arm_id

        return best_id

    def update(self, hypothesis_id: str, success: bool) -> None:
        """Update arm with experiment outcome."""
        arm = self.arms.get(hypothesis_id)
        if arm is None:
            logger.warning("ThompsonScheduler: unknown arm %s", hypothesis_id)
            return
        arm.pulls += 1
        if success:
            arm.alpha += 1.0
        else:
            arm.beta += 1.0

    def terminate(self, hypothesis_id: str) -> None:
        """Mark a hypothesis as terminated (no more experiments)."""
        arm = self.arms.get(hypothesis_id)
        if arm:
            arm.terminated = True

    def advance_phase(self, hypothesis_id: str) -> int:
        """Advance a hypothesis to the next experiment phase. Returns new phase."""
        arm = self.arms.get(hypothesis_id)
        if arm is None:
            return 0
        arm.phase = min(arm.phase + 1, 4)
        return arm.phase

    def get_schedule_order(self, n: Optional[int] = None) -> List[str]:
        """Get a full schedule ordering of active hypotheses via Thompson Sampling.

        Args:
            n: Number of hypotheses to schedule. If None, schedules all active.

        Returns:
            Ordered list of hypothesis IDs.
        """
        active = [k for k, v in self.arms.items() if not v.terminated]
        if n is None:
            n = len(active)
        n = min(n, len(active))

        order: List[str] = []
        scheduled: set = set()
        for _ in range(n):
            best_id = None
            best_sample = -1.0
            for arm_id in active:
                if arm_id in scheduled:
                    continue
                arm = self.arms[arm_id]
                sample = float(self._rng.beta(arm.alpha, arm.beta))
                if sample > best_sample:
                    best_sample = sample
                    best_id = arm_id
            if best_id is not None:
                order.append(best_id)
                scheduled.add(best_id)

        return order

    def to_dict(self) -> Dict[str, Any]:
        """Serialize scheduler state for persistence."""
        return {
            "alpha_prior": self.alpha_prior,
            "beta_prior": self.beta_prior,
            "arms": {
                k: {
                    "hypothesis_id": v.hypothesis_id,
                    "alpha": v.alpha,
                    "beta": v.beta,
                    "phase": v.phase,
                    "pulls": v.pulls,
                    "terminated": v.terminated,
                }
                for k, v in self.arms.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ThompsonScheduler:
        """Deserialize scheduler state."""
        scheduler = cls(
            alpha_prior=data.get("alpha_prior", 1.0),
            beta_prior=data.get("beta_prior", 1.0),
        )
        for arm_id, arm_data in data.get("arms", {}).items():
            scheduler.arms[arm_id] = BetaArm(
                hypothesis_id=arm_data["hypothesis_id"],
                alpha=arm_data.get("alpha", 1.0),
                beta=arm_data.get("beta", 1.0),
                phase=arm_data.get("phase", 1),
                pulls=arm_data.get("pulls", 0),
                terminated=arm_data.get("terminated", False),
            )
        return scheduler
