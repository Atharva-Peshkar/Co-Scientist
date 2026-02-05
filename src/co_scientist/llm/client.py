from __future__ import annotations

import json
from typing import Any, Dict, Optional

from openai import OpenAI


class CodexClient:
    def __init__(self, model: str, api_key: Optional[str]) -> None:
        self.model = model
        self.client = OpenAI(api_key=api_key) if api_key else OpenAI()

    def text(self, prompt: str, system: str) -> str:
        response = self.client.responses.create(
            model=self.model,
            input=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return response.output_text

    def json(self, prompt: str, system: str, schema_hint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        schema_text = json.dumps(schema_hint or {}, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return strict JSON only. Do not include markdown.\n"
            f"Schema hint:\n{schema_text}"
        )
        raw = self.text(prompt=full_prompt, system=system).strip()
        if raw.startswith("```"):
            lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
            raw = "\n".join(lines).strip()
        return json.loads(raw)

    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str) -> Dict[str, Any]:
        system = (
            "You are a strict scientific judge. Compare two hypotheses and select one winner. "
            "Prioritize novelty, correctness, and testability."
        )
        prompt = (
            f"Debate depth: {debate_depth}\n"
            "Hypothesis A:\n"
            f"{hypothesis_a}\n\n"
            "Hypothesis B:\n"
            f"{hypothesis_b}\n\n"
            "Return JSON with keys: winner (A/B), rationale (string)."
        )
        return self.json(prompt, system, schema_hint={"winner": "A|B", "rationale": "..."})
