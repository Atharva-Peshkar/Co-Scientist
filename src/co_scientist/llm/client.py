from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from anthropic import Anthropic
from anthropic import BadRequestError


class ClaudeClient:
    def __init__(
        self,
        model: str,
        api_key: Optional[str],
        timeout_sec: float = 120.0,
        max_output_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> None:
        self.model = (model or "").strip()
        self.client = Anthropic(api_key=api_key, timeout=timeout_sec, max_retries=2) if api_key else Anthropic()
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    def text(
        self,
        prompt: str = "",
        system: str = "",
        temperature_override: Optional[float] = None,
        force_json: bool = False,
        max_output_tokens_override: Optional[int] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        _budget = max_output_tokens_override or max_tokens
        effective_max_tokens = (
            _budget
            if _budget is not None
            else self.max_output_tokens
        )
        temp = temperature_override if temperature_override is not None else self.temperature

        messages = [{"role": "user", "content": prompt}]

        if force_json:
            # Append instruction to return JSON in the system prompt
            system = system + "\n\nYou must respond with valid JSON only. No markdown formatting."

        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": effective_max_tokens,
            "system": system,
            "messages": messages,
        }
        if temp is not None:
            payload["temperature"] = temp

        # Claude Opus/Sonnet support extended thinking; use it for complex reasoning
        if self.model.startswith("claude-opus"):
            payload["temperature"] = 1  # required for extended thinking
            payload["thinking"] = {"type": "enabled", "budget_tokens": 2048}

        try:
            response = self.client.messages.create(**payload)
        except BadRequestError as exc:
            msg = str(exc)
            # Some parameters may not be supported for certain models; retry without them.
            if "temperature" in msg and "temperature" in payload:
                payload.pop("temperature", None)
                response = self.client.messages.create(**payload)
            elif "thinking" in msg and "thinking" in payload:
                payload.pop("thinking", None)
                response = self.client.messages.create(**payload)
            else:
                raise

        # Extract text from response content blocks
        parts: list[str] = []
        for block in response.content:
            if getattr(block, "type", None) == "text":
                parts.append(block.text)
        return "\n".join(parts).strip()

    def json(self, prompt: str, system: str, schema_hint: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        schema_text = json.dumps(schema_hint or {}, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return strict JSON only. Do not include markdown.\n"
            f"Schema hint:\n{schema_text}"
        )
        # Use lower temperature for structured outputs where supported.
        temp = min(self.temperature, 0.1) if self.temperature is not None else None
        last_err: Optional[Exception] = None
        for attempt in range(2):
            budget = self.max_output_tokens if attempt == 0 else max(self.max_output_tokens * 2, 6000)
            raw = self.text(
                prompt=full_prompt,
                system=system,
                temperature_override=temp,
                force_json=True,
                max_output_tokens_override=budget,
            ).strip()
            if raw.startswith("```"):
                lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
                raw = "\n".join(lines).strip()
            try:
                obj = self._safe_json_loads(raw)
                break
            except json.JSONDecodeError as e:
                last_err = e
                obj = None
                continue
        else:
            raise last_err  # type: ignore[misc]
        if raw.startswith("```"):
            lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
            raw = "\n".join(lines).strip()
        if obj is None:
            obj = self._safe_json_loads(raw)
        if isinstance(obj, dict):
            return obj
        # Some models occasionally return a top-level list even when asked for an object.
        # If schema_hint indicates a single list field, wrap under that key for resilience.
        if isinstance(obj, list) and isinstance(schema_hint, dict) and len(schema_hint) == 1:
            key = next(iter(schema_hint.keys()))
            if isinstance(schema_hint.get(key), list):
                return {key: obj}
        return {"items": obj}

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

    @staticmethod
    def _safe_json_loads(raw: str):
        raw = (raw or "").strip()
        if not raw:
            raise json.JSONDecodeError("Empty response", raw, 0)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            extracted = ClaudeClient._extract_json_substring(raw)
            if extracted is None:
                raise
            return json.loads(extracted)

    @staticmethod
    def _extract_json_substring(text: str) -> Optional[str]:
        # First try a JSON object, then a JSON array.
        obj_start = text.find("{")
        obj_end = text.rfind("}")
        if 0 <= obj_start < obj_end:
            return text[obj_start : obj_end + 1]
        arr_start = text.find("[")
        arr_end = text.rfind("]")
        if 0 <= arr_start < arr_end:
            return text[arr_start : arr_end + 1]
        # As a last resort, find the first {...} or [...] using a coarse regex.
        m = re.search(r"({[\s\S]*})", text)
        if m:
            return m.group(1)
        m = re.search(r"(\[[\s\S]*\])", text)
        if m:
            return m.group(1)
        return None
