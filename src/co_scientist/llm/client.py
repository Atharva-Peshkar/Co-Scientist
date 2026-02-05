from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from openai import OpenAI
from openai import BadRequestError


class CodexClient:
    def __init__(
        self,
        model: str,
        api_key: Optional[str],
        timeout_sec: float = 120.0,
        max_output_tokens: int = 1800,
        temperature: float = 0.2,
    ) -> None:
        self.model = (model or "").strip()
        self.client = OpenAI(api_key=api_key, timeout=timeout_sec, max_retries=2) if api_key else OpenAI()
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature

    def text(
        self,
        prompt: str,
        system: str,
        temperature_override: Optional[float] = None,
        force_json: bool = False,
        max_output_tokens_override: Optional[int] = None,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_output_tokens": max_output_tokens_override
            if max_output_tokens_override is not None
            else self.max_output_tokens,
        }
        if self.model.startswith("gpt-5"):
            # Reduce the chance that the model spends the whole budget on reasoning and returns no final text.
            payload["reasoning"] = {"effort": "low"}
        if force_json:
            payload["text"] = {"format": {"type": "json_object"}}
        temp = temperature_override if temperature_override is not None else self.temperature
        # GPT-5 family models may reject temperature; only send when supported.
        if temp is not None and not self.model.startswith("gpt-5"):
            payload["temperature"] = temp

        try:
            response = self.client.responses.create(**payload)
        except BadRequestError as exc:
            msg = str(exc)
            # Some models don't accept temperature or max_output_tokens; retry without unsupported params.
            if "Unsupported parameter: 'temperature'" in msg and "temperature" in payload:
                payload.pop("temperature", None)
                response = self.client.responses.create(**payload)
            elif "Unsupported parameter: 'max_output_tokens'" in msg and "max_output_tokens" in payload:
                payload.pop("max_output_tokens", None)
                response = self.client.responses.create(**payload)
            elif "Unsupported parameter: 'reasoning'" in msg and "reasoning" in payload:
                payload.pop("reasoning", None)
                response = self.client.responses.create(**payload)
            else:
                raise
        text = (response.output_text or "").strip()
        if text:
            return text
        # Fallback: sometimes output_text is empty but message content exists.
        parts: list[str] = []
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for c in getattr(item, "content", []) or []:
                if getattr(c, "type", None) in {"output_text", "text"}:
                    parts.append(getattr(c, "text", "") or "")
        return "\n".join([p for p in parts if p]).strip()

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
            budget = self.max_output_tokens if attempt == 0 else max(self.max_output_tokens * 2, 3000)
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
            extracted = CodexClient._extract_json_substring(raw)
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
        m = re.search(r"({[\\s\\S]*})", text)
        if m:
            return m.group(1)
        m = re.search(r"(\\[[\\s\\S]*\\])", text)
        if m:
            return m.group(1)
        return None
