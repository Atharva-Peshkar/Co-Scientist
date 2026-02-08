"""Model-agnostic LLM provider layer.

Every agent receives an LLMProvider and doesn't know or care whether Claude or
Gemini (or something else) is underneath.  Both providers support:
  • plain text generation
  • structured JSON generation
  • pairwise hypothesis judging
  • tool-use agentic loops (search the web, read papers, etc.)
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from co_scientist.utils.resilience import get_token_tracker

logger = logging.getLogger(__name__)


def _record_usage(provider: str, response: Any) -> None:
    """Extract token counts from a provider response and record them."""
    tracker = get_token_tracker()
    if tracker is None:
        return
    try:
        if provider == "claude":
            usage = getattr(response, "usage", None)
            if usage:
                _in = getattr(usage, "input_tokens", 0) or 0
                _out = getattr(usage, "output_tokens", 0) or 0
                tracker.record("claude", _in, _out)
        elif provider == "gemini":
            meta = getattr(response, "usage_metadata", None)
            if meta:
                _in = getattr(meta, "prompt_token_count", 0) or 0
                _out = getattr(meta, "candidates_token_count", 0) or 0
                tracker.record("gemini", _in, _out)
        elif provider == "openai":
            usage = getattr(response, "usage", None)
            if usage:
                _in = getattr(usage, "prompt_tokens", 0) or 0
                _out = getattr(usage, "completion_tokens", 0) or 0
                tracker.record("openai", _in, _out)
    except Exception as exc:
        logger.debug("Token tracking failed (non-fatal): %s", exc)

# ---------------------------------------------------------------------------
# Tool definition (provider-agnostic)
# ---------------------------------------------------------------------------

class ToolDef:
    """A tool that an LLM can call during generation."""

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        execute_fn: Any,  # Callable[[dict], str]
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.execute_fn = execute_fn

    def execute(self, tool_input: dict) -> str:
        return self.execute_fn(tool_input)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class LLMProvider(ABC):
    """Model-agnostic LLM interface used by every agent."""

    @abstractmethod
    def text(
        self,
        system: str,
        prompt: str,
        *,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate text.  If *tools* are provided, run an agentic tool loop."""

    @abstractmethod
    def json(
        self,
        system: str,
        prompt: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
    ) -> Dict[str, Any]:
        """Generate structured JSON.  If *tools* are provided, run an agentic
        tool loop first, then parse the final response as JSON."""

    @abstractmethod
    def judge_pair(
        self,
        hypothesis_a: str,
        hypothesis_b: str,
        debate_depth: str,
    ) -> Dict[str, Any]:
        """Compare two hypotheses and return ``{winner, rationale}``."""


# ---------------------------------------------------------------------------
# Claude provider
# ---------------------------------------------------------------------------

class ClaudeProvider(LLMProvider):
    """Anthropic Claude with tool_use agentic loop support."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-5-20250929",
        api_key: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_output_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> None:
        from anthropic import Anthropic

        self.model = (model or "").strip()
        self.client = (
            Anthropic(api_key=api_key, timeout=timeout_sec, max_retries=2)
            if api_key
            else Anthropic()
        )
        self.max_output_tokens = max_output_tokens
        self.default_temperature = temperature

    # -- public API ---------------------------------------------------------

    def text(
        self,
        system: str,
        prompt: str,
        *,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.default_temperature
        budget = max_tokens if max_tokens is not None else self.max_output_tokens

        if tools:
            return self._agentic_loop(system, prompt, tools, max_tool_rounds, temp, budget)
        return self._simple_text(system, prompt, temp, budget)

    def json(
        self,
        system: str,
        prompt: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
    ) -> Dict[str, Any]:
        schema_text = json.dumps(schema_hint or {}, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return strict JSON only. Do not include markdown.\n"
            f"Schema hint:\n{schema_text}"
        )
        json_system = system + "\n\nYou must respond with valid JSON only. No markdown formatting."
        temp = min(self.default_temperature, 0.1) if self.default_temperature is not None else None

        last_err: Optional[Exception] = None
        for attempt in range(2):
            budget = self.max_output_tokens if attempt == 0 else max(self.max_output_tokens * 2, 6000)
            raw = self.text(
                json_system,
                full_prompt,
                tools=tools,
                max_tool_rounds=max_tool_rounds,
                temperature=temp,
                max_tokens=budget,
            ).strip()
            # Strip markdown fences
            if raw.startswith("```"):
                lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
                raw = "\n".join(lines).strip()
            try:
                obj = _safe_json_loads(raw)
                break
            except json.JSONDecodeError as e:
                last_err = e
                obj = None
                continue
        else:
            raise last_err  # type: ignore[misc]

        if obj is None:
            obj = _safe_json_loads(raw)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and isinstance(schema_hint, dict) and len(schema_hint) == 1:
            key = next(iter(schema_hint.keys()))
            if isinstance(schema_hint.get(key), list):
                return {key: obj}
        return {"items": obj}

    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str) -> Dict[str, Any]:
        system = (
            "You are the **Chief Editor of a top-tier scientific journal** presiding over a scientific "
            "debate between two competing research proposals. You must select the proposal that is "
            "SCIENTIFICALLY SUPERIOR, not merely better written.\n\n"
            "EVALUATION RUBRIC (use these weighted criteria):\n"
            "1. **Evidence Quality (30%)**: Does the hypothesis cite concrete, verifiable evidence? "
            "Speculation without grounding loses points.\n"
            "2. **Novelty (25%)**: Is this a genuinely new idea, or a minor variation of known work? "
            "Reward bold ideas with solid grounding.\n"
            "3. **Feasibility (25%)**: Can this actually be tested with available methods and resources? "
            "Unfeasible brilliance loses to achievable innovation.\n"
            "4. **Testability (20%)**: Does the hypothesis make specific, falsifiable predictions? "
            "Vague predictions score low.\n\n"
            "DELIBERATION PROCESS:\n"
            "1. For EACH criterion above, state which hypothesis is stronger and WHY "
            "(cite specific evidence from the proposals)\n"
            "2. If one hypothesis has a FATAL FLAW (violates known science, has been conclusively "
            "disproven, is physically impossible), it loses regardless of other scores\n"
            "3. If both hypotheses are of comparable quality across all criteria, declare a DRAW\n\n"
            "VALID VERDICTS: A, B, or DRAW"
        )
        prompt = (
            f"Debate depth: {debate_depth}\n\n"
            "Hypothesis A:\n"
            f"{hypothesis_a}\n\n"
            "Hypothesis B:\n"
            f"{hypothesis_b}\n\n"
            "Evaluate each hypothesis against all 4 rubric criteria, then render your verdict.\n"
            "Return JSON with keys: winner (A/B/DRAW), rationale (detailed reasoning referencing the rubric)."
        )
        return self.json(system, prompt, schema_hint={"winner": "A|B|DRAW", "rationale": "..."})

    # -- internals ----------------------------------------------------------

    def _simple_text(self, system: str, prompt: str, temp: float, budget: int) -> str:
        """Single-turn text generation (no tools)."""
        from anthropic import BadRequestError

        messages = [{"role": "user", "content": prompt}]
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": budget,
            "system": system,
            "messages": messages,
        }
        if temp is not None:
            payload["temperature"] = temp
        if self.model.startswith("claude-opus"):
            payload["temperature"] = 1
            payload["thinking"] = {"type": "enabled", "budget_tokens": 2048}
        try:
            response = self.client.messages.create(**payload)
        except BadRequestError as exc:
            msg = str(exc)
            if "temperature" in msg:
                payload.pop("temperature", None)
                response = self.client.messages.create(**payload)
            elif "thinking" in msg:
                payload.pop("thinking", None)
                response = self.client.messages.create(**payload)
            else:
                raise
        _record_usage("claude", response)
        return _extract_text(response)

    def _agentic_loop(
        self,
        system: str,
        prompt: str,
        tools: List[ToolDef],
        max_rounds: int,
        temp: float,
        budget: int,
    ) -> str:
        """Multi-turn tool-use loop: prompt → tool_use → tool_result → … → end_turn."""
        from anthropic import BadRequestError

        anthropic_tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.input_schema,
            }
            for t in tools
        ]
        tool_map = {t.name: t for t in tools}

        messages: List[Dict[str, Any]] = [{"role": "user", "content": prompt}]

        payload_base: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": budget,
            "system": system,
            "tools": anthropic_tools,
        }
        if temp is not None:
            payload_base["temperature"] = temp
        if self.model.startswith("claude-opus"):
            payload_base["temperature"] = 1
            payload_base["thinking"] = {"type": "enabled", "budget_tokens": 2048}

        last_response = None
        for _round in range(max_rounds + 1):
            payload = {**payload_base, "messages": messages}
            try:
                response = self.client.messages.create(**payload)
            except BadRequestError as exc:
                msg = str(exc)
                if "thinking" in msg:
                    payload_base.pop("thinking", None)
                    payload = {**payload_base, "messages": messages}
                    response = self.client.messages.create(**payload)
                elif "temperature" in msg:
                    payload_base.pop("temperature", None)
                    payload = {**payload_base, "messages": messages}
                    response = self.client.messages.create(**payload)
                else:
                    raise
            _record_usage("claude", response)
            last_response = response

            if response.stop_reason == "end_turn" or response.stop_reason != "tool_use":
                return _extract_text(response)

            # Claude wants to use tools — execute them
            messages.append({"role": "assistant", "content": response.content})
            tool_results: List[Dict[str, Any]] = []
            for block in response.content:
                if getattr(block, "type", None) == "tool_use":
                    tool = tool_map.get(block.name)
                    if tool:
                        try:
                            result_text = tool.execute(block.input)
                        except Exception as exc:
                            result_text = f"Tool error: {exc}"
                        # Truncate to prevent context overflow
                        if len(result_text) > 8000:
                            result_text = result_text[:8000] + "\n... [truncated]"
                    else:
                        result_text = f"Unknown tool: {block.name}"
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": [{"type": "text", "text": result_text}],
                    })
            messages.append({"role": "user", "content": tool_results})

        # Max rounds exceeded — return whatever text we have
        if last_response:
            return _extract_text(last_response)
        return ""


# ---------------------------------------------------------------------------
# Gemini provider
# ---------------------------------------------------------------------------

class GeminiProvider(LLMProvider):
    """Google Gemini with native Google Search grounding + function calling."""

    def __init__(
        self,
        model: str = "gemini-2.0-flash",
        api_key: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_output_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> None:
        from google import genai

        self.model_name = (model or "").strip()
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()
        self.max_output_tokens = max_output_tokens
        self.default_temperature = temperature
        self.timeout_sec = timeout_sec

    # -- public API ---------------------------------------------------------

    def text(
        self,
        system: str,
        prompt: str,
        *,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        from google.genai import types

        temp = temperature if temperature is not None else self.default_temperature
        budget = max_tokens if max_tokens is not None else self.max_output_tokens

        # Build Gemini tool declarations
        gemini_tools = self._build_gemini_tools(tools)

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temp,
            max_output_tokens=budget,
            tools=gemini_tools if gemini_tools else None,
        )

        if tools:
            return self._agentic_loop_gemini(prompt, config, tools, max_tool_rounds)
        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            logger.warning("Gemini text generation failed: %s", exc)
            return ""
        _record_usage("gemini", response)
        try:
            return response.text or ""
        except (AttributeError, ValueError):
            # response.text may raise if no candidates (e.g., safety filter)
            return ""

    def json(
        self,
        system: str,
        prompt: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
    ) -> Dict[str, Any]:
        schema_text = json.dumps(schema_hint or {}, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return strict JSON only. No markdown.\n"
            f"Schema hint:\n{schema_text}"
        )
        json_system = system + "\n\nYou must respond with valid JSON only."
        temp = min(self.default_temperature, 0.1)

        last_err: Optional[Exception] = None
        for attempt in range(2):
            budget = self.max_output_tokens if attempt == 0 else max(self.max_output_tokens * 2, 6000)
            raw = self.text(
                json_system,
                full_prompt,
                tools=tools,
                max_tool_rounds=max_tool_rounds,
                temperature=temp,
                max_tokens=budget,
            ).strip()
            if raw.startswith("```"):
                lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
                raw = "\n".join(lines).strip()
            try:
                obj = _safe_json_loads(raw)
                break
            except json.JSONDecodeError as e:
                last_err = e
                obj = None
                continue
        else:
            raise last_err  # type: ignore[misc]

        if obj is None:
            obj = _safe_json_loads(raw)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and isinstance(schema_hint, dict) and len(schema_hint) == 1:
            key = next(iter(schema_hint.keys()))
            if isinstance(schema_hint.get(key), list):
                return {key: obj}
        return {"items": obj}

    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str) -> Dict[str, Any]:
        system = (
            "You are the **Chief Editor of a top-tier scientific journal** presiding over a scientific "
            "debate between two competing research proposals. You must select the proposal that is "
            "SCIENTIFICALLY SUPERIOR, not merely better written.\n\n"
            "EVALUATION RUBRIC (use these weighted criteria):\n"
            "1. **Evidence Quality (30%)**: Does the hypothesis cite concrete, verifiable evidence? "
            "Speculation without grounding loses points.\n"
            "2. **Novelty (25%)**: Is this a genuinely new idea, or a minor variation of known work? "
            "Reward bold ideas with solid grounding.\n"
            "3. **Feasibility (25%)**: Can this actually be tested with available methods and resources? "
            "Unfeasible brilliance loses to achievable innovation.\n"
            "4. **Testability (20%)**: Does the hypothesis make specific, falsifiable predictions? "
            "Vague predictions score low.\n\n"
            "DELIBERATION PROCESS:\n"
            "1. For EACH criterion above, state which hypothesis is stronger and WHY "
            "(cite specific evidence from the proposals)\n"
            "2. If one hypothesis has a FATAL FLAW (violates known science, has been conclusively "
            "disproven, is physically impossible), it loses regardless of other scores\n"
            "3. If both hypotheses are of comparable quality across all criteria, declare a DRAW\n\n"
            "VALID VERDICTS: A, B, or DRAW"
        )
        prompt = (
            f"Debate depth: {debate_depth}\n\n"
            "Hypothesis A:\n"
            f"{hypothesis_a}\n\n"
            "Hypothesis B:\n"
            f"{hypothesis_b}\n\n"
            "Evaluate each hypothesis against all 4 rubric criteria, then render your verdict.\n"
            "Return JSON with keys: winner (A/B/DRAW), rationale (detailed reasoning referencing the rubric)."
        )
        return self.json(system, prompt, schema_hint={"winner": "A|B|DRAW", "rationale": "..."})

    # -- internals ----------------------------------------------------------

    def _build_gemini_tools(self, tools: Optional[List[ToolDef]]) -> list:
        """Convert ToolDef list to Gemini function declarations + Google Search."""
        from google.genai import types

        gemini_tools: list = []
        # Always include Google Search grounding (Gemini's killer feature)
        gemini_tools.append(types.Tool(google_search=types.GoogleSearch()))

        if tools:
            func_decls = []
            for t in tools:
                func_decls.append(types.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters=t.input_schema,
                ))
            if func_decls:
                gemini_tools.append(types.Tool(function_declarations=func_decls))
        return gemini_tools

    def _agentic_loop_gemini(
        self,
        prompt: str,
        config: Any,
        tools: List[ToolDef],
        max_rounds: int,
    ) -> str:
        """Multi-turn function calling loop for Gemini."""
        from google.genai import types

        tool_map = {t.name: t for t in tools}

        contents: list = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]
        last_text = ""

        for _round in range(max_rounds + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                logger.warning("Gemini API call failed in agentic loop (round %d): %s", _round, exc)
                return last_text
            _record_usage("gemini", response)
            # Check if there are function calls in the response
            has_function_calls = False
            function_call_parts = []
            text_parts = []

            if response.candidates and response.candidates[0].content:
                for part in response.candidates[0].content.parts:
                    if part.function_call:
                        has_function_calls = True
                        function_call_parts.append(part)
                    elif part.text:
                        text_parts.append(part.text)

            if text_parts:
                last_text = "\n".join(text_parts)

            if not has_function_calls:
                return last_text

            # Add the model's response to conversation
            contents.append(response.candidates[0].content)

            # Execute each function call and build response parts
            fn_response_parts = []
            for part in function_call_parts:
                fc = part.function_call
                tool = tool_map.get(fc.name)
                if tool:
                    try:
                        result_text = tool.execute(dict(fc.args) if fc.args else {})
                    except Exception as exc:
                        result_text = f"Tool error: {exc}"
                    if len(result_text) > 8000:
                        result_text = result_text[:8000] + "\n... [truncated]"
                else:
                    result_text = f"Unknown tool: {fc.name}"
                fn_response_parts.append(types.Part.from_function_response(
                    name=fc.name,
                    response={"result": result_text},
                ))

            contents.append(types.Content(role="user", parts=fn_response_parts))

        return last_text


# ---------------------------------------------------------------------------
# OpenAI provider
# ---------------------------------------------------------------------------

class OpenAIProvider(LLMProvider):
    """OpenAI GPT-4o / o1 with function calling support."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        timeout_sec: float = 120.0,
        max_output_tokens: int = 4096,
        temperature: float = 0.2,
    ) -> None:
        from openai import OpenAI

        self.model = (model or "").strip()
        self.client = (
            OpenAI(api_key=api_key, timeout=timeout_sec)
            if api_key
            else OpenAI(timeout=timeout_sec)
        )
        self.max_output_tokens = max_output_tokens
        self.default_temperature = temperature
        self.timeout_sec = timeout_sec

    # -- public API ---------------------------------------------------------

    def text(
        self,
        system: str,
        prompt: str,
        *,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        temp = temperature if temperature is not None else self.default_temperature
        budget = max_tokens if max_tokens is not None else self.max_output_tokens

        if tools:
            return self._agentic_loop(system, prompt, tools, max_tool_rounds, temp, budget)
        return self._simple_text(system, prompt, temp, budget)

    def json(
        self,
        system: str,
        prompt: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        tools: Optional[List[ToolDef]] = None,
        max_tool_rounds: int = 6,
    ) -> Dict[str, Any]:
        schema_text = json.dumps(schema_hint or {}, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            "Return strict JSON only. Do not include markdown.\n"
            f"Schema hint:\n{schema_text}"
        )
        json_system = system + "\n\nYou must respond with valid JSON only. No markdown formatting."
        temp = min(self.default_temperature, 0.1)

        last_err: Optional[Exception] = None
        for attempt in range(2):
            budget = self.max_output_tokens if attempt == 0 else max(self.max_output_tokens * 2, 6000)
            raw = self.text(
                json_system,
                full_prompt,
                tools=tools,
                max_tool_rounds=max_tool_rounds,
                temperature=temp,
                max_tokens=budget,
            ).strip()
            if raw.startswith("```"):
                lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
                raw = "\n".join(lines).strip()
            try:
                obj = _safe_json_loads(raw)
                break
            except json.JSONDecodeError as e:
                last_err = e
                obj = None
                continue
        else:
            raise last_err  # type: ignore[misc]

        if obj is None:
            obj = _safe_json_loads(raw)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and isinstance(schema_hint, dict) and len(schema_hint) == 1:
            key = next(iter(schema_hint.keys()))
            if isinstance(schema_hint.get(key), list):
                return {key: obj}
        return {"items": obj}

    def judge_pair(self, hypothesis_a: str, hypothesis_b: str, debate_depth: str) -> Dict[str, Any]:
        system = (
            "You are the **Chief Editor of a top-tier scientific journal** presiding over a scientific "
            "debate between two competing research proposals. You must select the proposal that is "
            "SCIENTIFICALLY SUPERIOR, not merely better written.\n\n"
            "EVALUATION RUBRIC (use these weighted criteria):\n"
            "1. **Evidence Quality (30%)**: Does the hypothesis cite concrete, verifiable evidence? "
            "Speculation without grounding loses points.\n"
            "2. **Novelty (25%)**: Is this a genuinely new idea, or a minor variation of known work? "
            "Reward bold ideas with solid grounding.\n"
            "3. **Feasibility (25%)**: Can this actually be tested with available methods and resources? "
            "Unfeasible brilliance loses to achievable innovation.\n"
            "4. **Testability (20%)**: Does the hypothesis make specific, falsifiable predictions? "
            "Vague predictions score low.\n\n"
            "DELIBERATION PROCESS:\n"
            "1. For EACH criterion above, state which hypothesis is stronger and WHY "
            "(cite specific evidence from the proposals)\n"
            "2. If one hypothesis has a FATAL FLAW (violates known science, has been conclusively "
            "disproven, is physically impossible), it loses regardless of other scores\n"
            "3. If both hypotheses are of comparable quality across all criteria, declare a DRAW\n\n"
            "VALID VERDICTS: A, B, or DRAW"
        )
        prompt = (
            f"Debate depth: {debate_depth}\n\n"
            "Hypothesis A:\n"
            f"{hypothesis_a}\n\n"
            "Hypothesis B:\n"
            f"{hypothesis_b}\n\n"
            "Evaluate each hypothesis against all 4 rubric criteria, then render your verdict.\n"
            "Return JSON with keys: winner (A/B/DRAW), rationale (detailed reasoning referencing the rubric)."
        )
        return self.json(system, prompt, schema_hint={"winner": "A|B|DRAW", "rationale": "..."})

    # -- internals ----------------------------------------------------------

    def _simple_text(self, system: str, prompt: str, temp: float, budget: int) -> str:
        """Single-turn text generation (no tools)."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temp,
                max_tokens=budget,
            )
        except Exception as exc:
            logger.warning("OpenAI text generation failed: %s", exc)
            return ""
        _record_usage("openai", response)
        choice = response.choices[0] if response.choices else None
        if choice and choice.message and choice.message.content:
            return choice.message.content.strip()
        return ""

    def _agentic_loop(
        self,
        system: str,
        prompt: str,
        tools: List[ToolDef],
        max_rounds: int,
        temp: float,
        budget: int,
    ) -> str:
        """Multi-turn function calling loop: prompt -> tool_calls -> tool results -> ... -> end."""
        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
        tool_map = {t.name: t for t in tools}

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]

        last_text = ""
        for _round in range(max_rounds + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=openai_tools,
                    temperature=temp,
                    max_tokens=budget,
                )
            except Exception as exc:
                logger.warning("OpenAI API call failed in agentic loop (round %d): %s", _round, exc)
                return last_text
            _record_usage("openai", response)

            choice = response.choices[0] if response.choices else None
            if choice is None:
                return last_text

            message = choice.message

            # Capture any text content
            if message.content:
                last_text = message.content.strip()

            # Check if the model wants to call tools
            if not message.tool_calls:
                return last_text

            # Append the assistant message (with tool_calls) to conversation
            messages.append(message.model_dump())

            # Execute each tool call and append results
            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                try:
                    fn_args = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    fn_args = {}

                tool = tool_map.get(fn_name)
                if tool:
                    try:
                        result_text = tool.execute(fn_args)
                    except Exception as exc:
                        result_text = f"Tool error: {exc}"
                    # Truncate to prevent context overflow
                    if len(result_text) > 8000:
                        result_text = result_text[:8000] + "\n... [truncated]"
                else:
                    result_text = f"Unknown tool: {fn_name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_text,
                })

        # Max rounds exceeded — return whatever text we have
        return last_text


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _extract_text(response: Any) -> str:
    """Extract text from Anthropic response content blocks."""
    parts: list[str] = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "\n".join(parts).strip()


def _safe_json_loads(raw: str) -> Any:
    raw = (raw or "").strip()
    if not raw:
        raise json.JSONDecodeError("Empty response", raw, 0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        extracted = _extract_json_substring(raw)
        if extracted is None:
            raise
        return json.loads(extracted)


def _extract_json_substring(text: str) -> Optional[str]:
    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if 0 <= obj_start < obj_end:
        return text[obj_start : obj_end + 1]
    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if 0 <= arr_start < arr_end:
        return text[arr_start : arr_end + 1]
    m = re.search(r"({[\s\S]*})", text)
    if m:
        return m.group(1)
    m = re.search(r"(\[[\s\S]*\])", text)
    if m:
        return m.group(1)
    return None
