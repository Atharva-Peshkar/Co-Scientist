"""Input validation and sanitization for the co-scientist pipeline."""

from __future__ import annotations

import re


class ValidationError(ValueError):
    """Raised when pipeline input fails validation."""


def validate_goal(goal: str) -> str:
    """Validate and return a cleaned research goal string.

    Raises ``ValidationError`` on invalid input.
    """
    if not goal or not goal.strip():
        raise ValidationError("Research goal must not be empty.")
    goal = goal.strip()
    if len(goal) > 2000:
        raise ValidationError(
            f"Research goal is too long ({len(goal)} chars, max 2000)."
        )
    # Block shell metacharacters that could be injected into prompts/commands
    _DANGEROUS = re.compile(r"[`$;|&<>]")
    if _DANGEROUS.search(goal):
        raise ValidationError(
            "Research goal contains disallowed shell metacharacters: ` $ ; | & < >"
        )
    return goal


def validate_constraints(constraints: dict) -> dict:
    """Validate constraints dict. Returns the dict unchanged if valid."""
    serialized = str(constraints)
    if len(serialized) > 5000:
        raise ValidationError(
            f"Constraints too large ({len(serialized)} chars, max 5000)."
        )
    return constraints


def sanitize_remote_path(path: str) -> str:
    """Sanitize a remote file path to prevent SSH command injection.

    Only allows alphanumeric, ``/``, ``_``, ``-``, ``.`` characters.
    Raises ``ValidationError`` on disallowed characters.
    """
    path = path.strip()
    if not path:
        raise ValidationError("Remote path must not be empty.")
    _SAFE_PATH = re.compile(r"^[a-zA-Z0-9/_.\-~]+$")
    if not _SAFE_PATH.match(path):
        raise ValidationError(
            f"Remote path contains disallowed characters: {path!r}"
        )
    # Prevent directory traversal via ..
    if ".." in path:
        raise ValidationError(
            f"Remote path must not contain '..': {path!r}"
        )
    return path
