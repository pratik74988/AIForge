"""
Exceptions used by the AIForge Planner.

Planner-specific exceptions prevent provider SDK errors from leaking
into the rest of the application.
"""

from __future__ import annotations

from typing import Any


class PlannerError(Exception):
    """Base exception for Planner failures."""


class LLMError(PlannerError):
    """Base exception for LLM-related failures."""


class LLMRequestError(LLMError):
    """Raised when an LLM request fails."""


class LLMResponseError(LLMError):
    """Raised when an LLM response cannot be interpreted."""


class LLMConfigurationError(LLMError):
    """Raised when the LLM client is incorrectly configured."""


class PlannerValidationError(PlannerError):
    """Raised when an LLM result violates the Planner contract."""

    def __init__(
        self,
        message: str,
        *,
        validation_errors: tuple[dict[str, Any], ...] = (),
    ) -> None:
        super().__init__(message)
        self.validation_errors = validation_errors

    @property
    def is_invalid_recommendation_type(self) -> bool:
        """Whether the failure is an invalid recommendations[].type enum value."""
        return any(
            error.get("type") == "enum"
            and len(error.get("loc", ())) >= 2
            and error["loc"][0] == "recommendations"
            and error["loc"][-1] == "type"
            for error in self.validation_errors
        )