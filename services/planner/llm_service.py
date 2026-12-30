from __future__ import annotations

from dataclasses import replace
from typing import Protocol

from .exceptions import LLMError, PlannerValidationError
from .models.planner_result import PlannerResult
from .prompt import PlannerPromptBuilder
from .response_parser import PlannerResponseParser

MAX_VALIDATION_RETRIES = 1


class LLMProvider(Protocol):
    """Interface required by LLMService from an LLM provider."""

    def generate(self, prompt) -> str:
        ...


class LLMService:
    """
    Coordinates prompt construction, LLM invocation, and response parsing.

    Invalid recommendation types trigger a bounded retry with the Pydantic
    validation error supplied back to the LLM as correction feedback.
    The service does not know which LLM provider is being used.
    """

    def __init__(
        self,
        provider: LLMProvider,
        prompt_builder: PlannerPromptBuilder | None = None,
        response_parser: PlannerResponseParser | None = None,
        *,
        max_validation_retries: int = MAX_VALIDATION_RETRIES,
    ) -> None:
        if max_validation_retries < 0:
            raise ValueError("max_validation_retries must be non-negative.")

        self._provider = provider
        self._prompt_builder = prompt_builder or PlannerPromptBuilder()
        self._response_parser = response_parser or PlannerResponseParser()
        self._max_validation_retries = max_validation_retries

    def generate(self, context) -> PlannerResult:
        current_context = context

        for attempt in range(self._max_validation_retries + 1):
            prompt = self._prompt_builder.build(current_context)

            try:
                response = self._provider.generate(prompt)
            except Exception as exc:
                raise LLMError(
                    f"LLM provider request failed: {exc}"
                ) from exc

            try:
                return self._response_parser.parse(response)
            except PlannerValidationError as exc:
                if (
                    attempt >= self._max_validation_retries
                    or not exc.is_invalid_recommendation_type
                ):
                    raise

                current_context = replace(
                    current_context,
                    validation_feedback=str(exc),
                )

        raise AssertionError("Unreachable: validation retry loop must return or raise.")
