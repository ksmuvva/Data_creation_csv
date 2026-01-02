"""Reflector SubAgent - Self-reflection for improving data quality."""

from typing import Any
from pydantic import BaseModel, Field

from ..providers.base import LLMProvider
from ..schemas.state import ValidationResult, ReflectionResult


REFLECTOR_SYSTEM_PROMPT = """You are a self-reflection expert for data quality improvement.

Your job is to:
1. Analyze validation failures
2. Understand the root cause
3. Propose specific, actionable fixes
4. Determine if another iteration would help

Be honest about confidence levels. If you're not sure a fix will work, say so.
If the same issues keep appearing, recognize we may be stuck."""


REFLECTOR_PROMPT_TEMPLATE = """Analyze the validation failure and propose improvements:

ORIGINAL REQUEST:
{original_prompt}

VALIDATION RESULT:
{validation_result}

CURRENT ITERATION: {iteration} of {max_iterations}

PREVIOUS ISSUES (if any):
{previous_issues}

Analyze:
1. What specifically went wrong?
2. Why did this happen?
3. What concrete fixes can we apply?
4. How confident are you these fixes will work? (1-10)
5. Should we try another iteration?

Consider:
- Are we making progress or going in circles?
- Is the issue with the data or the expectations?
- Would more iterations help or are we at a dead end?
"""


class ReflectorAgent:
    """Reflector agent for self-improvement loops."""

    def __init__(self, provider: LLMProvider):
        """Initialize the reflector agent.

        Args:
            provider: The LLM provider to use.
        """
        self.provider = provider
        self.issue_history: list[str] = []

    async def reflect(
        self,
        validation_result: ValidationResult,
        original_prompt: str,
        iteration: int,
        max_iterations: int = 3,
    ) -> ReflectionResult:
        """Analyze validation failure and propose improvements.

        Args:
            validation_result: The failed validation result.
            original_prompt: The original user prompt.
            iteration: Current iteration number.
            max_iterations: Maximum allowed iterations.

        Returns:
            A ReflectionResult with analysis and recommendations.
        """
        # Track issues for detecting loops
        current_issues = "\n".join(validation_result.issues)
        previous_issues = "\n".join(self.issue_history) if self.issue_history else "None"

        reflection_prompt = REFLECTOR_PROMPT_TEMPLATE.format(
            original_prompt=original_prompt,
            validation_result=validation_result.model_dump_json(indent=2),
            iteration=iteration,
            max_iterations=max_iterations,
            previous_issues=previous_issues,
        )

        result = await self.provider.generate_structured(
            reflection_prompt,
            ReflectionResult,
            system_prompt=REFLECTOR_SYSTEM_PROMPT,
        )

        # Update history
        self.issue_history.append(current_issues)

        return result

    def detect_loop(self, current_issues: list[str], threshold: float = 0.8) -> bool:
        """Detect if we're stuck in a loop with the same issues.

        Args:
            current_issues: Current validation issues.
            threshold: Similarity threshold for loop detection.

        Returns:
            True if we appear to be stuck in a loop.
        """
        if len(self.issue_history) < 2:
            return False

        current_set = set(current_issues)

        # Check last 2 iterations
        for past in self.issue_history[-2:]:
            past_set = set(past.split("\n"))
            if past_set:
                overlap = len(current_set & past_set) / len(current_set | past_set)
                if overlap >= threshold:
                    return True

        return False

    def reset(self) -> None:
        """Reset the issue history for a new generation."""
        self.issue_history = []
