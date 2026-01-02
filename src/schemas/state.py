"""State definitions for the LangGraph agent workflow."""

from dataclasses import dataclass, field
from typing import Any
from pydantic import BaseModel


class ValidationResult(BaseModel):
    """Result of data validation."""

    passed: bool
    issues: list[str] = []
    warnings: list[str] = []
    details: dict[str, Any] = {}


class ReflectionResult(BaseModel):
    """Result of self-reflection analysis."""

    issue_analysis: str
    root_cause: str
    proposed_fixes: list[str]
    confidence: int  # 1-10
    should_continue: bool
    reasoning: str


@dataclass
class AgentState:
    """State object for the LangGraph workflow.

    This state is passed between all agents and tracks the
    entire data generation workflow.
    """

    # Input
    prompt: str = ""
    requested_rows: int = 100

    # Planning outputs
    schema: dict[str, Any] = field(default_factory=dict)
    generation_strategy: str = ""

    # Generated data
    data: list[dict[str, Any]] = field(default_factory=list)

    # Validation
    validation_result: ValidationResult | None = None

    # Reflection
    reflection_result: ReflectionResult | None = None
    iteration: int = 0
    max_iterations: int = 3

    # Tracking
    messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Check if current data passed validation."""
        return self.validation_result is not None and self.validation_result.passed

    def should_continue_reflection(self) -> bool:
        """Determine if another reflection iteration is needed."""
        if self.iteration >= self.max_iterations:
            return False
        if self.is_valid:
            return False
        if self.reflection_result and self.reflection_result.confidence >= 8:
            return False
        return True

    def add_message(self, message: str) -> None:
        """Add a tracking message."""
        self.messages.append(message)

    def add_error(self, error: str) -> None:
        """Add an error message."""
        self.errors.append(error)
