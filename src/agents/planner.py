"""Planner SubAgent - Analyzes prompts and creates data generation plans."""

from typing import Any
from pydantic import BaseModel, Field

from ..providers.base import LLMProvider
from ..schemas.data import DataSchema, ColumnDefinition


class PlanningResult(BaseModel):
    """Result of the planning phase."""

    schema: DataSchema
    generation_strategy: str = Field(
        ..., description="Strategy for generating realistic data"
    )
    reasoning: str = Field(
        ..., description="Explanation of planning decisions"
    )


PLANNER_SYSTEM_PROMPT = """You are a data planning expert. Your job is to analyze natural language
requests for data and create a precise schema for data generation.

When analyzing a request, consider:
1. What columns/fields are explicitly mentioned?
2. What columns are implied but not stated?
3. What data types should each column have?
4. What are realistic value ranges?
5. Are there relationships between columns?

Be thorough but don't over-engineer. Only include columns that are necessary."""


PLANNER_PROMPT_TEMPLATE = """Analyze this data generation request and create a detailed schema:

REQUEST: {prompt}
REQUESTED ROWS: {rows}

Create a schema with:
1. Column definitions (name, type, constraints)
2. Relationships between columns (if any)
3. A strategy for generating realistic data

Think step by step:
- What type of data is being requested?
- What columns are needed?
- What makes this data realistic?
"""


class PlannerAgent:
    """Planner agent that analyzes prompts and creates generation schemas."""

    def __init__(self, provider: LLMProvider):
        """Initialize the planner agent.

        Args:
            provider: The LLM provider to use.
        """
        self.provider = provider

    async def plan(self, prompt: str, requested_rows: int = 100) -> PlanningResult:
        """Analyze the prompt and create a data generation plan.

        Args:
            prompt: The user's natural language request.
            requested_rows: Number of rows to generate.

        Returns:
            A PlanningResult containing the schema and strategy.
        """
        planning_prompt = PLANNER_PROMPT_TEMPLATE.format(
            prompt=prompt,
            rows=requested_rows,
        )

        result = await self.provider.generate_structured(
            planning_prompt,
            PlanningResult,
            system_prompt=PLANNER_SYSTEM_PROMPT,
        )

        return result

    def extract_column_names(self, result: PlanningResult) -> list[str]:
        """Extract column names from a planning result.

        Args:
            result: The planning result.

        Returns:
            List of column names.
        """
        return [col.name for col in result.schema.columns]
