"""Generator SubAgent - Creates data based on the plan."""

from typing import Any
from pydantic import BaseModel, Field

from ..providers.base import LLMProvider
from ..schemas.data import DataSchema, GeneratedData, GeneratedRow


class GenerationResult(BaseModel):
    """Result of the generation phase."""

    rows: list[dict[str, Any]] = Field(
        ..., description="List of generated data rows"
    )
    notes: str = Field(
        default="", description="Notes about the generation process"
    )


GENERATOR_SYSTEM_PROMPT = """You are a data generation expert. Your job is to generate realistic,
consistent data based on the provided schema.

When generating data:
1. Follow the schema exactly
2. Make data realistic and internally consistent
3. Respect any constraints (min, max, patterns)
4. Maintain relationships between columns
5. Vary the data to avoid repetitive patterns

Generate diverse, realistic data that could plausibly exist in a real database."""


GENERATOR_PROMPT_TEMPLATE = """Generate {rows} rows of data based on this schema:

SCHEMA:
{schema}

STRATEGY:
{strategy}

ORIGINAL REQUEST:
{original_prompt}

Generate exactly {rows} rows. Each row must follow the schema precisely.
Ensure variety and realism in the data.
"""


class GeneratorAgent:
    """Generator agent that creates data based on the plan."""

    def __init__(self, provider: LLMProvider):
        """Initialize the generator agent.

        Args:
            provider: The LLM provider to use.
        """
        self.provider = provider

    async def generate(
        self,
        schema: DataSchema,
        strategy: str,
        original_prompt: str,
        rows: int = 100,
    ) -> GenerationResult:
        """Generate data based on the schema and strategy.

        Args:
            schema: The data schema to follow.
            strategy: The generation strategy.
            original_prompt: The original user prompt.
            rows: Number of rows to generate.

        Returns:
            A GenerationResult containing the generated rows.
        """
        generation_prompt = GENERATOR_PROMPT_TEMPLATE.format(
            rows=rows,
            schema=schema.model_dump_json(indent=2),
            strategy=strategy,
            original_prompt=original_prompt,
        )

        result = await self.provider.generate_structured(
            generation_prompt,
            GenerationResult,
            system_prompt=GENERATOR_SYSTEM_PROMPT,
        )

        return result

    async def generate_batch(
        self,
        schema: DataSchema,
        strategy: str,
        original_prompt: str,
        total_rows: int,
        batch_size: int = 50,
    ) -> list[dict[str, Any]]:
        """Generate data in batches for large datasets.

        Args:
            schema: The data schema to follow.
            strategy: The generation strategy.
            original_prompt: The original user prompt.
            total_rows: Total number of rows to generate.
            batch_size: Number of rows per batch.

        Returns:
            List of all generated rows.
        """
        all_rows: list[dict[str, Any]] = []
        remaining = total_rows

        while remaining > 0:
            current_batch = min(batch_size, remaining)
            result = await self.generate(
                schema=schema,
                strategy=strategy,
                original_prompt=original_prompt,
                rows=current_batch,
            )
            all_rows.extend(result.rows)
            remaining -= current_batch

        return all_rows
