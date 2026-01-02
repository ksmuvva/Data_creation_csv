"""Validator SubAgent - Validates generated data against requirements."""

from typing import Any
from pydantic import BaseModel, Field

from ..providers.base import LLMProvider
from ..schemas.data import DataSchema
from ..schemas.state import ValidationResult


VALIDATOR_SYSTEM_PROMPT = """You are a data quality expert. Your job is to validate generated data
against the original requirements and schema.

When validating, check for:
1. Schema compliance - all required columns present
2. Data type consistency - values match expected types
3. Constraint violations - values within allowed ranges
4. Realism - data makes sense in real-world context
5. Internal consistency - relationships between columns are valid

Be thorough but fair. Minor issues are warnings, major issues cause failure."""


VALIDATOR_PROMPT_TEMPLATE = """Validate this generated data against the requirements:

ORIGINAL REQUEST:
{original_prompt}

SCHEMA:
{schema}

GENERATED DATA SAMPLE (first 10 rows):
{data_sample}

TOTAL ROWS: {total_rows}

Validate the data and report:
1. Does it comply with the schema?
2. Are data types correct?
3. Are values realistic?
4. Are there any issues or inconsistencies?
5. Overall: PASS or FAIL?
"""


class ValidatorAgent:
    """Validator agent that checks generated data quality."""

    def __init__(self, provider: LLMProvider):
        """Initialize the validator agent.

        Args:
            provider: The LLM provider to use.
        """
        self.provider = provider

    async def validate(
        self,
        data: list[dict[str, Any]],
        schema: DataSchema,
        original_prompt: str,
    ) -> ValidationResult:
        """Validate generated data against the schema and requirements.

        Args:
            data: The generated data rows.
            schema: The expected data schema.
            original_prompt: The original user prompt.

        Returns:
            A ValidationResult with pass/fail and details.
        """
        # Take a sample for validation (first 10 rows)
        sample = data[:10]
        sample_str = "\n".join(str(row) for row in sample)

        validation_prompt = VALIDATOR_PROMPT_TEMPLATE.format(
            original_prompt=original_prompt,
            schema=schema.model_dump_json(indent=2),
            data_sample=sample_str,
            total_rows=len(data),
        )

        result = await self.provider.generate_structured(
            validation_prompt,
            ValidationResult,
            system_prompt=VALIDATOR_SYSTEM_PROMPT,
        )

        return result

    def quick_validate(
        self,
        data: list[dict[str, Any]],
        schema: DataSchema,
    ) -> ValidationResult:
        """Perform quick schema validation without LLM.

        Args:
            data: The generated data rows.
            schema: The expected data schema.

        Returns:
            A ValidationResult with pass/fail and details.
        """
        issues = []
        warnings = []

        expected_columns = {col.name for col in schema.columns}

        for i, row in enumerate(data[:5]):  # Check first 5 rows
            row_columns = set(row.keys())

            # Check for missing columns
            missing = expected_columns - row_columns
            if missing:
                issues.append(f"Row {i}: Missing columns: {missing}")

            # Check for extra columns
            extra = row_columns - expected_columns
            if extra:
                warnings.append(f"Row {i}: Extra columns: {extra}")

        passed = len(issues) == 0

        return ValidationResult(
            passed=passed,
            issues=issues,
            warnings=warnings,
            details={"rows_checked": min(5, len(data))},
        )
