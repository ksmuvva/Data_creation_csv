"""Data schemas for structured data generation."""

from typing import Any, Literal
from pydantic import BaseModel, Field


class ColumnDefinition(BaseModel):
    """Definition of a single column in the data schema."""

    name: str = Field(..., description="Column name")
    data_type: Literal["string", "integer", "float", "date", "boolean", "email", "phone"] = Field(
        ..., description="Data type for the column"
    )
    description: str = Field(default="", description="Description of what this column represents")
    constraints: dict[str, Any] = Field(
        default_factory=dict,
        description="Constraints like min, max, pattern, required, etc.",
    )
    examples: list[str] = Field(
        default_factory=list,
        description="Example values for this column",
    )


class DataSchema(BaseModel):
    """Schema definition for generated data."""

    columns: list[ColumnDefinition] = Field(..., description="List of column definitions")
    description: str = Field(default="", description="Overall description of the dataset")
    relationships: list[str] = Field(
        default_factory=list,
        description="Relationships between columns (e.g., 'hire_date > birth_date')",
    )


class GeneratedRow(BaseModel):
    """A single row of generated data."""

    values: dict[str, Any] = Field(..., description="Column name to value mapping")


class GeneratedData(BaseModel):
    """Container for all generated data."""

    schema: DataSchema = Field(..., description="The schema used for generation")
    rows: list[GeneratedRow] = Field(default_factory=list, description="Generated data rows")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata about the generation process",
    )

    @property
    def row_count(self) -> int:
        """Get the number of rows."""
        return len(self.rows)

    def to_records(self) -> list[dict[str, Any]]:
        """Convert to list of dictionaries for pandas/CSV export."""
        return [row.values for row in self.rows]
