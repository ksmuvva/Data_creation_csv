"""CSV export tool."""

import csv
from pathlib import Path
from typing import Any

import pandas as pd


class CSVWriter:
    """Tool for writing data to CSV files."""

    def __init__(self, output_dir: str = "./output"):
        """Initialize the CSV writer.

        Args:
            output_dir: Directory for output files.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write(
        self,
        data: list[dict[str, Any]],
        filename: str = "generated_data.csv",
    ) -> Path:
        """Write data to a CSV file.

        Args:
            data: List of dictionaries to write.
            filename: Output filename.

        Returns:
            Path to the written file.
        """
        output_path = self.output_dir / filename

        if not data:
            raise ValueError("No data to write")

        # Use pandas for reliable CSV writing
        df = pd.DataFrame(data)
        df.to_csv(output_path, index=False)

        return output_path

    def write_with_schema(
        self,
        data: list[dict[str, Any]],
        column_order: list[str],
        filename: str = "generated_data.csv",
    ) -> Path:
        """Write data to CSV with specific column order.

        Args:
            data: List of dictionaries to write.
            column_order: Ordered list of column names.
            filename: Output filename.

        Returns:
            Path to the written file.
        """
        output_path = self.output_dir / filename

        if not data:
            raise ValueError("No data to write")

        df = pd.DataFrame(data)

        # Reorder columns
        available_cols = [c for c in column_order if c in df.columns]
        df = df[available_cols]

        df.to_csv(output_path, index=False)

        return output_path
