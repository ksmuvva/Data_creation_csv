"""Data manipulation tools."""

from typing import Any


class DataTools:
    """Utility tools for data manipulation."""

    @staticmethod
    def merge_rows(
        original: list[dict[str, Any]],
        fixed: list[dict[str, Any]],
        indices: list[int],
    ) -> list[dict[str, Any]]:
        """Merge fixed rows back into original data.

        Args:
            original: Original data rows.
            fixed: Fixed replacement rows.
            indices: Indices of rows to replace.

        Returns:
            Merged data with fixes applied.
        """
        result = original.copy()

        for i, idx in enumerate(indices):
            if idx < len(result) and i < len(fixed):
                result[idx] = fixed[i]

        return result

    @staticmethod
    def sample_data(
        data: list[dict[str, Any]],
        n: int = 10,
    ) -> list[dict[str, Any]]:
        """Get a sample of the data.

        Args:
            data: Full data list.
            n: Number of samples.

        Returns:
            Sampled data.
        """
        return data[:n]

    @staticmethod
    def validate_schema_compliance(
        data: list[dict[str, Any]],
        expected_columns: list[str],
    ) -> tuple[bool, list[str]]:
        """Check if data complies with expected schema.

        Args:
            data: Data to validate.
            expected_columns: Expected column names.

        Returns:
            Tuple of (is_valid, list of issues).
        """
        issues = []
        expected_set = set(expected_columns)

        for i, row in enumerate(data):
            row_cols = set(row.keys())

            missing = expected_set - row_cols
            if missing:
                issues.append(f"Row {i}: Missing columns {missing}")

        return len(issues) == 0, issues
