"""Load the influenza vaccination coverage data for the October-to-May task."""

from pathlib import Path

import pandas as pd

GROUP_COLUMNS = ["Season/Survey Year", "Geography", "Dimension Type", "Dimension"]
RENAMED_GROUPS = {
    "Greater 65": ">=65 Years",
    "Greater than 18 Years flu": ">=18 Years",
    "Greater than 6 Months flu": ">=6 Months",
}

def load_coverage(path: str | Path) -> pd.DataFrame:
    """Build one row per season, state and population group.

    Each row holds the October coverage, the May coverage of the same season,
    and whether May coverage stayed below 70 percent.

    Parameters
    ----------
    path
        Location of the vaccination coverage CSV file.

    Returns
    -------
    pandas.DataFrame
        Columns: season, state, dimension_type, dimension, october, may and
        below_70.

    Raises
    ------
    ValueError
        If the file lacks a required column or no complete rows remain.
    """
    data = pd.read_csv(path)

    required = [*GROUP_COLUMNS, "Vaccine", "Geography Type", "Month", "Estimate (%)"]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    data = data[
        (data["Vaccine"] == "Seasonal Influenza")
        & (data["Geography Type"] == "States/Local Areas")
        & data["Month"].isin([10, 5])
    ].copy()
    data["Dimension"] = data["Dimension"].replace(RENAMED_GROUPS)
    data["coverage"] = pd.to_numeric(data["Estimate (%)"], errors="coerce")

    table = data.pivot_table(
        index=GROUP_COLUMNS, columns="Month", values="coverage", aggfunc="mean"
    )
    if not {5, 10}.issubset(table.columns):
        raise ValueError("data must contain both October and May rows")

    table = table.rename(columns={10: "october", 5: "may"})[["october", "may"]]
    table = table.dropna().reset_index()
    if table.empty:
        raise ValueError("no season has both October and May coverage")

    table = table.rename(
        columns={
            "Season/Survey Year": "season",
            "Geography": "state",
            "Dimension Type": "dimension_type",
            "Dimension": "dimension",
        }
    )
    table["below_70"] = table["may"] < 70
    return table
