"""Build the tidy deaths CSV and its config from the raw CDC download.

Run from the repository root:  uv run python scripts/clean_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dsm_project.cleaning import (
    HIGH_BURDEN_DEATHS,
    clean_deaths,
    feature_columns,
    render_config,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DEATHS = (
    ROOT
    / "data"
    / "Provisional_Death_Counts_for_Influenza,_Pneumonia,_and_COVID-19_20261213.csv"
)
PROCESSED = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
SOURCE_NOTE = (
    "CDC NCHS Provisional Death Counts for Influenza, Pneumonia, and COVID-19, "
    "data.cdc.gov (see docs/DATASET_CARD.md)"
)
LICENSE_NOTE = "Public CDC data; confirm terms on the data.cdc.gov dataset page"


def main() -> None:
    if not RAW_DEATHS.is_file():
        raise SystemExit(f"Raw file not found: {RAW_DEATHS}")
    raw = pd.read_csv(RAW_DEATHS, dtype=str, encoding="utf-8-sig")

    tidy = clean_deaths(raw)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(PROCESSED / "flu_deaths_tidy.csv", index=False)

    config_text = render_config(
        project_name="U.S. influenza mortality surveillance",
        intended_user="A public-health analyst tracking weekly influenza deaths",
        dataset_name="CDC provisional weekly death counts, United States (tidy)",
        source=SOURCE_NOTE,
        license_text=LICENSE_NOTE,
        csv_path="data/processed/flu_deaths_tidy.csv",
        observation_unit="one age group in one week in the United States",
        features=feature_columns(tidy),
        tasks={
            "regression": {
                "name": "estimate weekly influenza deaths",
                "target": "influenza_deaths",
                "metric": "root_mean_squared_error",
            },
            "classification": {
                "name": (
                    f"flag a week with at least {HIGH_BURDEN_DEATHS} "
                    "national influenza deaths"
                ),
                "target": "high_burden_week",
                "metric": "balanced_accuracy",
            },
        },
    )
    (CONFIGS / "flu_deaths.toml").write_text(config_text, encoding="utf-8")

    print(f"rows kept: {len(tidy)}  dropped: {tidy.attrs['rows_dropped']}")
    print(
        f"weeks: {tidy['week_ending_date'].min().date()} to "
        f"{tidy['week_ending_date'].max().date()}"
    )
    print("features:", feature_columns(tidy))
    print("high_burden_week counts (rows):")
    print(tidy["high_burden_week"].value_counts().to_string())


if __name__ == "__main__":
    main()
