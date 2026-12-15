"""Tests for the death-count cleaning function (tiny hand-made tables)."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.cleaning import (
    HIGH_BURDEN_DEATHS,
    clean_deaths,
    feature_columns,
    render_config,
)
from dsm_project.config import load_config
from dsm_project.data.csv_adapter import CSVProjectAdapter

COLUMNS = [
    "Data As Of",
    "Start Week",
    "End Week",
    "MMWRyear",
    "MMWRweek",
    "Week Ending Date",
    "Group",
    "Indicator",
    "Jurisdiction",
    "Age Group",
    "COVID-19 Deaths",
    "Total Deaths",
    "Pneumonia Deaths",
    "Influenza Deaths",
    "Pneumonia or Influenza",
    "Pneumonia, Influenza, or COVID-19 Deaths",
    "Footnote",
]


def _row(juris, age, flu, week="1", date="01/04/2020", group="By Week"):
    return [
        "11/02/2023",
        "12/29/2019",
        date,
        "2020",
        week,
        date,
        group,
        "Week-ending",
        juris,
        age,
        "5",
        "60,028",
        "4,102",
        flu,
        "4,534",
        "4,534",
        None,
    ]


def deaths_raw() -> pd.DataFrame:
    rows = [
        # Week 1: all-ages influenza deaths = 432 (>= threshold -> high burden)
        _row("United States", "All Ages", "432"),
        _row("United States", "0-17 years", "22"),
        _row("United States", "18-64 years", "183"),
        _row("United States", "65 years and over", "227"),
        # Week 2: all-ages = 40 (< threshold)
        _row("United States", "All Ages", "40", "2", "01/11/2020"),
        _row("United States", "0-17 years", "1", "2", "01/11/2020"),
        _row("United States", "18-64 years", "9", "2", "01/11/2020"),
        # 65+ is suppressed (blank) in week 2 -> that row must be dropped
        _row("United States", "65 years and over", None, "2", "01/11/2020"),
        # Rows that must be ignored
        _row("HHS Region 6", "0-17 years", "0"),
        _row("United States", "0-17 years", "99", group="By Year"),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def test_keeps_only_national_weekly_age_group_rows() -> None:
    tidy = clean_deaths(deaths_raw())
    assert set(tidy["jurisdiction"]) == {"United States"}
    assert "All Ages" not in set(tidy["age_group"])
    assert len(tidy) == 5  # 3 + 3 age rows, minus the suppressed one
    assert tidy.attrs["rows_dropped"] == 1


def test_parses_numbers_with_commas_and_blanks() -> None:
    tidy = clean_deaths(deaths_raw())
    assert tidy["influenza_deaths"].notna().all()
    assert tidy["influenza_deaths"].dtype.kind == "f"
    assert (
        tidy.loc[tidy["influenza_deaths"] == 183, "age_group"].item() == "18-64 years"
    )


def test_high_burden_label_uses_the_all_ages_total_of_the_same_week() -> None:
    tidy = clean_deaths(deaths_raw())
    assert HIGH_BURDEN_DEATHS == 100
    week_one = tidy[tidy["mmwr_week"] == 1]
    week_two = tidy[tidy["mmwr_week"] == 2]
    assert (week_one["high_burden_week"] == 1).all()
    assert (week_two["high_burden_week"] == 0).all()


def test_label_threshold_is_inclusive() -> None:
    raw = deaths_raw()
    raw.loc[
        (raw["Age Group"] == "All Ages") & (raw["MMWRweek"] == "2"), "Influenza Deaths"
    ] = "100"
    tidy = clean_deaths(raw)
    assert (tidy[tidy["mmwr_week"] == 2]["high_burden_week"] == 1).all()


def test_identifiers_are_unique_and_rows_are_in_time_order() -> None:
    tidy = clean_deaths(deaths_raw())
    assert tidy["observation_id"].is_unique
    assert tidy["week_ending_date"].is_monotonic_increasing


def test_week_encoding_lies_on_the_unit_circle() -> None:
    tidy = clean_deaths(deaths_raw())
    radius = tidy["x_week_sin"] ** 2 + tidy["x_week_cos"] ** 2
    np.testing.assert_allclose(radius, 1.0)


def test_age_group_is_one_hot() -> None:
    tidy = clean_deaths(deaths_raw())
    age = [c for c in tidy.columns if c.startswith("x_age_")]
    assert len(age) == 3
    assert (tidy[age].sum(axis=1) == 1).all()


def test_features_never_contain_the_target_or_its_components() -> None:
    tidy = clean_deaths(deaths_raw())
    features = feature_columns(tidy)
    assert "x_covid_deaths" in features and "x_pneumonia_deaths" in features
    for name in features:
        for banned in ("influenza", "total", "pnic", "burden", "all_ages"):
            assert banned not in name
    assert tidy[features].notna().all().all()


def test_missing_column_raises() -> None:
    with pytest.raises(ValueError, match="missing expected columns"):
        clean_deaths(deaths_raw().drop(columns=["Pneumonia Deaths"]))


def test_unknown_jurisdiction_raises() -> None:
    with pytest.raises(ValueError, match="No weekly rows"):
        clean_deaths(deaths_raw(), jurisdiction="Atlantis")


def test_rendered_config_round_trips_through_the_real_adapter(tmp_path: Path) -> None:
    tidy = clean_deaths(deaths_raw())
    (tmp_path / "data" / "processed").mkdir(parents=True)
    tidy.to_csv(tmp_path / "data" / "processed" / "d.csv", index=False)
    (tmp_path / "configs").mkdir()
    text = render_config(
        project_name="t",
        intended_user="t",
        dataset_name="t",
        source="s",
        license_text="l",
        csv_path="data/processed/d.csv",
        observation_unit="row",
        features=feature_columns(tidy),
        tasks={
            "regression": {
                "name": "r",
                "target": "influenza_deaths",
                "metric": "root_mean_squared_error",
            },
            "classification": {
                "name": "c",
                "target": "high_burden_week",
                "metric": "balanced_accuracy",
            },
        },
    )
    config_file = tmp_path / "configs" / "d.toml"
    config_file.write_text(text, encoding="utf-8")

    assert tomllib.loads(text)["dataset"]["feature_columns"] == feature_columns(tidy)
    dataset = CSVProjectAdapter().load(load_config(config_file))
    assert len(dataset.observations) == 5
    assert dataset.tasks["classification"].target_column == "high_burden_week"
