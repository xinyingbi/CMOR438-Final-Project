"""Turn the raw CDC provisional death-count download into a tidy table.

Every function is pure (DataFrame in, DataFrame out) so it can be tested with
tiny hand-made tables.  Model inputs all start with ``x_``; targets and
bookkeeping columns never do.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

FEATURE_PREFIX = "x_"
WEEKS_PER_YEAR = 52.0
# Label rule, declared before modelling: a week is "high burden" when national
# influenza deaths (all ages) reach this many in the week.
HIGH_BURDEN_DEATHS = 100

DEATHS_REQUIRED = (
    "Group",
    "MMWRweek",
    "Week Ending Date",
    "Jurisdiction",
    "Age Group",
    "COVID-19 Deaths",
    "Pneumonia Deaths",
    "Influenza Deaths",
)


def _slug(text: object) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(text)).strip("_").lower()


def _to_number(series: pd.Series) -> pd.Series:
    """Parse '60,028' or '43'; blanks (suppressed counts) become NaN."""
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce")


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return the model-input columns (those starting with ``x_``)."""
    return [c for c in frame.columns if c.startswith(FEATURE_PREFIX)]


def clean_deaths(
    raw: pd.DataFrame,
    *,
    jurisdiction: str = "United States",
) -> pd.DataFrame:
    """Tidy the CDC provisional death counts (weekly rows, one jurisdiction).

    One output row = one age group in one week.  Counts of 1-9 are suppressed
    by CDC and arrive as blanks; rows with a blank target or feature are
    dropped and counted in ``result.attrs['rows_dropped']``.  National rows have
    no suppression, which is why the default is ``United States``.

    Features are the annual cycle (sine and cosine of the MMWR week), COVID-19
    deaths, pneumonia deaths and age group.  Excluded on purpose:
    'Pneumonia or Influenza' and the combined column (each equals pneumonia plus
    influenza, so the target could be recovered) and 'Total Deaths' (it
    contains the target as one component).
    """
    missing = [c for c in DEATHS_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw file is missing expected columns: {missing}")

    rows = raw[raw["Group"].astype(str).str.strip() == "By Week"]
    rows = rows[rows["Jurisdiction"].astype(str).str.strip() == jurisdiction]
    if rows.empty:
        raise ValueError(f"No weekly rows found for jurisdiction {jurisdiction!r}")

    table = pd.DataFrame(
        {
            "jurisdiction": rows["Jurisdiction"].astype(str).str.strip(),
            "age_group": rows["Age Group"].astype(str).str.strip(),
            "week_ending_date": pd.to_datetime(
                rows["Week Ending Date"], format="%m/%d/%Y", errors="coerce"
            ),
            "mmwr_week": _to_number(rows["MMWRweek"]),
            "covid_deaths": _to_number(rows["COVID-19 Deaths"]),
            "pneumonia_deaths": _to_number(rows["Pneumonia Deaths"]),
            "influenza_deaths": _to_number(rows["Influenza Deaths"]),
        }
    )

    # Week-level label: from the 'All Ages' row of the same week.
    all_ages = table[table["age_group"] == "All Ages"].set_index("week_ending_date")
    weekly_total = all_ages["influenza_deaths"]
    table["all_ages_influenza_deaths"] = table["week_ending_date"].map(weekly_total)
    table = table[table["age_group"] != "All Ages"]

    needed = [
        "week_ending_date",
        "mmwr_week",
        "covid_deaths",
        "pneumonia_deaths",
        "influenza_deaths",
        "all_ages_influenza_deaths",
    ]
    keep = table[needed].notna().all(axis=1)
    dropped = int((~keep).sum())
    out = table.loc[keep].sort_values(["week_ending_date", "age_group"])
    out = out.reset_index(drop=True)

    out["high_burden_week"] = (
        out["all_ages_influenza_deaths"] >= HIGH_BURDEN_DEATHS
    ).astype(int)
    out.insert(0, "observation_id", np.arange(len(out)))

    angle = 2.0 * np.pi * out["mmwr_week"] / WEEKS_PER_YEAR
    out["x_week_sin"] = np.sin(angle)
    out["x_week_cos"] = np.cos(angle)
    out["x_covid_deaths"] = out["covid_deaths"]
    out["x_pneumonia_deaths"] = out["pneumonia_deaths"]

    dummies = pd.get_dummies(out["age_group"], dtype=int)
    dummies.columns = [f"{FEATURE_PREFIX}age_{_slug(c)}" for c in dummies.columns]
    result = pd.concat([out, dummies], axis=1)
    result.attrs["rows_dropped"] = dropped
    return result


def _toml_list(values: list[str]) -> str:
    body = ",\n".join(f"  {json.dumps(v)}" for v in values)
    return f"[\n{body},\n]"


def render_config(
    *,
    project_name: str,
    intended_user: str,
    dataset_name: str,
    source: str,
    license_text: str,
    csv_path: str,
    observation_unit: str,
    features: list[str],
    tasks: dict[str, dict[str, str]],
    random_state: int = 438,
    test_fraction: float = 0.25,
) -> str:
    """Build the text of a project TOML file (strings are JSON-escaped)."""
    q = json.dumps
    lines = [
        "[project]",
        f"name = {q(project_name)}",
        f"intended_user = {q(intended_user)}",
        "",
        "[dataset]",
        'adapter = "csv"',
        f"name = {q(dataset_name)}",
        f"source = {q(source)}",
        f"license = {q(license_text)}",
        f"path = {q(csv_path)}",
        f"observation_unit = {q(observation_unit)}",
        'identifier = "observation_id"',
        f"feature_columns = {_toml_list(features)}",
        "",
    ]
    for kind, spec in tasks.items():
        lines += [
            f"[tasks.{kind}]",
            f"name = {q(spec['name'])}",
            f"target = {q(spec['target'])}",
            f"metric = {q(spec['metric'])}",
            "",
        ]
    lines += [
        "[split]",
        f"random_state = {random_state}",
        f"test_fraction = {test_fraction}",
        "",
    ]
    return "\n".join(lines)
