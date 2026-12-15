import pandas as pd
import pytest

from dsm_project.data.coverage import load_coverage

COLUMNS = [
    "Vaccine",
    "Geography Type",
    "Geography",
    "Season/Survey Year",
    "Month",
    "Dimension Type",
    "Dimension",
    "Estimate (%)",
]


def _row(
    month, estimate, season="2019-20", state="Texas", vaccine="Seasonal Influenza"
):
    return [
        vaccine,
        "States/Local Areas",
        state,
        season,
        month,
        "Age",
        ">=6 Months",
        estimate,
    ]


def _write(tmp_path, rows):
    path = tmp_path / "coverage.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


def test_pairs_october_and_may_and_flags_below_70(tmp_path):
    rows = [
        _row(10, "30.0"),
        _row(5, "45.0"),
        _row(10, "50.0", state="Ohio"),
        _row(5, "72.0", state="Ohio"),
    ]
    table = load_coverage(_write(tmp_path, rows)).set_index("state")

    assert table.loc["Texas", "october"] == 30.0
    assert table.loc["Texas", "may"] == 45.0
    assert table.loc["Texas", "below_70"]
    assert not table.loc["Ohio", "below_70"]


def test_drops_unreported_and_unpaired_rows(tmp_path):
    rows = [
        _row(10, "30.0"),
        _row(5, "NR †"),
        _row(10, "40.0", state="Ohio"),
        _row(5, "50.0", state="Utah"),
        _row(10, "20.0", state="Utah"),
        _row(10, "9.0", vaccine="Other"),
    ]
    table = load_coverage(_write(tmp_path, rows))

    assert list(table["state"]) == ["Utah"]


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Vaccine": ["x"]}).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_coverage(path)

def test_renamed_group_matches_the_old_label(tmp_path):
    rows = [
        _row(10, "30.0", season="2022-23"),
        _row(5, "45.0", season="2022-23"),
        _row(10, "32.0", season="2023-24"),
        _row(5, "46.0", season="2023-24"),
    ]
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame.loc[frame["Season/Survey Year"] == "2023-24", "Dimension"] = "Greater 65"
    frame.loc[frame["Season/Survey Year"] == "2022-23", "Dimension"] = ">=65 Years"
    path = tmp_path / "coverage.csv"
    frame.to_csv(path, index=False)

    table = load_coverage(path)

    assert list(table["dimension"].unique()) == [">=65 Years"]
