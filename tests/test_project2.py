import os

import pandas as pd

from conftest import DATA_DIR
from project2.project2_logic import FEATURES, count_items, parse_dates, run_project2


def test_parse_dates_handles_all_formats_in_the_data():
    parsed = parse_dates(pd.Series(["2023/4/3", "2023-04-05", "03-04-2023", None, "garbage"]))
    assert list(parsed[:3].dt.strftime("%Y-%m-%d")) == ["2023-04-03", "2023-04-05", "2023-04-03"]
    assert parsed[3:].isna().all()


def test_count_items_ignores_blanks_and_missing_values():
    assert count_items("milk, , eggs") == 2
    assert count_items("bread; butter; milk") == 3
    assert count_items(float("nan")) == 0
    assert count_items(None) == 0


def test_sample_dataset_runs_and_reports_accuracy():
    df = pd.read_csv(os.path.join(DATA_DIR, "project2_unclean.csv"))
    result = run_project2(df)
    assert 0.0 <= result["metrics"]["accuracy"] <= 1.0
    # Most rows have a readable date once every format is handled.
    assert len(result["processed_df"]) > 400


def test_target_column_is_not_used_as_a_feature():
    # The label is "Amount above median", so Amount must never be an input.
    assert "Amount" not in FEATURES


def test_missing_required_column_returns_error_instead_of_crashing():
    result = run_project2(pd.DataFrame({"Amount": [1, 2, 3]}))
    assert result["logs"][0].startswith("❌")
    assert result["metrics"] == {}


def test_empty_dataframe_is_rejected():
    assert run_project2(pd.DataFrame())["logs"] == ["❌ Empty dataset provided"]
