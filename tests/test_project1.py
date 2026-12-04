import os

import numpy as np
import pandas as pd

from conftest import DATA_DIR
from project1.project1_logic import run_project1


def test_sample_dataset_runs_end_to_end():
    df = pd.read_csv(os.path.join(DATA_DIR, "project1_unclean.csv"))
    result = run_project1(df)
    out = result["processed_df"]

    assert {"PC1", "PC2", "Cluster"} <= set(out.columns)
    assert set(out["Cluster"].unique()) <= {0, 1, 2}
    for col in ["Age", "Income", "Score", "Height_cm", "Gender"]:
        assert out[col].notna().all(), f"{col} still has missing values"


def test_out_of_range_values_are_replaced():
    df = pd.DataFrame({
        "Age": [25, 150, 30, -1, 40, 35],
        "Income": [1000, 2000, -5, 3000, 4000, 5000],
        "Score": [50, 60, 70, 500, 80, 90],
        "Height_cm": [170, 180, 50, 160, 175, 165],
        "Gender": ["male", "female", "male", "female", "male", "female"],
    })
    out = run_project1(df)["processed_df"]
    assert out["Age"].between(1, 90).all()
    assert (out["Income"] > 0).all()
    assert out["Score"].between(0, 100).all()
    assert out["Height_cm"].between(120, 220).all()


def test_gender_typos_are_mapped_to_female():
    df = pd.DataFrame({
        "Age": [20, 30, 40, 50],
        "Income": [1, 2, 3, 4],
        "Score": [10, 20, 30, 40],
        "Height_cm": [160, 170, 180, 190],
        "Gender": ["fmale", "FEMALE", "Male", "f"],
    })
    out = run_project1(df)["processed_df"]
    assert list(out["Gender"]) == [1.0, 1.0, 0.0, 1.0]


def test_missing_columns_are_added_and_logged():
    df = pd.DataFrame({"Age": [20, 30, 40, 50], "Income": [1, 2, 3, 4]})
    result = run_project1(df)
    assert any("Missing column" in line for line in result["logs"])
    assert not np.isnan(result["processed_df"][["PC1", "PC2"]].to_numpy()).any()
