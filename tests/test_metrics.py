import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "monthly_income": [4000, 5000, 9000, 6000, 7000, 8000],
            "job_satisfaction": [1, 2, 3, 1, 2, 3],
            "overtime": ["Yes", "No", "No", "Yes", "No", "No"],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No"],
        }
    )


# --- attrition_rate ---

def test_attrition_rate_typical(sample_df):
    assert attrition_rate(sample_df) == 50.0


def test_attrition_rate_all_leavers(sample_df):
    sample_df["attrition"] = "Yes"
    assert attrition_rate(sample_df) == 100.0


def test_attrition_rate_no_leavers(sample_df):
    sample_df["attrition"] = "No"
    assert attrition_rate(sample_df) == 0.0


def test_attrition_rate_empty_dataframe():
    empty = pd.DataFrame(columns=["employee_id", "attrition"])
    assert attrition_rate(empty) == 0.0


# --- attrition_by_department ---

def test_attrition_by_department_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values(sample_df):
    result = attrition_by_department(sample_df)
    sales = result[result["department"] == "Sales"].iloc[0]
    hr = result[result["department"] == "HR"].iloc[0]

    assert sales["employees"] == 3
    assert sales["leavers"] == 2
    assert sales["attrition_rate"] == 66.67

    assert hr["employees"] == 3
    assert hr["leavers"] == 1
    assert hr["attrition_rate"] == 33.33


def test_attrition_by_department_sorted_descending(sample_df):
    result = attrition_by_department(sample_df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# --- attrition_by_overtime ---

def test_attrition_by_overtime_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_values(sample_df):
    result = attrition_by_overtime(sample_df)
    yes = result[result["overtime"] == "Yes"].iloc[0]
    no = result[result["overtime"] == "No"].iloc[0]

    assert yes["employees"] == 2
    assert yes["leavers"] == 2
    assert yes["attrition_rate"] == 100.0

    assert no["employees"] == 4
    assert no["leavers"] == 1
    assert no["attrition_rate"] == 25.0


# --- average_income_by_attrition ---

def test_average_income_by_attrition_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    leavers = result[result["attrition"] == "Yes"].iloc[0]
    stayers = result[result["attrition"] == "No"].iloc[0]

    # leavers: (4000 + 5000 + 6000) / 3 = 5000.0
    assert leavers["avg_monthly_income"] == 5000.0
    # stayers: (9000 + 7000 + 8000) / 3 = 8000.0
    assert stayers["avg_monthly_income"] == 8000.0


def test_average_income_leavers_earn_less_than_stayers(sample_df):
    result = average_income_by_attrition(sample_df)
    leavers_income = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    stayers_income = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert leavers_income < stayers_income


# --- satisfaction_summary ---

def test_satisfaction_summary_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_values(sample_df):
    result = satisfaction_summary(sample_df).reset_index(drop=True)

    # satisfaction 1: 2 employees (ids 1, 4), both leavers -> 100%
    row1 = result[result["job_satisfaction"] == 1].iloc[0]
    assert row1["total_employees"] == 2
    assert row1["leavers"] == 2
    assert row1["attrition_rate"] == 100.0

    # satisfaction 2: 2 employees (ids 2, 5), one leaver (id 2) -> 50%
    row2 = result[result["job_satisfaction"] == 2].iloc[0]
    assert row2["total_employees"] == 2
    assert row2["leavers"] == 1
    assert row2["attrition_rate"] == 50.0

    # satisfaction 3: 2 employees (ids 3, 6), no leavers -> 0%
    row3 = result[result["job_satisfaction"] == 3].iloc[0]
    assert row3["total_employees"] == 2
    assert row3["leavers"] == 0
    assert row3["attrition_rate"] == 0.0


def test_satisfaction_summary_sorted_ascending(sample_df):
    result = satisfaction_summary(sample_df)
    scores = list(result["job_satisfaction"])
    assert scores == sorted(scores)
