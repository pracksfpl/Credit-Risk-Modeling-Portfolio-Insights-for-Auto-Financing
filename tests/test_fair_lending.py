"""The age comparison, on eight loans that can be checked by hand."""

import pandas as pd
import pytest

from src.fair_lending import age_table
from src.features import TARGET


@pytest.fixture
def table():
    loans = pd.DataFrame({
        "loan_id": list("ABCDEFGH"),
        "age": [18, 24, 25, 39, 40, 61, 62, 90],
        "pd": [0.50, 0.10, 0.10, 0.02, 0.10, 0.02, 0.02, 0.02],
        TARGET: [1, 0, 0, 0, 1, 0, 0, 0],
        "underpriced": [True, False, False, True, False, False, True, True],
        "reprice": [False, False, False, True, False, False, True, True],
    })
    return age_table(loans, approve_at=0.40, review_at=0.10).set_index("age_band")


def test_ages_land_in_the_right_band(table):
    assert table["loans"].to_dict() == {
        "Under 25": 2, "25-39": 2, "40-61": 2, "62+": 2}


def test_rates_and_impact_ratios(table):
    assert table["approved"].tolist() == [0.5, 1, 1, 1]
    assert table["not_reviewed"].tolist() == [0, 0.5, 0.5, 1]
    assert table["not_repriced"].tolist() == [1, 0.5, 1, 0]
    assert table["not_underpriced"].tolist() == [0.5, 0.5, 1, 0]
    # Every share is divided by the best band's share.
    assert table["not_reviewed_ratio"].tolist() == [0, 0.5, 0.5, 1]


def test_predicted_and_actual_default(table):
    assert table.loc["Under 25", "predicted_default"] == pytest.approx(0.30)
    assert table.loc["Under 25", "actual_default"] == 0.5
