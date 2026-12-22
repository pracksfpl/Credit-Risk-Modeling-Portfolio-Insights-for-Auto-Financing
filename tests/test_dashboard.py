"""The Power BI project must pass its file checks (no Power BI needed)."""

import io
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src import config
from src.dashboard_preview import measure, shades, show
from src.export_powerbi import MEASURES, RED_TO_BLUE
from src.results import MIN_LOANS
from src.utils import load_metrics
from src.validate_dashboard import embedded_csv, validate

pytestmark = pytest.mark.skipif(
    not (config.DASHBOARD_DIR / "AutoLoanRisk.pbip").exists(),
    reason="run python run_pipeline.py first")


def test_dashboard_files_are_valid():
    assert validate() == []


@pytest.fixture(scope="module")
def loans():
    """The loan data stored inside the dashboard."""
    tmdl = next(config.DASHBOARD_DIR.rglob("Loans.tmdl")).read_text(encoding="utf-8")
    return pd.read_csv(io.StringIO(embedded_csv(tmdl)))


def test_dashboard_data_adds_up_to_the_report(loans):
    report = load_metrics()["portfolio"]
    assert len(loans) == report["loans"]
    assert loans["Defaulted"].mean() == pytest.approx(report["default_rate"])
    for column, name in [("Loan Amount", "originations"),
                         ("Expected Loss Amount", "expected_loss"),
                         ("Net Loss Amount", "net_loss"),
                         ("Profit Amount", "profit")]:
        assert loans[column].sum() == pytest.approx(report[name], rel=1e-4)


def test_preview_numbers_match_the_report(loans):
    metrics = load_metrics()
    test_loans = loans[loans["Vintage"] == config.TEST_VINTAGE]
    for name, group, expected in [
            ("Default Rate", loans, metrics["portfolio"]["default_rate"]),
            ("EL Rate", loans, metrics["portfolio"]["el_rate"]),
            ("Annual Return", loans, metrics["portfolio"]["annual_return"]),
            ("Average APR", loans, metrics["portfolio"]["avg_apr"]),
            ("Underpriced Share", test_loans, metrics["pricing"]["underpriced_share"]),
            ("Reprice Share", test_loans, metrics["pricing"]["reprice_share"])]:
        assert measure(name, group, loans) == pytest.approx(expected, abs=5e-5), name
    lost = measure("Reprice Profit", test_loans, loans)
    assert lost == pytest.approx(metrics["actions"]["reprice_profit"], abs=1)
    assert show("Reprice Profit", lost) == f"-${-lost:,.0f}"


def test_every_measure_has_a_preview_version(loans):
    for name in MEASURES:
        assert pd.notna(measure(name, loans, loans)), name


def test_rates_from_few_loans_stay_blank(loans):
    for name in (n for n in MEASURES if n.endswith("+ loans)")):
        assert pd.isna(measure(name, loans.head(MIN_LOANS - 1), loans)), name
        assert pd.notna(measure(name, loans.head(MIN_LOANS), loans)), name


@pytest.fixture
def project_copy(tmp_path):
    target = tmp_path / "dashboard"
    shutil.copytree(config.DASHBOARD_DIR, target)
    return target


def edit_json(path, change):
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_missing_required_property_is_reported(project_copy):
    path = project_copy / "AutoLoanRisk.Report" / "definition" / "report.json"
    edit_json(path, lambda c: c.pop("layoutOptimization"))
    assert any("layoutOptimization" in p for p in validate(project_copy))


def test_unknown_field_is_reported(project_copy):
    pages = project_copy / "AutoLoanRisk.Report" / "definition" / "pages"
    for path in sorted(pages.glob("*/visuals/*/visual.json")):
        text = path.read_text(encoding="utf-8")
        if '"Default Rate"' in text:
            path.write_text(text.replace('"Default Rate"', '"No Such Measure"'),
                            encoding="utf-8")
            break
    assert any("No Such Measure" in p for p in validate(project_copy))


def test_sorting_by_a_field_that_is_not_shown_is_reported(project_copy):
    pages = project_copy / "AutoLoanRisk.Report" / "definition" / "pages"
    path = next(p for p in sorted(pages.glob("*/visuals/*/visual.json"))
                if "sortDefinition" in p.read_text(encoding="utf-8"))
    edit_json(path, lambda c: c["visual"]["query"]["sortDefinition"]["sort"][0]
              ["field"].update(Measure={"Property": "Net Loss"}))
    assert any("does not show" in p for p in validate(project_copy))


def test_only_losing_cells_are_shaded_red():
    colors = shades(np.array([[-0.02, 0.0, 0.005, 0.08, np.nan]]), RED_TO_BLUE)
    red, _, blue, _ = colors[0, 0]
    assert red > blue
    assert colors[0, 1][:3] == pytest.approx((1, 1, 1), abs=0.01)
    for column in (2, 3):
        red, _, blue, _ = colors[0, column]
        assert blue > red
    assert (0, 4) not in colors
