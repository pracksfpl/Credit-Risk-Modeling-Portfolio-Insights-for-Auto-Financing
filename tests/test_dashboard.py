"""The Power BI project must pass its file checks (no Power BI needed)."""

import io
import json
import shutil
from itertools import combinations

import pandas as pd
import pytest

from src import config
from src.dashboard_pages import PAGES, SLICERS, report_pages
from src.export_powerbi import fingerprint
from src.utils import load_metrics
from src.validate_dashboard import embedded_csv, validate

pytestmark = pytest.mark.skipif(
    not (config.DASHBOARD_DIR / "AutoLoanRisk.pbip").exists(),
    reason="run python run_pipeline.py first")


def test_dashboard_files_are_valid():
    assert validate() == []


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def loans():
    """The loan data stored inside the dashboard."""
    tmdl = next(config.DASHBOARD_DIR.rglob("Loans.tmdl")).read_text(encoding="utf-8")
    return pd.read_csv(io.StringIO(embedded_csv(tmdl)))


def test_dashboard_data_adds_up_to_the_report(loans):
    report = load_metrics()["portfolio"]
    assert len(loans) == report["loans"]
    assert loans["Defaulted"].mean() == pytest.approx(report["default_rate"])
    assert loans["APR"].mean() == pytest.approx(report["avg_apr"], abs=5e-5)
    for column, name in [("Loan Amount", "originations"),
                         ("Expected Loss Amount", "expected_loss"),
                         ("Net Loss Amount", "net_loss"),
                         ("Profit Amount", "profit")]:
        assert loans[column].sum() == pytest.approx(report[name], rel=1e-4)
    annual_return = loans["Profit Amount"].sum() / loans["Balance Years"].sum()
    assert annual_return == pytest.approx(report["annual_return"], rel=1e-3)


def test_loans_priced_too_low_match_the_report(loans):
    metrics = load_metrics()
    tested = loans[loans["Vintage"] == config.TEST_VINTAGE]
    low = tested[tested["Reprice"] == 1]
    assert len(low) == metrics["pricing"]["reprice_loans"]
    assert low["Profit Amount"].sum() == pytest.approx(
        metrics["actions"]["reprice_profit"], abs=1)
    # Readers can recount them from the two rates in the table (up to rounding).
    gap = (tested["Break Even APR"] - tested["Lender APR"]).round(4)
    assert (gap > config.REPRICE_GAP).sum() == pytest.approx(len(low), abs=1)


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def test_every_page_has_the_same_filters():
    for _, visuals in report_pages().values():
        groups = [spec["visual"]["syncGroup"]["groupName"] for spec in visuals.values()
                  if spec["visual"]["visualType"] == "slicer"]
        assert groups == list(SLICERS)


def test_year_filter_leaves_the_test_year_visuals_alone():
    pages = config.DASHBOARD_DIR / "AutoLoanRisk.Report" / "definition" / "pages"
    for name, (_, visuals) in report_pages().items():
        page = json.loads((pages / name / "page.json").read_text(encoding="utf-8"))
        ignored = {link["target"] for link in page["visualInteractions"]
                   if (link["source"], link["type"]) == ("slicer-vintage", "NoFilter")}
        assert ignored == {n for n, spec in visuals.items() if "filterConfig" in spec}


def test_visuals_do_not_overlap():
    for page, (_, visuals) in report_pages().items():
        boxes = {name: spec["position"] for name, spec in visuals.items()
                 if name != "page-links"}          # these sit on the title bar
        for (name, a), (other, b) in combinations(boxes.items(), 2):
            assert (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                    or a["y"] + a["height"] <= b["y"]
                    or b["y"] + b["height"] <= a["y"]), (page, name, other)


def test_screenshots_show_the_current_dashboard():
    for page in PAGES:
        assert (config.SCREENSHOT_DIR / f"{page}.png").exists(), page
    pictured = (config.SCREENSHOT_DIR / "version.txt").read_text(encoding="utf-8")
    assert pictured.strip() == fingerprint(), (
        "The dashboard changed after its screenshots were taken. Open it in Power BI "
        "Desktop, click Refresh, replace the pictures in dashboard/screenshots, then "
        f"write {fingerprint()} into version.txt.")


# ---------------------------------------------------------------------------
# The file check itself must notice broken files
# ---------------------------------------------------------------------------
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


def test_missing_theme_is_reported(project_copy):
    next(project_copy.rglob("AutoLoanTheme.json")).unlink()
    assert any("AutoLoanTheme.json: file is missing" in p for p in validate(project_copy))


def test_unknown_column_in_a_measure_is_reported(project_copy):
    path = next(project_copy.rglob("Loans.tmdl"))
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("Loans[Defaulted]", "Loans[Gone]"), encoding="utf-8")
    assert any("Loans[Gone]" in p for p in validate(project_copy))


@pytest.mark.parametrize("name, field", [("default-by-credit-tier", "Default Rate"),
                                         ("default-by-credit-tier", "Risk Color"),
                                         ("slicer-vintage", "Vintage")])
def test_unknown_field_is_reported(project_copy, name, field):
    path = next(project_copy.rglob(f"overview/visuals/{name}/visual.json"))
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(f'"{field}"', '"No Such Field"'), encoding="utf-8")
    assert any("No Such Field" in p for p in validate(project_copy))


def test_sorting_by_a_field_that_is_not_shown_is_reported(project_copy):
    path = next(project_copy.rglob("overview/visuals/default-by-credit-tier/visual.json"))
    edit_json(path, lambda c: c["visual"]["query"]["sortDefinition"]["sort"][0]
              ["field"].update(Measure={"Property": "Net Loss"}))
    assert any("does not show" in p for p in validate(project_copy))
