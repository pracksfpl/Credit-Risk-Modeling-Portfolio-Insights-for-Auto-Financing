"""The Power BI project must pass its file checks (no Power BI needed)."""

import json
import shutil

import pytest

from src import config
from src.validate_dashboard import validate

pytestmark = pytest.mark.skipif(
    not (config.DASHBOARD_DIR / "AutoLoanRisk.pbip").exists(),
    reason="run python run_pipeline.py first")


def test_dashboard_files_are_valid():
    assert validate() == []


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
