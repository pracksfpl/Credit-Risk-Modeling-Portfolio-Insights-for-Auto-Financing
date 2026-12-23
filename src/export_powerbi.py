"""Write the Power BI project (dashboard/AutoLoanRisk.pbip).

A .pbip project stores the dashboard as text files, so it can be version controlled
and rebuilt whenever the model changes. The data model is in dashboard_model.py, the
pages in dashboard_pages.py and the shared style in dashboard_theme.json.

This script only writes files; it never opens Power BI Desktop. To view the
dashboard, open dashboard/AutoLoanRisk.pbip yourself and click "Refresh".
"""

import hashlib
import json
import shutil

from src import config
from src.dashboard_model import MEASURES, data_tables, model_tmdl, stable_uuid, table_tmdl
from src.dashboard_pages import report_pages
from src.utils import load_metrics, write_text
from src.validate_dashboard import validate

NAME = "AutoLoanRisk"
SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/"
THEME_FILE = config.ROOT / "src" / "dashboard_theme.json"
THEME_NAME = "AutoLoanTheme.json"


def write_json(path, content):
    write_text(path, json.dumps(content, indent=2) + "\n")


def write_platform(folder, kind):
    write_json(folder / ".platform", {
        "$schema": SCHEMA + "gitIntegration/platformProperties/2.0.0/schema.json",
        "metadata": {"type": kind, "displayName": NAME},
        "config": {"version": "2.0", "logicalId": stable_uuid("platform", kind)},
    })


def write_semantic_model(folder, tables):
    write_platform(folder, "SemanticModel")
    write_json(folder / "definition.pbism", {
        "$schema": SCHEMA + "item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0",
        "settings": {},
    })
    definition = folder / "definition"
    write_text(definition / "database.tmdl", "database\n\tcompatibilityLevel: 1567\n")
    write_text(definition / "model.tmdl", model_tmdl())
    for table, data in tables.items():
        write_text(definition / "tables" / f"{table}.tmdl", table_tmdl(table, data))


def write_page(folder, name, title, visuals):
    # The year filter must not empty the visuals that only show loans of the test year.
    ignored = [{"source": "slicer-vintage", "target": target, "type": "NoFilter"}
               for target, spec in visuals.items() if "filterConfig" in spec]
    write_json(folder / "page.json", {
        "$schema": SCHEMA + "item/report/definition/page/1.2.0/schema.json",
        "name": name, "displayName": title,
        "displayOption": "FitToPage", "height": 720, "width": 1280,
        "visualInteractions": ignored,
    })
    for visual_name, spec in visuals.items():
        write_json(folder / "visuals" / visual_name / "visual.json", {
            "$schema": SCHEMA
            + "item/report/definition/visualContainer/1.4.0/schema.json",
            "name": visual_name, **spec})


def write_report(folder):
    definition = folder / "definition"
    write_platform(folder, "Report")
    write_json(folder / "definition.pbir", {
        "$schema": SCHEMA + "item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
    })
    write_json(definition / "version.json", {
        "$schema": SCHEMA + "item/report/definition/versionMetadata/1.0.0/schema.json",
        "version": "2.0.0",
    })
    version = {"reportVersionAtImport": "5.61"}
    write_json(definition / "report.json", {
        "$schema": SCHEMA + "item/report/definition/report/1.2.0/schema.json",
        "themeCollection": {
            "baseTheme": {"name": "CY24SU10", "type": "SharedResources", **version},
            "customTheme": {"name": THEME_NAME, "type": "RegisteredResources",
                            **version}},
        "layoutOptimization": "None",   # required by this schema version
        "resourcePackages": [{
            "name": "RegisteredResources", "type": "RegisteredResources",
            "items": [{"name": THEME_NAME, "path": THEME_NAME, "type": "CustomTheme"}]}],
        # Readers use the slicers, so the filter pane starts closed.
        "objects": {"outspacePane": [{"properties": {
            "expanded": {"expr": {"Literal": {"Value": "false"}}}}}]},
        # Clicking a bar filters the other visuals. The default, highlighting part of
        # each bar, makes no sense for rates.
        "settings": {"defaultFilterActionIsDataFilter": True,
                     "useStylableVisualContainerHeader": True,
                     "useEnhancedTooltips": True},
    })
    write_text(folder / "StaticResources" / "RegisteredResources" / THEME_NAME,
               THEME_FILE.read_text(encoding="utf-8"))

    pages = report_pages()
    write_json(definition / "pages" / "pages.json", {
        "$schema": SCHEMA + "item/report/definition/pagesMetadata/1.0.0/schema.json",
        "pageOrder": list(pages),
        "activePageName": next(iter(pages)),
    })
    for name, (title, visuals) in pages.items():
        write_page(definition / "pages" / name, name, title, visuals)


def fingerprint():
    """A short code that changes when the dashboard's looks or main numbers do.

    dashboard/screenshots/version.txt holds the code of the dashboard in the pictures,
    so a test can tell when they are out of date.
    """
    portfolio = load_metrics()["portfolio"]
    numbers = [f"{portfolio[name]:.3g}" for name in (
        "loans", "originations", "default_rate", "expected_loss", "net_loss",
        "annual_return", "avg_apr")]
    theme = json.loads(THEME_FILE.read_text(encoding="utf-8"))
    parts = json.dumps([numbers, MEASURES, report_pages(), theme])
    return hashlib.sha1(parts.encode("utf-8")).hexdigest()[:12]


def main():
    config.ensure_dirs()
    tables = data_tables()
    model_dir = config.DASHBOARD_DIR / f"{NAME}.SemanticModel"
    report_dir = config.DASHBOARD_DIR / f"{NAME}.Report"
    # Rebuild from scratch so removed visuals do not linger. The .pbi folder
    # holds Power BI Desktop's local cache and is left alone.
    for folder in (model_dir / "definition", report_dir / "definition",
                   report_dir / "StaticResources"):
        if folder.exists():
            shutil.rmtree(folder)

    write_semantic_model(model_dir, tables)
    write_report(report_dir)
    write_json(config.DASHBOARD_DIR / f"{NAME}.pbip", {
        "$schema": SCHEMA + "pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0",
        "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
        "settings": {"enableAutoRecovery": True},
    })
    # Check the files here rather than by opening Power BI Desktop.
    problems = validate(config.DASHBOARD_DIR, NAME)
    if problems:
        raise ValueError("Power BI project is invalid: " + "; ".join(problems))
    print(f"  Power BI project written and checked ({len(tables['Loans']):,} loans, "
          f"{len(report_pages())} pages)")


if __name__ == "__main__":
    main()
