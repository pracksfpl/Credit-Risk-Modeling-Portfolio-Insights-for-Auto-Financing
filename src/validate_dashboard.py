"""Check the Power BI project files without opening Power BI Desktop.

Two layers:
  1. Every JSON file is checked against the required properties, allowed
     properties and allowed values of the Microsoft schema it declares. The
     rules below are a hand-copied subset of those published schemas
     (developer.microsoft.com/json-schemas/fabric/...).
  2. Cross-file checks the schemas cannot do: folder names match, referenced
     paths and the theme exist, and every field that a visual or a DAX measure
     uses exists in the data model.

Run:  python -m src.validate_dashboard
      python -m src.validate_dashboard --online   (also downloads Microsoft's
      complete schemas and checks every file against them)
"""

import base64
import csv
import io
import json
import re
import sys
import urllib.request
import zlib
from pathlib import Path

from jsonschema import Draft7Validator
from referencing import Registry
from referencing.retrieval import to_cached_resource

from src import config

BASE = "https://developer.microsoft.com/json-schemas/fabric/"
SCHEMA_URLS = {
    "pbip": BASE + "pbip/pbipProperties/1.0.0/schema.json",
    "pbir": BASE + "item/report/definitionProperties/2.0.0/schema.json",
    "pbism": BASE + "item/semanticModel/definitionProperties/1.0.0/schema.json",
    "platform": BASE + "gitIntegration/platformProperties/2.0.0/schema.json",
    "report": BASE + "item/report/definition/report/1.2.0/schema.json",
    "version": BASE + "item/report/definition/versionMetadata/1.0.0/schema.json",
    "pages": BASE + "item/report/definition/pagesMetadata/1.0.0/schema.json",
    "page": BASE + "item/report/definition/page/1.2.0/schema.json",
    "visual": BASE + "item/report/definition/visualContainer/1.4.0/schema.json",
}

TEXT, NUMBER, FLAG, ANY = ({"type": "string"}, {"type": "number"},
                           {"type": "boolean"}, {})
NAME = {"type": "string", "maxLength": 50, "pattern": "^[A-Za-z0-9_-]+$"}


def closed(required, properties):
    """An object that allows only the listed properties."""
    return {"type": "object", "required": required, "properties": properties,
            "additionalProperties": False}


def any_of(*names):
    """Properties that are allowed but whose contents are not checked here."""
    return {name: ANY for name in names}


def document(kind, required, properties):
    properties = {"$schema": {"const": SCHEMA_URLS[kind]}, **properties}
    return closed(["$schema", *required], properties)


THEME = closed(["name", "reportVersionAtImport", "type"], {
    "name": TEXT, "reportVersionAtImport": TEXT,
    "type": {"enum": ["RegisteredResources", "SharedResources"]}})

PROJECTION = closed(["field", "queryRef"], {
    "field": {"type": "object", "minProperties": 1, "maxProperties": 1},
    "queryRef": TEXT, "nativeQueryRef": TEXT,
    **any_of("displayName", "format", "active", "hidden")})

SORT = closed([], {
    "sort": {"type": "array", "items": closed(["field", "direction"], {
        "field": {"type": "object", "minProperties": 1, "maxProperties": 1},
        "direction": {"enum": ["Ascending", "Descending"]}})},
    "isDefaultSort": FLAG})

VISUAL_CONFIG = closed(["visualType"], {
    "visualType": TEXT,
    "query": closed(["queryState"], {
        "queryState": {"type": "object", "additionalProperties": closed(
            ["projections"], {
                "projections": {"type": "array", "items": PROJECTION},
                **any_of("showAll", "fieldParameters")})},
        "sortDefinition": SORT,
        **any_of("options", "isDrillDisabled")}),
    "drillFilterOtherVisuals": FLAG,
    **any_of("autoSelectVisualType", "expansionStates", "objects",
             "visualContainerObjects", "syncGroup")})

SCHEMAS = {
    "pbip": document("pbip", ["version", "artifacts"], {
        "version": TEXT,
        "artifacts": {"type": "array", "minItems": 1, "items": closed(
            ["report"], {"report": closed(["path"], {"path": TEXT})})},
        "settings": closed([], {"enableAutoRecovery": FLAG})}),
    "pbir": document("pbir", ["version", "datasetReference"], {
        "version": TEXT,
        "datasetReference": closed(["byPath"], {
            "byPath": closed(["path"], {"path": TEXT}), "byConnection": ANY})}),
    "pbism": document("pbism", ["version"], {
        "version": TEXT,
        "settings": closed([], any_of("qnaEnabled", "qnaLsdlSharingPermissions"))}),
    "platform": {
        "type": "object", "required": ["$schema", "metadata", "config"],
        "properties": {
            "$schema": {"const": SCHEMA_URLS["platform"]},
            "metadata": {"type": "object", "required": ["type", "displayName"]},
            "config": {"type": "object", "required": ["version", "logicalId"]}}},
    "report": document("report", ["layoutOptimization", "themeCollection"], {
        "layoutOptimization": {"enum": ["None", "PhonePortrait"]},
        "themeCollection": closed([], {"baseTheme": THEME, "customTheme": THEME}),
        **any_of("filterConfig", "objects", "reportSource", "publicCustomVisuals",
                 "resourcePackages", "organizationCustomVisuals", "annotations",
                 "dataSourceVariables", "settings", "slowDataSourceSettings")}),
    "version": document("version", ["version"], {
        "version": {"type": "string",
                    "pattern": r"^[1-9][0-9]*\.(0|[1-9][0-9]*)\.0$"}}),
    "pages": document("pages", [], {
        "pageOrder": {"type": "array", "items": TEXT}, "activePageName": TEXT}),
    "page": document("page", ["name", "displayName", "displayOption"], {
        "name": NAME, "displayName": TEXT, "height": NUMBER, "width": NUMBER,
        "displayOption": {"enum": ["DeprecatedDynamic", "FitToPage", "FitToWidth",
                                   "ActualSize", "ActualSizeTopLeft"]},
        **any_of("filterConfig", "pageBinding", "objects", "visibility",
                 "visualInteractions", "autoPageGenerationConfig", "annotations",
                 "howCreated")}),
    "visual": {
        **document("visual", ["name", "position"], {
            "name": NAME,
            "position": closed(["x", "y", "width", "height"], {
                "x": NUMBER, "y": NUMBER, "z": NUMBER, "width": NUMBER,
                "height": NUMBER, "tabOrder": NUMBER, "angle": NUMBER}),
            "visual": VISUAL_CONFIG,
            **any_of("visualGroup", "parentGroupName", "filterConfig",
                     "isHidden", "annotations", "howCreated")}),
        "oneOf": [{"required": ["visual"]}, {"required": ["visualGroup"]}]},
    "theme": {"type": "object", "required": ["name", "dataColors", "visualStyles"]},
}


class Checker:
    """Collects every problem instead of stopping at the first one."""

    def __init__(self, root):
        self.root = Path(root)
        self.problems = []

    def add(self, path, message):
        self.problems.append(f"{path.relative_to(self.root).as_posix()}: {message}")

    def check(self, path, kind):
        """Load a JSON file and validate it. Returns None if unreadable."""
        if not path.is_file():
            self.add(path, "file is missing")
            return None
        raw = path.read_bytes()
        if raw.startswith(b"\xef\xbb\xbf"):
            self.add(path, "has a UTF-8 byte-order mark")
        try:
            content = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            self.add(path, f"not valid JSON ({error})")
            return None
        for error in Draft7Validator(SCHEMAS[kind]).iter_errors(content):
            where = "/".join(str(part) for part in error.absolute_path) or "root"
            self.add(path, f"{where}: {error.message}")
        return content


# ---------------------------------------------------------------------------
# Semantic model (TMDL)
# ---------------------------------------------------------------------------
def read_model(checker, folder):
    """Return {table: {"Measure": {name: DAX}, "Column": names}}; check the TMDL."""
    definition = folder / "definition"
    for required in ("database.tmdl", "model.tmdl"):
        if not (definition / required).is_file():
            checker.add(definition / required, "file is missing")
    tables = {}
    for path in sorted((definition / "tables").glob("*.tmdl")):
        text = path.read_text(encoding="utf-8")
        table = re.match(r"table (\S+)", text).group(1)
        measures = dict(re.findall(r"^\tmeasure '([^']+)' = (.+)$", text, re.M))
        columns = re.findall(r"^\tcolumn '([^']+)'", text, re.M)
        tables[table] = {"Measure": measures, "Column": columns}
        for target in re.findall(r"sortByColumn: '([^']+)'", text):
            if target not in columns:
                checker.add(path, f"sortByColumn points to unknown column {target}")
        check_embedded_data(checker, path, text, columns)
    if not tables:
        checker.add(definition / "tables", "no tables found")
    check_measures(checker, definition / "tables", tables)
    return tables


def check_measures(checker, path, tables):
    """Every column and measure named in a DAX formula must exist."""
    formulas = {name: dax for table in tables.values()
                for name, dax in table["Measure"].items()}
    for name, dax in formulas.items():
        for table, column in re.findall(r"(\w+)\[([^\]]+)\]", dax):
            if column not in tables.get(table, {}).get("Column", []):
                checker.add(path, f"measure '{name}' uses unknown column "
                                  f"{table}[{column}]")
        for other in re.findall(r"(?<![\w\]])\[([^\]]+)\]", dax):
            if other not in formulas:
                checker.add(path, f"measure '{name}' uses unknown measure {other}")


def embedded_csv(tmdl):
    """The loan data stored (compressed) inside the Power Query step."""
    packed = re.search(r'Binary\.FromText\("([A-Za-z0-9+/=]+)"', tmdl)
    if packed is None:
        raise ValueError("no embedded data found")
    return zlib.decompress(base64.b64decode(packed.group(1)), -15).decode("utf-8")


def check_embedded_data(checker, path, text, columns):
    """The embedded CSV must match the column list."""
    try:
        rows = list(csv.reader(io.StringIO(embedded_csv(text))))
    except (ValueError, zlib.error) as error:
        checker.add(path, f"embedded data cannot be unpacked ({error})")
        return
    if rows[0] != columns:
        checker.add(path, "embedded data header does not match the columns")
    if len(rows) < 2 or any(len(row) != len(rows[0]) for row in rows):
        checker.add(path, "embedded data has missing or ragged rows")
    typed = re.findall(r'\{"([^"]+)", (?:type \w+|Int64\.Type)\}', text)
    if typed != columns:
        checker.add(path, "Power Query type list does not match the columns")


# ---------------------------------------------------------------------------
# Report (PBIR)
# ---------------------------------------------------------------------------
def fields_in(node):
    """Every (kind, table, name) of a field mentioned anywhere in a visual."""
    if isinstance(node, dict):
        for kind in ("Measure", "Column"):
            ref = node.get(kind, {})
            table = ref.get("Expression", {}).get("SourceRef", {}).get("Entity")
            if table:
                yield kind, table, ref.get("Property")
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            yield from fields_in(child)


def check_fields(checker, path, visual, model):
    """Every field in a visual, its colors and its filters must exist in the model.

    Sorting and formatting rules may only point at fields that the visual shows.
    """
    for kind, table, name in fields_in(visual):
        if name not in model.get(table, {}).get(kind, []):
            checker.add(path, f"{kind} {table}[{name}] is not in the model")
    query = visual.get("visual", {}).get("query", {})
    shown = [projection for role in query.get("queryState", {}).values()
             for projection in role.get("projections", [])]
    for sort in query.get("sortDefinition", {}).get("sort", []):
        if sort.get("field") not in [projection.get("field") for projection in shown]:
            checker.add(path, "sorted by a field the visual does not show")
    for name in re.findall(r'"(?:ExpressionName|metadata)": "([^"]+)"',
                           json.dumps(visual)):
        if name not in [projection.get("queryRef") for projection in shown]:
            checker.add(path, f"formatted by {name}, which the visual does not show")


def check_page(checker, folder, model):
    page = checker.check(folder / "page.json", "page")
    if page is None:
        return
    if page.get("name") != folder.name:
        checker.add(folder / "page.json", "name does not match its folder")
    names = []
    for visual_dir in sorted((folder / "visuals").glob("*")):
        path = visual_dir / "visual.json"
        visual = checker.check(path, "visual")
        if visual is None:
            continue
        names.append(visual.get("name"))
        if visual.get("name") != visual_dir.name:
            checker.add(path, "name does not match its folder")
        box = visual.get("position", {})
        if (box.get("x", 0) < 0 or box.get("y", 0) < 0
                or box.get("x", 0) + box.get("width", 0) > page.get("width", 0)
                or box.get("y", 0) + box.get("height", 0) > page.get("height", 0)):
            checker.add(path, "visual extends past the page edge")
        check_fields(checker, path, visual, model)
    if len(names) != len(set(names)):
        checker.add(folder / "page.json", "duplicate visual names")
    for link in page.get("visualInteractions", []):
        for name in (link.get("source"), link.get("target")):
            if name not in names:
                checker.add(folder / "page.json", f"interaction with unknown {name}")


def check_theme(checker, report, settings):
    """The custom theme must be registered in report.json and its file must exist."""
    theme = settings.get("themeCollection", {}).get("customTheme")
    if theme is None:
        return
    paths = [item.get("path") for package in settings.get("resourcePackages", [])
             for item in package.get("items", []) if item.get("name") == theme["name"]]
    if not paths:
        checker.add(report / "definition" / "report.json",
                    f"theme {theme['name']} is not in resourcePackages")
    for path in paths:
        checker.check(report / "StaticResources" / theme["type"] / path, "theme")


def validate(dashboard_dir=config.DASHBOARD_DIR, name="AutoLoanRisk"):
    """Return a list of problems (empty means the project passed)."""
    root = Path(dashboard_dir)
    checker = Checker(root)
    report = root / f"{name}.Report"
    definition = report / "definition"

    pbip = checker.check(root / f"{name}.pbip", "pbip")
    for artifact in (pbip or {}).get("artifacts", []):
        target = artifact.get("report", {}).get("path", "")
        if not (root / target / "definition.pbir").is_file():
            checker.add(root / f"{name}.pbip", f"report path '{target}' not found")

    pbir = checker.check(report / "definition.pbir", "pbir")
    model_path = ((pbir or {}).get("datasetReference", {})
                  .get("byPath", {}).get("path", ""))
    model_dir = (report / model_path).resolve()
    if model_dir.is_relative_to(root.resolve()):
        checker.check(root / model_dir.relative_to(root.resolve())
                      / "definition.pbism", "pbism")
    else:
        checker.add(report / "definition.pbir", "model path leaves the project")
    model = read_model(checker, root / f"{name}.SemanticModel")

    for folder in (report, root / f"{name}.SemanticModel"):
        checker.check(folder / ".platform", "platform")
    check_theme(checker, report,
                checker.check(definition / "report.json", "report") or {})
    checker.check(definition / "version.json", "version")

    pages = checker.check(definition / "pages" / "pages.json", "pages") or {}
    folders = [p for p in sorted((definition / "pages").glob("*")) if p.is_dir()]
    if sorted(pages.get("pageOrder", [])) != [p.name for p in folders]:
        checker.add(definition / "pages" / "pages.json",
                    "pageOrder does not match the page folders")
    if pages.get("activePageName") not in pages.get("pageOrder", []):
        checker.add(definition / "pages" / "pages.json",
                    "activePageName is not one of the pages")
    for folder in folders:
        check_page(checker, folder, model)
    return checker.problems


# ---------------------------------------------------------------------------
# Optional: the complete schemas, straight from Microsoft
# ---------------------------------------------------------------------------
@to_cached_resource()
def download_schema(url):
    if not url.startswith(BASE):
        raise ValueError(f"unexpected schema address: {url}")
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read().decode("utf-8-sig")


def validate_online(dashboard_dir=config.DASHBOARD_DIR):
    """Check every file against the full schema it names in "$schema"."""
    checker = Checker(dashboard_dir)
    registry = Registry(retrieve=download_schema)
    for path in project_files(checker.root):
        if path.suffix not in (".json", ".pbip", ".pbir", ".pbism", ""):
            continue
        content = json.loads(path.read_text(encoding="utf-8"))
        if "$schema" not in content:     # the theme file does not name its schema
            continue
        schema = {"$ref": content["$schema"]}
        for error in Draft7Validator(schema, registry=registry).iter_errors(content):
            where = "/".join(str(part) for part in error.absolute_path) or "root"
            checker.add(path, f"{where}: {error.message}")
    return checker.problems


def project_files(root):
    """All files in the project, without Power BI's own .pbi cache folders."""
    return sorted(p for p in Path(root).rglob("*")
                  if p.is_file() and ".pbi" not in p.parts)


def main():
    problems = validate()
    if "--online" in sys.argv:
        problems += validate_online()
    if problems:
        print(f"Dashboard check FAILED ({len(problems)} problems)")
        for problem in problems:
            print("  -", problem)
        sys.exit(1)
    print(f"  dashboard check passed ({len(project_files(config.DASHBOARD_DIR))} "
          "files)")


if __name__ == "__main__":
    main()
