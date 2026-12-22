"""The report must quote the numbers the pipeline actually produced."""

import re

import pytest

from src import config
from src.report import CAPTIONS, REFERENCES, build_markdown
from src.results import load_results, money, pct

REPORT = config.REPORT_DIR / "technical_report.md"
pytestmark = pytest.mark.skipif(not config.METRICS_FILE.exists(),
                                reason="run python run_pipeline.py first")


def test_committed_report_is_up_to_date():
    assert REPORT.read_text(encoding="utf-8") == build_markdown(load_results())


def test_headline_numbers_are_in_the_report():
    r = load_results()
    text = REPORT.read_text(encoding="utf-8")
    for value in (f"{r.champion['auc']:.3f}", money(r.portfolio["expected_loss"]),
                  pct(r.pricing["underpriced_share"], 0)):
        assert value in text


def test_figures_are_numbered_in_reading_order():
    text = REPORT.read_text(encoding="utf-8")
    numbers = [int(n) for n in re.findall(r"^!\[Figure (\d+)\.", text, re.MULTILINE)]
    assert numbers == list(range(1, len(CAPTIONS) + 1))


def test_sources_are_numbered_in_the_order_they_are_cited():
    text = REPORT.read_text(encoding="utf-8").split("## References")[0]
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
    assert list(dict.fromkeys(cited)) == list(range(1, len(REFERENCES) + 1))


def test_report_figures_exist():
    text = REPORT.read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("!["):
            path = line.split("](")[1].rstrip(")")
            assert (config.REPORT_DIR / path).resolve().exists(), path
