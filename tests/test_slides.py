"""Layout and number checks for the slide deck (no PowerPoint needed)."""

from pathlib import Path

import matplotlib
import pytest
from PIL import ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.util import Emu

from src import config
from src.results import load_results, pct
from src.slides import OUTPUT_NAME

DECK = config.SLIDES_DIR / OUTPUT_NAME
pytestmark = pytest.mark.skipif(not DECK.exists(),
                                reason="run python run_pipeline.py first")

CALIBRI = Path("C:/Windows/Fonts/calibri.ttf")
if CALIBRI.exists():
    FONT_PATH, SCALE = CALIBRI, 1.0
else:   # DejaVu ships with matplotlib and is about 15% wider than Calibri
    FONT_PATH, SCALE = Path(matplotlib.get_data_path(),
                            "fonts/ttf/DejaVuSans.ttf"), 0.85


def text_width(text, size):
    """Width of `text` in points."""
    font = ImageFont.truetype(str(FONT_PATH), 200)
    return font.getlength(text) * size / 200 * SCALE


def wrapped_lines(text, size, width):
    lines, current = 1, ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if text_width(candidate, size) > width and current:
            lines, current = lines + 1, word
        else:
            current = candidate
    return lines


def text_height(frame, width):
    """Estimated height in points of everything in a text frame."""
    total = 0.0
    paragraphs = frame.paragraphs
    for i, paragraph in enumerate(paragraphs):
        if not paragraph.runs:
            continue
        size = max(run.font.size.pt for run in paragraph.runs)
        properties = paragraph._p.pPr
        indent = 0 if properties is None else Emu(int(properties.get("marL", 0))).pt
        total += wrapped_lines(paragraph.text, size, width - indent) * size * 1.2
        if i < len(paragraphs) - 1 and paragraph.space_after is not None:
            total += paragraph.space_after.pt
    return total


@pytest.fixture(scope="module")
def deck():
    return Presentation(DECK)


def is_picture(shape):
    return shape.shape_type == MSO_SHAPE_TYPE.PICTURE


def test_titles_and_alt_text(deck):
    """Screen readers need slide titles and a description of charts and pictures."""
    for number, slide in enumerate(deck.slides, 1):
        assert slide.shapes.title.text_frame.text.strip(), f"slide {number}"
        for shape in (s for s in slide.shapes if s.has_chart or is_picture(s)):
            description = shape._element.xpath(".//p:cNvPr/@descr")
            assert description and " " in description[0], f"slide {number}"


def test_shapes_stay_on_the_slide(deck):
    for number, slide in enumerate(deck.slides, 1):
        for shape in slide.shapes:
            assert shape.left >= 0 and shape.top >= 0, f"slide {number}"
            assert shape.left + shape.width <= deck.slide_width, f"slide {number}"
            assert shape.top + shape.height <= deck.slide_height, f"slide {number}"


def test_text_fits_its_box(deck):
    problems = []
    for number, slide in enumerate(deck.slides, 1):
        for shape in slide.shapes:
            if not shape.has_text_frame or not shape.text_frame.text.strip():
                continue
            width = Emu(shape.width).pt - 14.4    # left and right padding
            needed = text_height(shape.text_frame, width) + 7.2
            if needed > Emu(shape.height).pt * 1.02:
                problems.append(f"slide {number}: '{shape.text_frame.text[:40]}' "
                                f"needs {needed:.0f}pt of {Emu(shape.height).pt:.0f}")
    assert not problems, "\n".join(problems)


def test_table_text_fits_its_row(deck):
    problems = []
    for number, slide in enumerate(deck.slides, 1):
        for shape in (s for s in slide.shapes if s.has_table):
            table = shape.table
            for row in table.rows:
                for j, cell in enumerate(row.cells):
                    width = Emu(table.columns[j].width).pt - 11.5
                    needed = text_height(cell.text_frame, width) + 2.9
                    if needed > Emu(row.height).pt * 1.02:
                        problems.append(f"slide {number}: '{cell.text[:40]}'")
    assert not problems, "\n".join(problems)


def all_text(deck):
    parts = []
    for slide in deck.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                parts.append(shape.text_frame.text)
            if shape.has_table:
                parts += [c.text for r in shape.table.rows for c in r.cells]
    return "\n".join(parts)


def test_headline_numbers_match_the_results(deck):
    results = load_results()
    text = all_text(deck)
    assert f"{results.champion['auc']:.3f}" in text
    assert f"{results.benchmark['auc']:.3f}" in text
    assert pct(results.portfolio["stress_increase"], 0) in text
    assert pct(results.test["top_two_decile_capture"], 0) in text


def test_chart_values_match_the_tables(deck):
    results = load_results()
    charts = [s.chart for slide in deck.slides for s in slide.shapes if s.has_chart]
    tier_chart = next(c for c in charts
                      if c.plots[0].series[0].name == "24-month default rate")
    assert list(tier_chart.plots[0].categories) == list(results.tiers.index)
    for shown, expected in zip(tier_chart.plots[0].series[0].values,
                               results.tiers["default_rate"]):
        assert shown == pytest.approx(expected, abs=1e-6)


def test_content_does_not_overlap(deck):
    """Text, charts, tables and pictures must not sit on top of each other.

    Plain rectangles are background panels, so text on them is expected.
    """
    problems = []
    for number, slide in enumerate(deck.slides, 1):
        boxes = [s for s in slide.shapes
                 if s.has_chart or s.has_table or is_picture(s)
                 or (s.has_text_frame and s.text_frame.text.strip())]
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                across = (min(a.left + a.width, b.left + b.width)
                          - max(a.left, b.left))
                down = (min(a.top + a.height, b.top + b.height)
                        - max(a.top, b.top))
                if across > Emu(45720) and down > Emu(45720):   # > 0.05 in
                    problems.append(f"slide {number}: {a.name} / {b.name}")
    assert not problems, "\n".join(problems)
