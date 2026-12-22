"""Turn the report's Markdown into a PDF with reportlab.

Only handles what the report uses: headings, paragraphs, bullet and numbered
lists, tables, images with captions, code blocks, quotes and page breaks.
"""

import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, PageBreak,
                                Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

rl_config.invariant = 1   # no timestamps, so rebuilding gives the same file

PAGE_WIDTH = letter[0] - 1.8 * inch
MAX_IMAGE_HEIGHT = 3.6 * inch
INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#555555")
HEADER_FILL = colors.HexColor("#e3eefc")
RULE = colors.HexColor("#c2c2c2")


def make_styles():
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica",
                          fontSize=10, leading=13.5, textColor=INK, spaceAfter=6)
    heading = dict(parent=body, fontName="Helvetica-Bold", keepWithNext=True)
    return {
        "body": body,
        "title": ParagraphStyle("title", fontSize=19, leading=23, spaceAfter=4,
                                **heading),
        "h2": ParagraphStyle("h2", fontSize=13.5, leading=17, spaceBefore=10,
                             spaceAfter=6, **heading),
        "h3": ParagraphStyle("h3", fontSize=11, leading=14, spaceBefore=6,
                             spaceAfter=4, **heading),
        "cell": ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.5,
                               spaceAfter=0),
        "caption": ParagraphStyle("caption", parent=body, fontSize=8.5,
                                  leading=11, textColor=MUTED,
                                  fontName="Helvetica-Oblique", spaceAfter=10),
        "quote": ParagraphStyle("quote", parent=body, textColor=MUTED,
                                fontName="Helvetica-Oblique", leftIndent=14),
        "code": ParagraphStyle("code", parent=body, fontName="Courier",
                               fontSize=8.5, leading=11, leftIndent=14),
    }


def inline(text):
    """Convert links, **bold**, *italic* and `code` to reportlab markup."""
    text = escape(text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                  r'<link href="\2" color="#1a5fb4">\1</link>', text)
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def make_table(lines, styles, lead=()):
    """A table kept on one page, together with any lines introducing it."""
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines if not re.fullmatch(r"\|[-| :]+\|", line.strip())]
    # Column widths follow the longest text in each column, plus some padding.
    longest = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    weights = [min(max(n, 5), 45) + 3 for n in longest]
    widths = [PAGE_WIDTH * w / sum(weights) for w in weights]
    cells = [[Paragraph(inline(f"**{c}**" if i == 0 and c else c), styles["cell"])
              for c in row] for i, row in enumerate(rows)]
    table = Table(cells, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return [KeepTogether([*lead, table, Spacer(1, 9)])]


def make_image(path, caption, styles, lead=()):
    """A figure and its caption, kept together with any headings just above."""
    width, height = ImageReader(str(path)).getSize()
    scale = min(PAGE_WIDTH / width, MAX_IMAGE_HEIGHT / height)
    return [KeepTogether([*lead,
                          Image(str(path), width * scale, height * scale),
                          Paragraph(inline(caption), styles["caption"])])]


def introduces_next(item):
    """True for headings and for short labels such as "**Results**" or "Note:"."""
    if not isinstance(item, Paragraph):
        return False
    text = item.text.strip()
    return (item.style.name in ("h2", "h3") or text.endswith(":")
            or re.fullmatch(r"<b>[^<]*</b>", text) is not None)


def pop_lead(story):
    """Remove and return the lines that introduce whatever comes next."""
    lead = []
    while story and introduces_next(story[-1]):
        lead.insert(0, story.pop())
    return lead


def parse(markdown, base_dir, styles):
    story, paragraph = [], []
    lines = markdown.split("\n")
    i = 0

    def flush():
        if paragraph:
            story.append(Paragraph(inline(" ".join(paragraph)), styles["body"]))
            paragraph.clear()

    def take(pattern):
        """Collect a list block: items may wrap onto indented lines."""
        nonlocal i
        items = []
        while i < len(lines):
            match = re.match(pattern, lines[i])
            if match:
                items.append(match.group(1))
            elif items and lines[i].startswith("  ") and lines[i].strip():
                items[-1] += " " + lines[i].strip()
            else:
                break
            i += 1
        return items

    while i < len(lines):
        line = lines[i]
        image = re.fullmatch(r"!\[(.*)\]\((.+)\)", line)
        heading = re.match(r"(#{1,3}) (.+)", line)
        if not line.strip():
            flush()
        elif line.startswith("```"):
            flush()
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            code = Preformatted("\n".join(block), styles["code"], maxLineLength=85)
            story.append(KeepTogether([*pop_lead(story), code, Spacer(1, 6)]))
        elif heading:
            flush()
            style = {1: "title", 2: "h2", 3: "h3"}[len(heading.group(1))]
            story.append(Paragraph(inline(heading.group(2)), styles[style]))
        elif line.strip() == "<!-- pagebreak -->":
            flush()
            story.append(PageBreak())
        elif image:
            flush()
            story += make_image((base_dir / image.group(2)).resolve(),
                                image.group(1), styles, pop_lead(story))
        elif line.startswith("|"):
            flush()
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            story += make_table(block, styles, pop_lead(story))
            continue
        elif re.match(r"(- |\d+\. )", line):
            flush()
            numbered = line[0].isdigit()
            items = take(r"\d+\. (.*)" if numbered else r"- (.*)")
            story.append(ListFlowable(
                [Paragraph(inline(item), styles["body"]) for item in items],
                bulletType="1" if numbered else "bullet",
                bulletFormat="%s." if numbered else None,
                bulletFontSize=9, leftIndent=16))
            continue
        elif line.startswith("> "):
            flush()
            block = []
            while i < len(lines) and lines[i].startswith("> "):
                block.append(lines[i][2:])
                i += 1
            story.append(Paragraph(inline(" ".join(block)), styles["quote"]))
            continue
        else:
            paragraph.append(line.strip())
        i += 1
    flush()
    return story


def page_number(canvas, document):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch,
                           str(document.page))


def markdown_to_pdf(markdown, output, base_dir):
    """Write `output` and return the number of pages."""
    document = SimpleDocTemplate(
        str(output), pagesize=letter, leftMargin=0.9 * inch,
        rightMargin=0.9 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
        title="Credit Risk Modeling and Portfolio Insights for Auto Financing")
    document.build(parse(markdown, Path(base_dir), make_styles()),
                   onFirstPage=page_number, onLaterPages=page_number)
    return document.page
