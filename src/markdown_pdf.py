"""Turn the report's Markdown into a PDF with reportlab.

Only handles what the report uses: headings, paragraphs, bullet and numbered
lists, tables, images with captions, code blocks and quotes. Blocks must be
separated by a blank line.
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
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable,
                                Paragraph, Preformatted, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from src import config

rl_config.invariant = 1   # no timestamps, so rebuilding gives the same file

PAGE_WIDTH = letter[0] - 1.8 * inch
MAX_IMAGE_HEIGHT = 3.1 * inch
INK = colors.HexColor("#191919")
MUTED = colors.HexColor("#555555")
HEADER_FILL = colors.HexColor("#e3eefc")
RULE = colors.HexColor("#c2c2c2")


def make_styles():
    base = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=base["BodyText"], fontName="Helvetica",
                          fontSize=10, leading=13, textColor=INK, spaceAfter=5,
                          allowWidows=0, allowOrphans=0)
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
        "reference": ParagraphStyle("reference", parent=body, fontSize=8.5,
                                    leading=10.5, spaceAfter=3),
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


def column_widths(rows):
    """Fit each column to its longest text. If that is too wide, shrink the widest
    columns until the table fits, so their text wraps."""
    needed = [max(stringWidth(row[i], "Helvetica-Bold", 8.5) for row in rows) + 14
              for i in range(len(rows[0]))]
    while sum(needed) > PAGE_WIDTH:
        needed[needed.index(max(needed))] -= 1
    return [PAGE_WIDTH * width / sum(needed) for width in needed]


def make_table(lines, styles):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines if not re.fullmatch(r"\|[-| :]+\|", line.strip())]
    cells = [[Paragraph(inline(f"**{c}**" if i == 0 and c else c), styles["cell"])
              for c in row] for i, row in enumerate(rows)]
    table = Table(cells, colWidths=column_widths(rows), repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_FILL),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return [table, Spacer(1, 9)]


def make_image(path, caption, styles):
    width, height = ImageReader(str(path)).getSize()
    scale = min(PAGE_WIDTH / width, MAX_IMAGE_HEIGHT / height)
    return [Image(str(path), width * scale, height * scale),
            Paragraph(inline(caption), styles["caption"])]


def make_list(block, style):
    """Bullets ("- ") or numbers ("1. "); long items may wrap onto new lines."""
    items = re.split(r"\n(?=- |\d+\. )", block)
    texts = [" ".join(re.sub(r"^(- |\d+\. )", "", item).split()) for item in items]
    numbered = block[0].isdigit()
    return ListFlowable(
        [Paragraph(inline(text), style) for text in texts],
        bulletType="1" if numbered else "bullet",
        bulletFormat="%s." if numbered else None,
        bulletFontSize=style.fontSize - 1, leftIndent=16)


def introduces_next(item):
    """True for headings and for short labels such as "**Results**" or "Note:"."""
    if not isinstance(item, Paragraph):
        return False
    text = item.text.strip()
    return (item.style.name in ("h2", "h3") or text.endswith(":")
            or re.fullmatch(r"<b>[^<]*</b>", text) is not None)


def parse(markdown, base_dir, styles):
    """Convert each block of Markdown to reportlab objects."""
    story, list_style = [], styles["body"]

    def add_together(parts):
        """Keep a table, figure or formula on the same page as its lead-in."""
        lead = []
        while story and introduces_next(story[-1]):
            lead.insert(0, story.pop())
        story.append(KeepTogether(lead + parts))

    for block in re.split(r"\n\s*\n", markdown.strip()):
        lines = block.split("\n")
        image = re.fullmatch(r"!\[(.*)\]\((.+)\)", block)
        heading = re.fullmatch(r"(#{1,3}) (.+)", block)
        if heading:
            style = {1: "title", 2: "h2", 3: "h3"}[len(heading.group(1))]
            if not (story and introduces_next(story[-1])):
                story.append(CondPageBreak(1.2 * inch))   # none alone at the bottom
            story.append(Paragraph(inline(heading.group(2)), styles[style]))
            if heading.group(2) == "References":
                list_style = styles["reference"]
        elif image:
            add_together(make_image((base_dir / image.group(2)).resolve(),
                                    image.group(1), styles))
        elif block.startswith("|"):
            if story and isinstance(story[-1], ListFlowable):
                story.append(Spacer(1, 5))
            add_together(make_table(lines, styles))
        elif block.startswith("```"):
            add_together([Preformatted("\n".join(lines[1:-1]), styles["code"]),
                          Spacer(1, 6)])
        elif re.match(r"- |\d+\. ", block):
            story.append(make_list(block, list_style))
        elif block.startswith("> "):
            text = " ".join(line.removeprefix("> ") for line in lines)
            story.append(Paragraph(inline(text), styles["quote"]))
        else:
            story.append(Paragraph(inline(" ".join(lines)), styles["body"]))
    return story


class Document(SimpleDocTemplate):
    """Adds every section heading to the PDF's bookmarks."""

    def afterFlowable(self, flowable):
        style = flowable.style.name if isinstance(flowable, Paragraph) else None
        if style in ("h2", "h3"):
            title = flowable.getPlainText()
            self.canv.bookmarkPage(title)
            self.canv.addOutlineEntry(title, title, level=int(style == "h3"))


def page_number(canvas, document):
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch,
                           str(document.page))


def markdown_to_pdf(markdown, output, base_dir):
    """Write `output` and return the number of pages."""
    document = Document(
        str(output), pagesize=letter, leftMargin=0.9 * inch,
        rightMargin=0.9 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
        title=config.TITLE, author=config.AUTHOR)
    document.build(parse(markdown, Path(base_dir), make_styles()),
                   onFirstPage=page_number, onLaterPages=page_number)
    return document.page
