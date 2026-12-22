"""Make Office files byte-for-byte reproducible.

A .pptx is a zip file that records the time each part was written (and so does
the workbook embedded behind every chart). Fixing those timestamps means a
rebuild with the same data produces the same file, so git only shows real
changes.
"""

import io
import re
import zipfile

FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
FIXED_DATE = b"2026-01-01T00:00:00Z"


def _rewrite(data):
    source = zipfile.ZipFile(io.BytesIO(data))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as target:
        for name in source.namelist():
            content = source.read(name)
            if name.endswith(".xlsx"):
                content = _rewrite(content)
            elif name == "docProps/core.xml":
                content = re.sub(
                    rb"(<dcterms:(?:created|modified)[^>]*>)[^<]*",
                    rb"\g<1>" + FIXED_DATE, content)
            info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            target.writestr(info, content)
    return buffer.getvalue()


def make_reproducible(path):
    path.write_bytes(_rewrite(path.read_bytes()))
