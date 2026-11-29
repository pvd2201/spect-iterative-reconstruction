"""Keeps the formula → code lookup tables in docs/ in sync with the code.

Each table row links a tag such as `[Eq. MLEM]` to a line range; the tag must
appear inside (or on the line just before) that range. If this test fails after
editing spect_recon/, update the line numbers in docs/algorithms*.md.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ROW = re.compile(r"^\| `(\[Eq\. [A-Z-]+\])` .*?\(\.\./spect_recon/(\w+\.py)#L(\d+)(?:-L(\d+))?\)", re.M)


@pytest.mark.parametrize("doc", ["docs/algorithms.md", "docs/algorithms.vi.md"])
def test_lookup_table_points_to_tagged_code(doc):
    rows = ROW.findall((ROOT / doc).read_text(encoding="utf-8"))
    assert len(rows) >= 14, "lookup table not found"
    for tag, file, start, end in rows:
        lines = (ROOT / "spect_recon" / file).read_text(encoding="utf-8").splitlines()
        a, b = int(start), int(end or start)
        window = "\n".join(lines[max(a - 2, 0):b])
        assert tag in window, f"{doc}: {tag} not found in {file}:{a}-{b}"
