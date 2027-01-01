"""The code in the guide must run, and the guide must match the app."""

import re
from pathlib import Path

import numpy as np

from fitthesigma.analysis import models
from fitthesigma.analysis.matrices import MATRIX_OPERATIONS
from fitthesigma.analysis.operations import OPERATIONS
from fitthesigma.core.expressions import CONSTANTS
from fitthesigma.io.readers import FILTERS
from fitthesigma.session import Session

DOCS = Path(__file__).parent.parent / "docs"


def test_examples_in_the_guide_run(capsys):
    space = {"sp": Session(), "np": np}
    blocks = re.findall(r"```python\n(.*?)```", (DOCS / "guide.md").read_text("utf-8"), re.DOTALL)
    assert len(blocks) >= 5
    for block in blocks:
        exec(block, space)


def test_guide_names_everything():
    text = (DOCS / "guide.md").read_text("utf-8")
    wanted = {m.key for m in models.CATALOGUE} | {"poly", "multi_peak"} | set(OPERATIONS) | set(MATRIX_OPERATIONS)
    wanted |= {k for k in CONSTANTS if k not in ("nan", "inf")} | {s for g in FILTERS.values() for s in g} - {".jpeg", ".tiff"}
    assert [w for w in sorted(wanted) if f"`{w}`" not in text] == []


def test_links_between_documents():
    root = DOCS.parent
    broken = []
    for path in [*root.glob("*.md"), *DOCS.glob("*.md")]:
        for link in re.findall(r"\]\(([^)#]+)(?:#[^)]*)?\)", path.read_text("utf-8")):
            if "://" not in link and not link.startswith("mailto:") and not (path.parent / link).exists():
                broken.append(f"{path.name}: {link}")
    assert broken == []
