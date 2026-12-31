"""The code in the guides must run, and the guides must match the app."""

import re
from pathlib import Path

import numpy as np
import pytest

from plotessa.analysis import models
from plotessa.analysis.operations import OPERATIONS
from plotessa.core.expressions import CONSTANTS
from plotessa.io.readers import FILTERS
from plotessa.session import Session

DOCS = Path(__file__).parent.parent / "docs"


@pytest.mark.parametrize("name", ["guide.md", "guida.md"])
def test_examples_in_the_guide_run(name, capsys):
    space = {"sp": Session(), "np": np}
    blocks = re.findall(r"```python\n(.*?)```", (DOCS / name).read_text("utf-8"), re.DOTALL)
    assert len(blocks) >= 5
    for block in blocks:
        exec(block, space)


@pytest.mark.parametrize("name", ["guide.md", "guida.md"])
def test_guide_names_everything(name):
    text = (DOCS / name).read_text("utf-8")
    wanted = {m.key for m in models.CATALOGUE} | {"poly", "multi_peak"} | set(OPERATIONS)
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
