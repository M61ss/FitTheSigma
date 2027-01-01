import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # the offscreen platform does not look for system fonts on Windows
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))


@pytest.fixture(scope="session", autouse=True)
def app():
    # A full QApplication: interface tests in the same process need widgets.
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def separate_settings(tmp_path):
    """Keep tests away from the preferences and recovery files of an installed copy."""
    os.environ["FITTHESIGMA_CONFIG_DIR"] = str(tmp_path / "config")
    yield
