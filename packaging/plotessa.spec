# PyInstaller recipe for the stand-alone app:  pyinstaller packaging/plotessa.spec
import sys
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT / "src"))
from plotessa import __version__  # noqa: E402

# User scripts may import any of these, so they go in even where the app itself does not use them.
FOR_SCRIPTS = ["statistics", "fractions", "decimal", "cmath", "csv", "glob", "sqlite3", "zoneinfo", "calendar", "random"]
SCIPY = collect_submodules("scipy", filter=lambda name: ".tests" not in name and "._lib.array_api_compat.torch" not in name
                           and "conftest" not in name)



def licences():
    """The licence files that each bundled package ships, as licenses/<package>/..."""
    out = []
    for name in ("PySide6-Essentials", "shiboken6", "numpy", "scipy", "h5py", "openpyxl", "et_xmlfile", "igor2", "contourpy",
                 "pillow", "pyinstaller"):
        for f in distribution(name).files or []:
            if any(word in f.name.lower() for word in ("license", "licence", "copying", "copyright")) and f.suffix != ".py":
                out.append((str(f.locate()), f"licenses/{name}"))
    python = Path(sys.base_prefix) / "LICENSE.txt"
    return out + ([(str(python), "licenses/python")] if python.exists() else [])


a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=[(str(ROOT / "src" / "plotessa" / "resources"), "plotessa/resources"),
           (str(ROOT / "LICENSE"), "."), (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."), *copy_metadata("igor2"), *licences()],
    hiddenimports=[*collect_submodules("plotessa"), *collect_submodules("igor2"), *SCIPY, *FOR_SCRIPTS],
    excludes=["tkinter", "matplotlib", "pytest", "_pytest", "IPython", "pandas", "PySide6.QtNetwork", "PySide6.QtQml",
              "PySide6.QtQuick", "scipy.conftest"],
)
pyz = PYZ(a.pure)
icon = {"win32": ROOT / "src" / "plotessa" / "resources" / "icon.ico", "darwin": ROOT / "packaging" / "icon.icns"}
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="Plotessa", console=False,
          icon=str(icon[sys.platform]) if sys.platform in icon else None,
          version=str(ROOT / "build" / "version.txt") if (ROOT / "build" / "version.txt").exists() else None)
bundle = COLLECT(exe, a.binaries, a.datas, name="Plotessa")

if sys.platform == "darwin":
    app = BUNDLE(bundle, name="Plotessa.app", icon=str(icon["darwin"]), bundle_identifier="io.github.m61ss.plotessa",
                 version=__version__, info_plist={
                     "NSHighResolutionCapable": True,
                     "CFBundleDocumentTypes": [{"CFBundleTypeName": "Plotessa project", "CFBundleTypeRole": "Editor",
                                                "CFBundleTypeExtensions": ["plotessa"], "LSHandlerRank": "Owner"}]})
