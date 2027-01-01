# PyInstaller recipe for the stand-alone app:  pyinstaller packaging/fitthesigma.spec
import re
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, str(ROOT / "src"))
from fitthesigma import __version__  # noqa: E402

# User scripts may import any of these, so they go in even where the app itself does not use them.
FOR_SCRIPTS = ["statistics", "fractions", "decimal", "cmath", "csv", "glob", "sqlite3", "zoneinfo", "calendar", "random"]
SCIPY = collect_submodules("scipy", filter=lambda name: ".tests" not in name and "._lib.array_api_compat.torch" not in name
                           and "conftest" not in name)



BUNDLED = ("PySide6-Essentials", "shiboken6", "numpy", "scipy", "h5py", "openpyxl", "et_xmlfile", "igor2", "contourpy",
           "pillow", "pyvisa", "pyvisa-py", "typing_extensions", "pyinstaller")  # pyserial ships none: see packaging/licenses

# Linux: of the libraries of the system only these go in, all under permissive licences. The others (GTK, GLib, systemd...)
# are on every desktop, and many of them have licences with duties that this app does not want to take on.
KEEP_ON_LINUX = re.compile(r"lib(crypto|ssl|ffi|sqlite3|bz2|lzma|z|zstd|uuid|expat|xkbcommon[-x1]*|X11|X11-xcb|Xau|Xdmcp|bsd|md"
                           r"|xcb[-a-z]*)\.so")
# Windows: parts of the system, and a software OpenGL that the app does not use.
DROP_ON_WINDOWS = re.compile(r"(api-ms-win-.*|ucrtbase|opengl32sw)\.dll", re.I)


def licences():
    """The licence files that each bundled package ships, as licenses/<package>/..., and those they leave out."""
    out = []
    for name in BUNDLED:
        for f in distribution(name).files or []:
            if "Commercial" in f.name:  # the other licence of Qt, for those who buy it
                continue
            if any(word in f.name.lower() for word in ("license", "licence", "copying", "copyright")) and f.suffix != ".py":
                inside = f.parent.parts[1:]  # without the folder of the package: several files have the same name
                out.append((str(f.locate()), "/".join(["licenses", name, *(p for p in inside if p != "licenses")])))
    base = Path(sys.base_prefix)
    python = next(p for p in (base / "LICENSE.txt", Path(sysconfig.get_path("stdlib")) / "LICENSE.txt") if p.exists())
    return [*out, (str(python), "licenses/python"), (str(ROOT / "packaging" / "licenses" / "*"), "licenses")]


def system_licence(library):
    """The copyright file that Debian and Ubuntu keep for the package of a library."""
    real = str(Path(library).resolve())
    for path in (real, real.removeprefix("/usr")):
        found = subprocess.run(["dpkg", "-S", path], capture_output=True, text=True).stdout
        if found:
            package = found.split(":")[0]
            return f"licenses/system/{package}/copyright", f"/usr/share/doc/{package}/copyright", "DATA"
    raise SystemExit(f"No licence found for {library}: build on Debian or Ubuntu")


def shipped(binaries):
    """Without what must not or need not be distributed."""
    if sys.platform == "win32":
        return [b for b in binaries if not DROP_ON_WINDOWS.fullmatch(Path(b[0]).name)]
    if sys.platform == "linux":
        return [b for b in binaries if not b[1].startswith(("/lib", "/usr/lib")) or KEEP_ON_LINUX.match(Path(b[0]).name)]
    return binaries


a = Analysis(
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(ROOT / "src")],
    datas=[(str(ROOT / "src" / "fitthesigma" / "resources"), "fitthesigma/resources"),
           (str(ROOT / "LICENSE"), "."), (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."), *copy_metadata("igor2"),
           *copy_metadata("pyvisa"), *copy_metadata("pyvisa-py"), *licences()],
    hiddenimports=[*collect_submodules("fitthesigma"), *collect_submodules("igor2"), *collect_submodules("pyvisa_py"),
                   *collect_submodules("serial", filter=lambda name: ".urlhandler" in name or ".tools" in name), *SCIPY, *FOR_SCRIPTS],
    excludes=["tkinter", "matplotlib", "pytest", "_pytest", "IPython", "pandas", "PySide6.QtNetwork", "PySide6.QtQml",
              "PySide6.QtQuick", "scipy.conftest", "setuptools", "pkg_resources",
              "readline"],  # GNU readline is under the GPL: with it inside, the whole app would have to be
)
a.binaries = shipped(a.binaries)
if sys.platform == "linux":
    a.datas += sorted({system_licence(source) for _, source, _ in a.binaries if source.startswith(("/lib", "/usr/lib"))})
pyz = PYZ(a.pure)
icon = {"win32": ROOT / "src" / "fitthesigma" / "resources" / "icon.ico", "darwin": ROOT / "packaging" / "icon.icns"}
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="FitTheSigma", console=False,
          icon=str(icon[sys.platform]) if sys.platform in icon else None,
          version=str(ROOT / "build" / "version.txt") if (ROOT / "build" / "version.txt").exists() else None)
bundle = COLLECT(exe, a.binaries, a.datas, name="FitTheSigma")

if sys.platform == "darwin":
    app = BUNDLE(bundle, name="FitTheSigma.app", icon=str(icon["darwin"]), bundle_identifier="io.github.m61ss.fitthesigma",
                 version=__version__, info_plist={
                     "NSHighResolutionCapable": True,
                     "CFBundleDocumentTypes": [{"CFBundleTypeName": "FitTheSigma project", "CFBundleTypeRole": "Editor",
                                                "CFBundleTypeExtensions": ["sigma"], "LSHandlerRank": "Owner"}]})
