"""Builds the stand-alone app for this system and checks that it starts.

    python packaging/build.py              dist/FitTheSigma (and an .app on macOS)
    python packaging/build.py --package    also the installer or archive to distribute

Needs ``pip install -e .[dev]``. The Windows installer also needs Inno Setup 6 (ISCC on the
PATH, in its usual folder, or named by the ISCC environment variable).
"""

import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST, BUILD = ROOT / "dist", ROOT / "build"
sys.path.insert(0, str(ROOT / "src"))
from fitthesigma import APP_NAME, __version__  # noqa: E402


def version_file() -> None:
    """What Windows shows in the properties of the program."""
    numbers = tuple(int(p) for p in __version__.split("+")[0].split(".")[:3]) + (0,)
    texts = {"CompanyName": "FitTheSigma contributors", "FileDescription": APP_NAME, "FileVersion": __version__,
             "ProductName": APP_NAME, "ProductVersion": __version__, "LegalCopyright": "MIT licence"}
    strings = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in texts.items())
    BUILD.mkdir(exist_ok=True)
    (BUILD / "version.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=["
        f"StringFileInfo([StringTable('040904B0', [{strings}])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])", "utf-8")


def program() -> Path:
    if sys.platform == "darwin":
        return DIST / f"{APP_NAME}.app" / "Contents" / "MacOS" / "FitTheSigma"
    return DIST / "FitTheSigma" / ("FitTheSigma.exe" if os.name == "nt" else "FitTheSigma")


def self_test(path: Path) -> None:
    environment = os.environ | {"QT_QPA_PLATFORM": "offscreen", "FITTHESIGMA_CONFIG_DIR": str(BUILD / "test-config")}
    start = time.time()
    done = subprocess.run([str(path), "--self-test"], env=environment, timeout=180)
    if done.returncode:
        raise SystemExit(f"The packaged app failed its self-test (exit code {done.returncode})")
    print(f"Self-test passed in {time.time() - start:.1f} s: {path}")


def check_contents() -> None:
    """Nothing under the GPL and no library with duties we do not meet; every licence text in its place."""
    root = DIST / f"{APP_NAME}.app" / "Contents" if sys.platform == "darwin" else DIST / "FitTheSigma"
    files = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
    libraries = sorted({Path(f).name for f in files if re.search(r"\.(dll|dylib|so)(\.[\d.]+)?$", f) and "cpython" not in f})
    print(f"{len(libraries)} libraries: {' '.join(libraries)}")
    wrong = [n for n in libraries if re.match(r"(lib)?(readline|gdbm|gtk|gdk|glib|gio|gcrypt|systemd|mount|opengl32sw)", n)]
    missing = [n for n in ("LGPL-3.0.txt", "GPL-3.0.txt", "QT_NOTICES.txt", "HDF5.txt", "PYTHON_INCORPORATED.rst",
                           "python/LICENSE.txt", "numpy/LICENSE.txt", "scipy/LICENSE.txt", "pillow/LICENSE", "igor2/LICENSE",
                           "contourpy/LICENSE", "h5py/LICENSE", "openpyxl/LICENCE.rst", "pyvisa/LICENSE",
                           "pyvisa-py/LICENSE", "typing_extensions/LICENSE", "pyserial.txt", "pyinstaller/COPYING.txt")
               if not any(f.endswith(f"licenses/{n}") for f in files)]
    if wrong or missing:
        raise SystemExit(f"Not to be distributed like this. Libraries to leave out: {wrong}. Licences missing: {missing}")


def find_inno() -> str:
    candidates = [os.environ.get("ISCC"), shutil.which("ISCC")]
    candidates += [str(Path(os.environ.get(k, "C:/")) / "Inno Setup 6" / "ISCC.exe") for k in ("ProgramFiles(x86)", "ProgramFiles")]
    found = next((c for c in candidates if c and Path(c).exists()), None)
    if not found:
        raise SystemExit("Inno Setup 6 was not found: install it from https://jrsoftware.org/isinfo.php")
    return found


def package() -> Path:
    if sys.platform == "win32":
        portable = DIST / f"FitTheSigma-{__version__}-windows-portable"
        print(f"Package: {shutil.make_archive(str(portable), 'zip', DIST, 'FitTheSigma')}")
        subprocess.run([find_inno(), f"/DVersion={__version__}", str(ROOT / "packaging" / "windows.iss")], check=True)
        return DIST / f"FitTheSigma-{__version__}-windows-setup.exe"
    machine = platform.machine()
    if sys.platform == "darwin":
        out = DIST / f"FitTheSigma-{__version__}-macos-{machine}.dmg"
        folder = BUILD / "dmg"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copytree(DIST / f"{APP_NAME}.app", folder / f"{APP_NAME}.app", symlinks=True)
        (folder / "Applications").symlink_to("/Applications")
        subprocess.run(["hdiutil", "create", "-volname", APP_NAME, "-srcfolder", str(folder), "-ov", "-format", "UDZO", str(out)],
                       check=True)
        return out
    out = DIST / f"FitTheSigma-{__version__}-linux-{machine}.tar.gz"
    linux = ROOT / "packaging" / "linux"
    for name in ("install.sh", "fitthesigma.desktop", "fitthesigma.xml"):
        shutil.copy2(linux / name, DIST / "FitTheSigma" / name)
    with tarfile.open(out, "w:gz") as archive:
        archive.add(DIST / "FitTheSigma", "FitTheSigma")
    return out


if __name__ == "__main__":
    version_file()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN", "--distpath", str(DIST),
                    "--workpath", str(BUILD / "pyinstaller"), str(ROOT / "packaging" / "fitthesigma.spec")], check=True)
    check_contents()
    self_test(program())
    if "--package" in sys.argv:
        print(f"Package: {package()}")
