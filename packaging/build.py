"""Builds the stand-alone app for this system and checks that it starts.

    python packaging/build.py              dist/Plotessa (and an .app on macOS)
    python packaging/build.py --package    also the installer or archive to distribute

Needs ``pip install -e .[dev]``. The Windows installer also needs Inno Setup 6 (ISCC on the
PATH, in its usual folder, or named by the ISCC environment variable).
"""

import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST, BUILD = ROOT / "dist", ROOT / "build"
sys.path.insert(0, str(ROOT / "src"))
from plotessa import APP_NAME, __version__  # noqa: E402


def version_file() -> None:
    """What Windows shows in the properties of the program."""
    numbers = tuple(int(p) for p in __version__.split("+")[0].split(".")[:3]) + (0,)
    texts = {"CompanyName": "Plotessa contributors", "FileDescription": APP_NAME, "FileVersion": __version__,
             "ProductName": APP_NAME, "ProductVersion": __version__, "LegalCopyright": "MIT licence"}
    strings = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in texts.items())
    BUILD.mkdir(exist_ok=True)
    (BUILD / "version.txt").write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=["
        f"StringFileInfo([StringTable('040904B0', [{strings}])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])", "utf-8")


def program() -> Path:
    if sys.platform == "darwin":
        return DIST / f"{APP_NAME}.app" / "Contents" / "MacOS" / "Plotessa"
    return DIST / "Plotessa" / ("Plotessa.exe" if os.name == "nt" else "Plotessa")


def self_test(path: Path) -> None:
    environment = os.environ | {"QT_QPA_PLATFORM": "offscreen", "PLOTESSA_CONFIG_DIR": str(BUILD / "test-config")}
    start = time.time()
    done = subprocess.run([str(path), "--self-test"], env=environment, timeout=180)
    if done.returncode:
        raise SystemExit(f"The packaged app failed its self-test (exit code {done.returncode})")
    print(f"Self-test passed in {time.time() - start:.1f} s: {path}")


def find_inno() -> str:
    candidates = [os.environ.get("ISCC"), shutil.which("ISCC")]
    candidates += [str(Path(os.environ.get(k, "C:/")) / "Inno Setup 6" / "ISCC.exe") for k in ("ProgramFiles(x86)", "ProgramFiles")]
    found = next((c for c in candidates if c and Path(c).exists()), None)
    if not found:
        raise SystemExit("Inno Setup 6 was not found: install it from https://jrsoftware.org/isinfo.php")
    return found


def package() -> Path:
    if sys.platform == "win32":
        portable = DIST / f"Plotessa-{__version__}-windows-portable"
        print(f"Package: {shutil.make_archive(str(portable), 'zip', DIST, 'Plotessa')}")
        subprocess.run([find_inno(), f"/DVersion={__version__}", str(ROOT / "packaging" / "windows.iss")], check=True)
        return DIST / f"Plotessa-{__version__}-windows-setup.exe"
    machine = platform.machine()
    if sys.platform == "darwin":
        out = DIST / f"Plotessa-{__version__}-macos-{machine}.dmg"
        folder = BUILD / "dmg"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copytree(DIST / f"{APP_NAME}.app", folder / f"{APP_NAME}.app", symlinks=True)
        (folder / "Applications").symlink_to("/Applications")
        subprocess.run(["hdiutil", "create", "-volname", APP_NAME, "-srcfolder", str(folder), "-ov", "-format", "UDZO", str(out)],
                       check=True)
        return out
    out = DIST / f"Plotessa-{__version__}-linux-{machine}.tar.gz"
    linux = ROOT / "packaging" / "linux"
    for name in ("install.sh", "plotessa.desktop", "plotessa.xml"):
        shutil.copy2(linux / name, DIST / "Plotessa" / name)
    with tarfile.open(out, "w:gz") as archive:
        archive.add(DIST / "Plotessa", "Plotessa")
    return out


if __name__ == "__main__":
    version_file()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN", "--distpath", str(DIST),
                    "--workpath", str(BUILD / "pyinstaller"), str(ROOT / "packaging" / "plotessa.spec")], check=True)
    self_test(program())
    if "--package" in sys.argv:
        print(f"Package: {package()}")
