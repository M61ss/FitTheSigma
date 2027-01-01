"""Collects the notices of the software inside Qt, to do again when the packages move to a new Qt:

    python packaging/qt_notices.py 6.12.1

It reads the official Qt sources (needs git) and writes packaging/licenses/QT_NOTICES.txt.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).parent / "licenses" / "QT_NOTICES.txt"
REPOSITORIES = ("qtbase", "qtimageformats", "qtwayland")  # those with third-party code in PySide6-Essentials that we ship
NOT_SHIPPED = re.compile(r"/android/|/gradle/|/wasm/|/testlib/|/testinternal/|/sqlite/")
WANTED = re.compile(r"^src/.*(qt_attribution\.json|licen[sc]e[^/]*|copying[^/]*|copyright[^/]*|ftl\.txt)$|^LICENSES/", re.I)


def download(name: str, version: str, folder: Path) -> Path:
    def git(*arguments, **options):
        return subprocess.run(["git", *arguments], check=True, text=True, **options)

    root = folder / name
    git("clone", "-q", "--depth", "1", "--branch", f"v{version}", "--filter=blob:none", "--no-checkout",
        f"https://github.com/qt/{name}.git", str(root))
    files = git("-C", str(root), "ls-tree", "-r", "--name-only", "HEAD", capture_output=True).stdout.splitlines()
    git("-C", str(root), "sparse-checkout", "set", "--no-cone", "--stdin",
        input="\n".join(f"/{f}" for f in files if WANTED.search(f)))
    git("-C", str(root), "checkout", "-q", "HEAD")
    return root


def entries(root: Path):
    for file in sorted(root.glob("src/**/qt_attribution.json")):
        if NOT_SHIPPED.search(file.as_posix()):
            continue
        data = json.loads(file.read_text("utf-8"), strict=False)
        for item in data if isinstance(data, list) else [data]:
            names = item.get("LicenseFiles") or [item.get("LicenseFile")]
            places = [file.parent / n for n in names if n]
            places += [file.parent / item.get("Path", ".") / n for n in names if n]
            texts = [p for p in dict.fromkeys(p.resolve() for p in places) if p.is_file()]
            if not texts:  # the common text of each licence named in "A AND B"
                texts = [root / "LICENSES" / f"{i}.txt" for i in re.split(r" (?:AND|OR) ", item["LicenseId"])]
            rights = item.get("Copyright", "")
            rights = rights if isinstance(rights, str) else "\n".join(rights)
            yield "\n".join([
                "=" * 100, f"{item['Name']} {item.get('Version', '')}".strip(),
                f"Home page: {item.get('Homepage', '-')}", f"Licence: {item['License']} ({item['LicenseId']})", "",
                rights.strip(), "", "\n\n".join(t.read_text("utf-8", "replace").strip() for t in texts), ""])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        found = [e for name in REPOSITORIES for e in entries(download(name, sys.argv[1], Path(folder)))]
    OUT.write_text("\n".join([f"Software of other authors inside Qt {sys.argv[1]}, collected from the Qt sources.", "",
                              *dict.fromkeys(found)]), "utf-8", newline="\n")
    print(f"{len(found)} notices in {OUT}")
