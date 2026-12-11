"""Assemble the static (GitHub Pages) version of the web app: ``python web/build.py [output_dir]``."""

import shutil
import sys
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
MARKER = '<script>\n"use strict";'


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    page = (ROOT / "src" / "she" / "static" / "index.html").read_text(encoding="utf-8")
    if page.count(MARKER) != 1:
        raise SystemExit("index.html changed: cannot find where to insert bridge.js")
    page = page.replace(MARKER, '<script src="bridge.js"></script>\n' + MARKER)
    (out / "index.html").write_text(page, encoding="utf-8")
    for source in (WEB / "bridge.js", WEB / "worker.js", ROOT / "sample_input.json"):
        shutil.copy(source, out / source.name)
    with zipfile.ZipFile(out / "she.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for module in sorted((ROOT / "src" / "she").glob("*.py")):
            archive.write(module, f"she/{module.name}")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site")
    build(target)
    print(f"Static site written to {target}")
