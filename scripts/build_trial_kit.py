"""Build a reproducible local trial ZIP with only the selected runtime and guide."""
import argparse
import io
import os
from pathlib import Path
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MIN_VERSION = b"""import sys
if sys.version_info < (3, 10):
    raise SystemExit("else human bench needs Python 3.10 or later.")
from cli import main
"""


def add(archive, name, contents):
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = (0o40755 if name.endswith("/") else 0o100644) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, contents)


def add_file(archive, path, name=None):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular source or public resource: " + str(path))
    add(archive, name or path.relative_to(ROOT).as_posix(), path.read_bytes())


def build(output, *, l1_only=False):
    output = Path(output)
    app = io.BytesIO()
    with zipfile.ZipFile(app, "w") as runtime:
        launch = b"main(l1_only_default=True)\n" if l1_only else b"main(portable=True)\n"
        add(runtime, "__main__.py", MIN_VERSION + launch)
        add_file(runtime, ROOT/"else-human-bench", "cli.py")
        packages = ("parsers", "pipeline") if l1_only else ("parsers", "pipeline", "metrics")
        for package in packages:
            # zipimport needs explicit entries for package and plugin discovery.
            add(runtime, package+"/", b"")
            for path in sorted((ROOT/package).glob("*.py")):
                add_file(runtime, path)
        add(runtime, "pipeline/tzdata/", b"")
        add_file(runtime, ROOT/"pipeline/tzdata/Asia-Shanghai.tzif")
        if not l1_only:
            for directory in ("config/", "config/native-prices/", "scripts/"):
                add(runtime, directory, b"")
            for vendor in ("anthropic", "deepseek", "moonshot", "openai"):
                add_file(runtime, ROOT/"config/native-prices"/(vendor+".json"))
            add_file(runtime, ROOT/"config/openrouter-prices.json")
            add(runtime, "scripts/__init__.py", b"")
            add_file(runtime, ROOT/"scripts/build_openrouter_snapshot.py")
    app_name = "else-human-bench-l1.pyz" if l1_only else "else-human-bench.pyz"
    guide_name = "l1-trial.md" if l1_only else "trial.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        with zipfile.ZipFile(tmp, "w") as archive:
            add(archive, app_name, app.getvalue())
            add_file(archive, ROOT/"docs"/guide_name, "README.md")
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return output


def main(*, l1_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l1-only", action="store_true", default=l1_only,
                        help="Package only offline log parsing and deduplication")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    filename = "else-human-bench-l1.zip" if args.l1_only else "else-human-bench-trial.zip"
    print(build(args.output or ROOT/"outputs/share"/filename, l1_only=args.l1_only))


if __name__ == "__main__":
    main()
