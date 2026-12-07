import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

from scripts.build_l1_kit import build


class StandaloneTrial(unittest.TestCase):
    def test_reproducible_archive_runs_offline_without_site_packages_or_system_timezones(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = build(root / "kit.zip")
            self.assertEqual(bundle.read_bytes(), build(root/"second.zip").read_bytes())
            with ZipFile(bundle) as outer:
                self.assertEqual(set(outer.namelist()), {"README.md", "else-human-bench-l1.pyz"})
                app = root / "else-human-bench-l1.pyz"
                app.write_bytes(outer.read(app.name))
            with ZipFile(io.BytesIO(app.read_bytes())) as runtime:
                names = set(runtime.namelist())
                self.assertEqual({n.split("/")[0] for n in names}, {"__main__.py","cli.py","parsers","pipeline"})
                self.assertIn("pipeline/tzdata/Asia-Shanghai.tzif", names)
                self.assertFalse(any("__pycache__" in n for n in names))
            home = root / "user home"
            logfile = home / ".claude/projects/sample/one.jsonl"
            logfile.parent.mkdir(parents=True)
            logfile.write_text('{"type":"user","uuid":"hello","timestamp":"2026-06-01T12:00:00Z",'
                               '"message":{"role":"user","content":"a single human input"}}\n')
            # Start in the same way a friend would, with both online access and
            # import of any metrics module treated as test failures.
            check = """
import json, runpy, sys, zoneinfo
from pathlib import Path
zoneinfo.reset_tzpath(())
def offline(event, args):
    if event.startswith('socket.') or (event=='import' and str(args[0]).split('.')[0]=='metrics'):
        raise RuntimeError(event)
sys.addaudithook(offline)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
out=Path('outputs/l1')
assert json.loads((out/'manifest.json').read_bytes())['pipeline_mode']=='l1-only'
assert len((out/'canonical_sessions.jsonl').read_bytes().splitlines())==1
assert not (out/'pricing_catalog.json').exists()
assert not (out/'raw_telemetry.json').exists()
"""
            subprocess.run([sys.executable,"-I","-S","-c",check,str(app),"--home",str(home)],cwd=root,
                           check=True, capture_output=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1"})
