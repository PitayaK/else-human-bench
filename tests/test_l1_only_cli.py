"""Exercise the distributable L1 path and its snapshot contract without a network."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.check_l2_inputs import audit as audit_inputs
from parsers._discovery import managed_output

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "else-human-bench"
GUARDED_MAIN = '''
import runpy, sys
from pathlib import Path
cli=Path(sys.argv[1])
def guard(event, args):
    if event == "import" and args[0].split(".")[0] == "metrics":
        raise AssertionError("L1 imported the metrics package")
    if event.startswith(("socket.connect", "socket.getaddrinfo", "urllib.Request")):
        raise AssertionError("L1 attempted a network request")
sys.addaudithook(guard)
sys.path.insert(0,str(cli.parent))
runpy.run_path(str(cli))["main"](sys.argv[2:],l1_only_default=True)
'''


class L1OnlyCLI(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.home = self.root / "home"
        self.source = self.home / ".claude/projects/project/test.jsonl"
        self.source.parent.mkdir(parents=True)
        self.source.write_text(json.dumps({"type":"user", "uuid":"input-id",
            "timestamp":"2026-02-01T16:00:00Z", "message":{"content":"synthetic question"}}) + "\n")
        self.source_bytes = self.source.read_bytes()
        self.env = {**os.environ, "PYTHONDONTWRITEBYTECODE":"1", "XDG_CACHE_HOME":str(self.root / "cache")}

    def cli(self, args, *, guarded=False, check=True):
        command = ([sys.executable,"-B","-c",GUARDED_MAIN,str(CLI)] if guarded else
                   [sys.executable,"-B",str(CLI)])
        return subprocess.run(command+["--home",str(self.home),*map(str,args)], cwd=self.root,
                              env=self.env, capture_output=True,text=True,check=check)

    def test_standalone_default_has_no_network_or_metrics_and_is_l2_ready(self):
        self.cli([],guarded=True)
        output=self.root/"outputs/l1"
        first=(output/"manifest.json").read_bytes()
        manifest=json.loads(first)
        self.assertEqual(manifest["pipeline_mode"],"l1-only")
        self.assertEqual(set(manifest["files"]),{
            "canonical_sessions.jsonl","unattributed_sessions.jsonl","unplaced_sessions.jsonl",
            "tool_evidence.sqlite","coverage_report.json","source_coverage.md","l1_audit.json","validation.json"})
        self.assertEqual(manifest["window"]["since_inclusive"],"2026-01-01T00:00:00+08:00")
        for name, meta in manifest["files"].items():
            self.assertEqual(hashlib.sha256((output/name).read_bytes()).hexdigest(),meta["sha256"])
        self.assertEqual(audit_inputs(output)["readable_submissions"],1)
        self.assertTrue(all(x["passed"] for x in json.loads((output/"validation.json").read_bytes())))
        self.cli([],guarded=True)
        self.assertEqual(first,(output/"manifest.json").read_bytes())
        self.assertFalse((self.root/"cache").exists())
        self.assertEqual(self.source.read_bytes(),self.source_bytes)

    def test_modes_share_clean_rows_and_protect_prior_output_from_rescans(self):
        pure=self.home/"Desktop"/"private_l1"
        full=self.root/"full"
        self.cli(["--l1-only","--output",pure])
        self.assertTrue(managed_output(pure, [p.name for p in pure.iterdir()]))
        self.cli(["--offline","--output",full])
        for name in ("canonical_sessions.jsonl","unplaced_sessions.jsonl","unattributed_sessions.jsonl",
                     "tool_evidence.sqlite"):
            self.assertEqual((pure/name).read_bytes(),(full/name).read_bytes(),name)
        inventory=(full/"coverage_report.json").read_text()
        self.assertNotIn("private_l1/canonical_sessions.jsonl",inventory)
        for out, args in ((full,["--l1-only"]),(pure,["--offline"])):
            manifest=(out/"manifest.json").read_bytes()
            denied=self.cli([*args,"--output",out],check=False)
            self.assertNotEqual(denied.returncode,0)
            self.assertIn("separate --output",denied.stderr)
            self.assertEqual(manifest,(out/"manifest.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
