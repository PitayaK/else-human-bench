"""The same price evidence must be available in a checkout and a portable ZIP."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from metrics.model_prices import PriceCatalog
from metrics.native_catalog import load_native_catalog


ROOT = Path(__file__).resolve().parents[1]


class PriceResources(unittest.TestCase):
    def test_zip_resources_and_external_pinned_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            app = tmp / "prices.pyz"
            external = tmp / "pinned.json"
            external.write_text(json.dumps({"as_of":"2026-03-01", "unit":"USD_per_native_token",
                                           "currency":"USD", "models":{"fixture/foo":{"pricing":{"prompt":"0.000001"}}}}))
            with ZipFile(app, "w") as bundle:
                for path in [*(ROOT/"metrics").glob("*.py"), ROOT/"pipeline/__init__.py",
                             ROOT/"pipeline/file_lock.py", ROOT/"scripts/build_openrouter_snapshot.py",
                             *(ROOT/"config/native-prices").glob("*.json"), ROOT/"config/openrouter-prices.json"]:
                    bundle.write(path, path.relative_to(ROOT).as_posix())
                bundle.writestr("scripts/__init__.py", "")
                bundle.writestr("__main__.py", """
import json, sys
from metrics.model_prices import PriceCatalog
from metrics.price_refresh import resolve_catalog, resolve_openrouter_catalog

default, _ = resolve_catalog(offline=True, cache_dir=sys.argv[1])
old, _ = resolve_openrouter_catalog(offline=True, cache_dir=sys.argv[1])
pinned, _ = resolve_catalog(pricing=sys.argv[2])
print(json.dumps([PriceCatalog(x).metadata['catalog_sha256'] for x in (default,old,pinned)]))
""")
            run = subprocess.run([sys.executable, "-I", "-S", str(app), str(tmp/"cache"), str(external)],
                                 cwd=tmp, check=True, capture_output=True)
            expected = (load_native_catalog(), ROOT/"config/openrouter-prices.json", external)
            self.assertEqual(json.loads(run.stdout), [PriceCatalog(x).metadata["catalog_sha256"] for x in expected])
