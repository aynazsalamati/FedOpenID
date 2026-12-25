import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def test_inventory_reads_no_values_and_records_checksums(synthetic_iomt, tmp_path):
    r = subprocess.run([sys.executable, str(PROJECT / "scripts/inventory_ciciomt2024.py"),
                        "--iomt-root", str(synthetic_iomt), "--out", str(tmp_path)],
                       capture_output=True, text=True, cwd=PROJECT)
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "ciciomt2024_inventory.json").read_text())
    assert s["files"] > 0 and s["rows"] > 0 and s["files_missing_schema_columns"] == 0
    import pandas as pd
    inv = pd.read_csv(tmp_path / "ciciomt2024_inventory.csv")
    assert inv.sha256.str.len().eq(64).all()
    assert set(inv.split) <= {"train", "test"}
