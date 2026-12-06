import csv
import json
import unittest
from pathlib import Path


class ReceiptsTest(unittest.TestCase):
    def test_frozen_points(self):
        root = Path(__file__).resolve().parent
        rows = json.loads((root / "measurements.json").read_text())
        with (root / "comparison.csv").open() as f:
            table = {(r["arm"], int(r["batch"])): r for r in csv.DictReader(f)
                     if r["experiment"] == "fixed-batch-edge-r2"}
        self.assertEqual(len(rows), 10)
        self.assertEqual({(r["arm"], r["n_target"]) for r in rows},
                         {(a, n) for a in ("control", "include-zero") for n in (16, 32, 64, 128, 256)})
        for r in rows:
            n = r["n_target"]
            point = table[r["arm"], n]
            self.assertEqual(r["warmup_requests"], max(256, 2 * n))
            self.assertEqual(r["request_count"], 2048)
            self.assertEqual(r["queue_sha256"], "eaf25258dc1b63b9b85de2cfc1f1994c1839631d3b1360d2d8ff8534c677c54e")
            self.assertEqual(point["TPF"], f"{r['M2T'] / r['decoder_F']:.2f}")
            self.assertEqual(point["delivered_token_per_s"], f"{1000 * r['committed'] / r['wall_ms']:.2f}")
            self.assertEqual(point["Q_per_forward"], f"{r['actual_Q'] / r['decoder_F']:.1f}")
