"""Negative controls against genuine qualification receipts; execute on the archive host."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest


@unittest.skipUnless(os.environ.get("GEMMA_Q32_QUAL_DIR"), "requires n164 qualification receipts")
class FullReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ["GEMMA_Q32_QUAL_DIR"])
        sys.path.insert(0, str(root/"audit"))
        from gemma_stock_open_parent_full_verify import pair
        cls.audit = staticmethod(pair)
        cls.gold = json.loads((root/"sealed-controls.json").read_bytes())
        cls.cases = {}
        with (root/"full-qual-r2.stream").open() as f:
            for line in f:
                if line.startswith('{"kind":"arm"'):
                    msg = json.loads(line)
                    cls.cases.setdefault(msg["index"], {})[msg["arm"]] = msg["receipt"]

    def audit_copy(self, alter, index=13):
        s, l = self.cases[index]["S"], deepcopy(self.cases[index]["L"])
        alter(l)
        return self.audit(s, l, self.gold[str(index)])

    def test_qualification_pairs(self):
        for index in self.cases:
            self.assertEqual(self.audit_copy(lambda l: None, index)["index"], index)

    def test_open_is_billed(self):
        def remove(l):
            next(e for e in l["trace"]["steps"] if e["route"] == "open32")["decoder_F"] = 0
        with self.assertRaisesRegex(ValueError, "physical tick"):
            self.audit_copy(remove)

    def test_rebuild_must_cover(self):
        def resume(l):
            next(e for e in l["trace"]["steps"] if e["route"] == "rebuild")["route"] = "drain"
        with self.assertRaisesRegex(ValueError, "before KV rebuild"):
            self.audit_copy(resume)

    def test_mixed_cannot_borrow_a_reserved_head_row(self):
        def drop(l):
            next(e for e in l["trace"]["steps"] if len(e["parts"]) == 2)["head_plan"].pop()
        with self.assertRaisesRegex(ValueError, "head reservation"):
            self.audit_copy(drop)

    def test_eos_output_comes_from_verify_argmax(self):
        def add(l):
            l["out"]["output_ids"].append(1)
        with self.assertRaisesRegex(ValueError, "end-to-end ledger"):
            self.audit_copy(add)

    def test_unexposed_requires_complete_same_card_equality(self):
        def drop(l):
            l["out"]["F"] -= 1
        with self.assertRaisesRegex(ValueError, "unexposed"):
            self.audit_copy(drop, 20)


if __name__ == "__main__":
    unittest.main()
