"""CPU tests; GEMMA_Q32_BRIEF optionally points to a brief next to its sealed raw."""
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots/ordered_p"))
from gemma_stock_open_parent_brief import cohort_stats, summarize_costs, trace_costs


def arm(n, f, q):
    return dict(correct=True, N=n, F=f, decoder_F=f, decoder_Q=q, encoder_F=0, encoder_Q=0)


def rows():
    return [dict(index=i, exposed=i % 2 == 0,
                 S=arm(17, 2, 21) if i >= 30 else (arm(8, 4, 16) if i % 2 else arm(3, 1, 8)),
                 L=arm(12, 3, 24) if i >= 30 else (arm(6, 3, 16) if i % 2 else arm(4, 2, 10)))
            for i in range(90)]


class CohortTests(unittest.TestCase):
    def test_each_arm_uses_per_case_tpf_and_pooled_decoder_te(self):
        cohorts = cohort_stats(rows())
        self.assertEqual({g: v["cases"] for g, v in cohorts.items()},
                         {"all90": 90, "original30": 30, "new60": 60})
        expected = {
            "original30": {"S": (165, 75, 360, 2.5), "L": (150, 75, 390, 2)},
            "new60": {"S": (1020, 120, 1260, 8.5), "L": (720, 180, 1440, 4)},
            "all90": {"S": (1185, 195, 1620, 6.5), "L": (870, 255, 1830, 10/3)},
        }
        for group, arms in expected.items():
            for side, (n, f, q, macro) in arms.items():
                with self.subTest(group=group, side=side):
                    actual = cohorts[group][side]
                    self.assertEqual((actual["sumN"], actual["N"], actual["F"], actual["decoder_Q"]),
                                     (n, n, f, q))
                    self.assertAlmostEqual(actual["macro_TPF"], macro)
                    self.assertAlmostEqual(actual["pooled_decoder_TE"], n/q)

    def test_missing_duplicate_or_unordered_indices_are_not_a_cohort(self):
        rr = rows()
        for bad in (rr[:-1], rr[:29] + rr[30:31] + rr[30:], rr[:29] + [rr[30], rr[29]] + rr[31:]):
            with self.assertRaisesRegex(ValueError, "paired frozen indices"):
                cohort_stats(bad)


class CostTests(unittest.TestCase):
    @staticmethod
    def step(route, headq, tailq=0, sampled=0):
        def part(ordinal, width, n):
            return dict(ordinal=ordinal, rows=list(range(width)), sampled=list(range(n)))
        opened = route == "open32"
        parts = [part(int(opened), headq, headq if opened else 0)]
        if tailq:
            parts.append(part(1, tailq, sampled))
        return dict(route=route, parts=parts, offer=32, opened=1 if opened else None,
                    decoder_Q=headq + tailq, decoder_F=1, encoded=False, discarded=[])

    def test_open_and_solo_calls_are_not_mixed(self):
        e = self.step
        result = summarize_costs([trace_costs([e("drain", 3), e("open32", 32), e("drain", 32),
                                               e("drain", 7, 25, 0), e("sparse", 22, 8, 3),
                                               e("drain", 6, 24, 13)])])
        d, s = result["mixed_drain"], result["mixed_sparse"]
        self.assertEqual((d["cases"], d["calls"], d["decoder_Q"], d["tail_Q"], d["tail_sampled_Q"],
                          d["tail_refresh_Q"]), (1, 2, 62, 49, 13, 36))
        self.assertEqual((s["calls"], s["decoder_Q"], s["tail_Q"], s["tail_sampled_Q"]), (1, 30, 8, 3))
        o = result["other"]
        self.assertEqual((o["open_F"], o["open_Q"], o["drain_F"], o["resident_tail_spare_drain_F"],
                          o["resident_tail_spare_drain_Q"]), (1, 32, 4, 2, 51))
        self.assertEqual(result["drain_observation"], "mixed drain observed")

    def test_spare_rows_alone_do_not_prove_a_drain_was_eligible(self):
        e = self.step
        for steps, text in (([e("drain", 3)], "no eligible drain:"),
                            ([e("open32", 32), e("drain", 3)], "resident successor and spare")):
            result = summarize_costs([trace_costs(steps)])
            self.assertTrue(result["drain_observation"].startswith(text))
            self.assertEqual(result["mixed_drain"]["tail_Q"], 0)


@unittest.skipUnless(os.environ.get("GEMMA_Q32_BRIEF"), "requires a formal n164 brief")
class SealedBriefTests(unittest.TestCase):
    def test_cohorts_match_individual_sealed_bills(self):
        path = Path(os.environ["GEMMA_Q32_BRIEF"])
        brief = json.loads(path.read_bytes())
        seal = json.loads((path.parent / "full90-verify.json").read_bytes())
        self.assertIs(seal["valid"], True)
        self.assertEqual(seal["raw_sha256"], brief["full90_raw_sha256"])
        self.assertEqual(brief["paired"], brief["cohorts"]["all90"])
        groups = {"all90": range(90), "original30": range(30), "new60": range(30, 90)}
        self.assertEqual(set(groups), set(brief["cohorts"]))
        progress = path.parent / "full90-progress.jsonl"
        rows = [json.loads(line) for line in progress.read_text().splitlines()]
        self.assertEqual([r["index"] for r in rows], list(range(90)))
        for name, indices in groups.items():
            c = brief["cohorts"][name]
            self.assertEqual(c["cases"], len(indices))
            for side in ("S", "L"):
                bills = [rows[i][side] for i in indices]
                n, f, q = (sum(r[k] for r in bills) for k in ("N", "F", "decoder_Q"))
                macro = sum(Fraction(r["N"], r["F"]) for r in bills) / len(indices)
                with self.subTest(group=name, side=side):
                    self.assertEqual([c[side][k] for k in ("sumN", "F", "decoder_Q")], [n, f, q])
                    self.assertAlmostEqual(c[side]["macro_TPF"], float(macro), places=12)
                    self.assertEqual(c[side]["pooled_decoder_TE"], float(Fraction(n, q)))

    def test_mixed_costs_independently_from_formal_L_raw(self):
        path = Path(os.environ["GEMMA_Q32_BRIEF"])
        brief = json.loads(path.read_bytes())
        self.assertEqual((brief["model"], brief["q"], brief["p"]), ("gemma", 32, [1, 4]))
        self.assertIs(brief["policy_supports_mixed_drain"], True)
        measured = []
        with (path.parent / "full90.stream").open() as stream:
            for line in stream:
                if not line.startswith('{"kind":"arm"'):
                    continue
                doc = json.loads(line)
                if doc["arm"] == "L":
                    for e in doc["receipt"]["trace"]["steps"]:
                        if len(e["parts"]) == 2:
                            c = e["parts"][1]
                            measured.append((doc["index"], e["route"], len(c["rows"]), len(c["sampled"])))
        for name, indices in (("all90", range(90)), ("original30", range(30)), ("new60", range(30, 90))):
            for route in ("sparse", "drain"):
                selected = [m for m in measured if m[0] in indices and m[1] == route]
                b = brief["costs"][name]["mixed_"+route]
                self.assertEqual((b["cases"], b["calls"], b["tail_Q"], b["tail_sampled_Q"]),
                                 (len({m[0] for m in selected}), len(selected),
                                  sum(m[2] for m in selected), sum(m[3] for m in selected)))


if __name__ == "__main__":
    unittest.main()
