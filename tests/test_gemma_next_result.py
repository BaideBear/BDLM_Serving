import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.t2t.serving_slots.ordered_p import gemma_next_result as report


class BoundaryStreamTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        idx, uuid, control = report.LANES[64]
        base = dict(q=64, lane="A0", p=[1,4], protocol="gemma-q64-p1of4-boundary-d-v1")
        reg = dict(**base, samples_sha256=report.PANEL, scorer_sha256=report.SCORER,
                   physical_index=idx, gpu=uuid, controls={"sha256":control}, sources={},
                   qualify_indices=list(range(6)), formal_indices=list(range(90)))
        reg["protocol"]="gemma-q64-p1of4-boundary-d-v6"
        (self.root/"registration.json").write_text(json.dumps(reg))
        (self.root/"exit").write_text("0 0\n")
        begin = dict(**base, kind="start", gpu=uuid, physical_map={"0":uuid},
                     physical_index=idx, controls_sha=control)
        rows = []
        for i in range(90):
            s = dict(correct=True, N=16, F=4, decoder_F=3, encoder_F=1, decoder_Q=128)
            d = dict(s, decoder_Q=96)
            row = dict(index=i, identity=dict(task_id=str(i), index=i, seed=17000+i),
                       kind="pair", q=64, p=[1,4], boundary_ticks=[1], boundary_calls=1,
                       boundary_Q=32, s_bills=s, d_bills=d, s_mother=dict.fromkeys(
                           ("input_equal","ids_equal","tape_equal","positions_equal","bills_equal"),True))
            rows.append(row)
        self.events = [dict(begin,mode="qualify"),*rows[:6],dict(kind="qualified",
                       indices=list(range(6)),protocol=base["protocol"], summary={"exposed_cases":6}),
                       dict(begin,mode="formal")]
        for i,row in enumerate(rows):
            self.events.extend((row, dict(kind="formal_progress",index=i,completed=i+1)))
        total = {a:{k:sum(r[b][k] for r in rows) for k in report.BILLS}
                 for a,b in (("S","s_bills"),("D","d_bills"))}
        self.events.append(dict(**base,kind="complete",cases=90,summary=dict(**total,
                    exposed_cases=90,boundary_calls=90,S_macro_TPF=4,D_macro_TPF=4)))

    def run_report(self):
        (self.root/"gate.stream").write_text("\n".join(map(json.dumps,self.events)))
        return report.seal(self.root)

    def test_only_formal_pairs_count(self):
        d=self.run_report()
        self.assertEqual(d["cohorts"]["all90"]["boundary_calls"],90)
        self.assertEqual(d["cohorts"]["original30"]["D"]["pooled_TE"],16/96)
        self.assertEqual(d["cohorts"]["new60"]["D"]["F"],240)

    def test_empty_exit_is_not_a_success(self):
        (self.root/"exit").write_bytes(b"")
        with self.assertRaisesRegex(ValueError,"process exit"):
            self.run_report()

    def test_formal_gate_repeats_cannot_stand_in_for_missing_ids(self):
        self.events[-3]=self.events[1]
        with self.assertRaisesRegex(ValueError,"frozen control"):
            self.run_report()

    def test_reject_incorrect_decoder_encoder_bill(self):
        self.events[-3]["d_bills"]["F"]+=1
        with self.assertRaisesRegex(ValueError,"Decoder/encoder"):
            self.run_report()
