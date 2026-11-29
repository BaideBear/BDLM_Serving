import unittest
from experiments.t2t.serving_slots.ordered_p.llada_joint_fallback_report import summary


class TestMeter(unittest.TestCase):
    def test_macro_tpf_pooled_efficiency_and_pairs(self):
        def case(correct,n,f,q):
            return {"case":dict(correct=correct,N=n,F=f,Q=q,failure=None),
                    "observe":[dict(proposal=None)]}
        rows=[dict(first_fork=None, stock=case(True,2,1,8), single=case(True,2,1,8)),
              dict(first_fork={"row":32}, stock=case(False,12,3,20), single=case(True,6,3,24))]
        s=summary(rows)
        self.assertEqual((s["n"],s["treated_cases"],s["single_only"],s["stock_only"]), (2,1,1,0))
        self.assertEqual(s["stock"]["macro_TPF"],3)
        self.assertEqual(s["stock"]["decoder_TE"],.5)
        self.assertEqual(s["single"]["decoder_TE"],.25)

    def test_only_second_weak_real_write_and_first_tie(self):
        from experiments.t2t.serving_slots.ordered_p.llada_joint_fallback import secondary_fallback
        rows=(9,10,32,33)
        def f(old, ids, bits, conf=(.1,.2,.6,.6)):
            return secondary_fallback(rows, rows, old, ids, bits, conf, 999)
        self.assertEqual(f([999]*4,[1,2,3,4],[False]*4),(32,3,.6))
        self.assertIsNone(f([999]*4,[1,2,3,4],[False,False,False,True]))
        self.assertIsNone(f([999]*4,[1,2,999,4],[False]*4))
        self.assertIsNone(f([12,13,999,999],[1,2,3,4],[False]*4))
        self.assertIsNone(f([999,999,14,15],[1,2,3,4],[False]*4))
