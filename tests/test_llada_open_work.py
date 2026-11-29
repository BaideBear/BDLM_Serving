import unittest

from experiments.t2t.serving_slots.ordered_p.llada_open_work import account


def receipt():
    def event(i, phase, head, tail, **extras):
        n = len(head)+len(tail)
        return dict(F_index=i, F=1, head_start=0, phase=phase, head_rows=head, tail_rows=tail,
                    rows=head+tail, q=n, lm_head_q=n, layer_physical_q=[n]*20,
                    layer_kv_writes=[n]*20, promoted=[], **extras)
    return dict(arm="L", trace=[
        event(1,"ordinary",[0],[]),
        event(2,"open32",[],list(range(32,64)),open=dict(kind="tail",block_start=32,after_F=1)),
        event(3,"ordinary",[0,1],[32,33])], opened=[32], promoted=[], discarded=[32],
        ordinary_F=2, ordinary_Q=5, early_OPEN_F=1, boundary_OPEN_F=0, OPEN_F=1, OPEN_Q=32,
        F=3, decoder_F=3, Q=37, decoder_Q=37, ordinary_tail_Q=2, tail_Q=34, discarded_tail_Q=34,
        encoder_F=0, rebuild_F=0, rebuild_Q=0, N=1, failure=None)


class WorkTest(unittest.TestCase):
    def test_discard_billed_once(self):
        c = account(receipt(),4)
        self.assertEqual((c["OPEN_Q"], c["ordinary_Q"], c["ordinary_unused_Q"]), (32,5,3))
        self.assertEqual((c["ordinary_mixed_F"], c["discarded_tail_Q"]), (1,34))

    def test_ordinary_cap_or_hidden_physical_work_rejected(self):
        with self.assertRaises(ValueError):
            account(receipt(),2)
        r = receipt()
        r["trace"][-1]["layer_physical_q"][-1] = 32
        with self.assertRaises(ValueError):
            account(r,4)

    def test_refuse_unsealed_or_wrong_arm_cost(self):
        r = receipt()
        r["arm"] = "S"
        with self.assertRaises(ValueError):
            account(r,4)
        r = receipt()
        r["OPEN_Q"] = 0
        with self.assertRaises(ValueError):
            account(r,4)
