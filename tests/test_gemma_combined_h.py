import unittest

from experiments.t2t.serving_slots.ordered_p.gemma_combined_h import (
    B,
    TRIGGERS,
    canonical_part,
    canonical_step,
    compare,
    route_class,
)


def step(q, route, *, verified=None, eos=None, edit_role="admitted"):
    part = dict(ordinal=0, phase="sample", rows=list(range(B)), sampled=list(range(B)),
                dirty_before=[], dirty_after=[3], admitted=[], edited=[],
                revoked=[], input_changed=[3], age_before=0, age_after=2)
    part[edit_role] = [3]
    return dict(tick=0, ordinal=0, q=q, positions=list(range(B)), route=route,
                decoder_F=1, decoder_Q=q, encoder_F=0, encoder_Q=0, encoded=False,
                promoted=None, verified_head_ids=verified, verified_eos_end=eos,
                parts=[part])


def row(trace, q, ids=(1, 2, 3)):
    return dict(output_ids=list(ids), N=len(ids), correct=True, F=1, decoder_F=1,
                encoder_F=0, decoder_Q=q, encoder_Q=0, trace=trace, origin=0)


class TestRoute(unittest.TestCase):
    def test_parent_and_candidate_route_names_coarsen(self):
        self.assertEqual(route_class("dense_single"), "sample")
        self.assertEqual(route_class("s_full_sample"), "sample")
        self.assertEqual(route_class("sparse"), "sample")
        self.assertEqual(route_class("verify"), "verify")
        self.assertEqual(route_class("verify_paid"), "verify")
        self.assertEqual(route_class("s_full_verify"), "verify")
        self.assertEqual(route_class("drain"), "drain")

    def test_triggers(self):
        self.assertEqual(TRIGGERS, {256: 0, 512: 0})


class TestCanonical(unittest.TestCase):
    def test_write_roles_are_a_union_not_a_name_match(self):
        parent = canonical_part(dict(ordinal=0, phase="sample", rows=[0, 1], sampled=[0, 1],
                                     dirty_before=[], dirty_after=[1], admitted=[1],
                                     revoked=[], input_changed=[1], age_before=0, age_after=1), 0)
        cand = canonical_part(dict(ordinal=0, phase="sample", rows=[0, 1], sampled=[0, 1],
                                   dirty_before=[], dirty_after=[1], edited=[1],
                                   input_changed=[], age_before=0, age_after=1), 0)
        self.assertEqual(parent["writes"], [1])
        self.assertEqual(cand["writes"], [1])

    def test_absolute_fallback_from_parts(self):
        s = canonical_step(step(B, "dense_single"), 0)
        self.assertEqual(s["dirty_before"], [])
        self.assertEqual(s["dirty_after"], [3])
        self.assertEqual(s["parts"][0]["writes"], [3])


class TestCompare(unittest.TestCase):
    def test_physical_equality_ignores_missing_parent_metadata(self):
        parent = row([step(B, "dense_single")], B)
        cand = row([step(B, "s_full_sample", verified=[1, 2], eos=None, edit_role="edited")], B)
        got = compare(parent, cand, B, 0)
        self.assertTrue(got["ok"])
        self.assertEqual(got["steps"], 1)

    def test_different_bill_fails(self):
        parent = row([step(B, "dense_single")], B)
        cand = row([step(B, "dense_single")], B)
        cand["decoder_Q"] += 1
        self.assertFalse(compare(parent, cand, B, 0)["ok"])

    def test_different_physical_position_fails(self):
        parent = row([step(B, "dense_single")], B)
        cand_step = step(B, "dense_single")
        cand_step["positions"] = list(range(1, B + 1))
        self.assertFalse(compare(parent, row([cand_step], B), B, 0)["ok"])

    def test_different_delivery_fails(self):
        parent = row([step(B, "dense_single")], B)
        cand = row([step(B, "dense_single")], B, ids=(1, 2, 4))
        self.assertFalse(compare(parent, cand, B, 0)["ok"])


if __name__ == "__main__":
    unittest.main()
