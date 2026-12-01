"""Model-free state-machine tests. No weights or model inference."""
import random
from types import SimpleNamespace as NS
import unittest

try:
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import (
        B, FULL, TIERS, CombinedRequest, close_call)
except ModuleNotFoundError as exc:
    if exc.name != "transformers.models.diffusion_gemma":
        raise
    raise unittest.SkipTest("requires the pinned DiffusionGemma runtime") from exc
from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas
from experiments.t2t.serving_slots.gemma_partial_close import prefix_width
from experiments.t2t.serving_slots.gemma_strict_rows import StrictRows


class Sampler:
    def __init__(self, *, closing=False):
        self.phase, self.age, self._sealed = "sample", 0, {}

    def begin_close(self):
        assert self.phase == "sample"
        self.phase = "closing"

    def close_chunk(self, rows, project):
        assert self.phase == "closing"
        self._sealed.update(zip(rows, project(rows, None, None), strict=True))


class Tape:
    def __init__(self, ids):
        self.ids = ids

    def __getitem__(self, slices):
        return self.ids[slices[1]]


def state(q, cap=2048):
    r = object.__new__(CombinedRequest)
    r.fixed_q, r.origin, r.ordinal, r.tick = q, 19, 0, 0
    r.max_new_tokens, r.law, r.cursor = cap, Law(1, 4), 0
    r.tail, r.rebuild, r.eos, r.status = None, False, {7}, "ready"
    r.rows, r.sampler, r.bank = StrictRows(48), Sampler(), NS(live=[])
    r.tokens = []
    return r


class CombinedTest(unittest.TestCase):
    def test_measured_terminal_prefix(self):
        rng = random.Random(4)
        for q in (32, 64, 128):
            for _ in range(300):
                debt = set(rng.sample(range(B), rng.randrange(B+1)))
                call = close_call(q, 9, 1, 0, {9+i for i in debt})
                self.assertEqual(tuple(sorted(set(call.rows))), call.rows)
                self.assertLessEqual(len(call.rows), q)
                self.assertTrue(set(sorted(9+i for i in debt)[:q]) <= set(call.rows))
                self.assertEqual(call.rows[:len(call.verify)], tuple(9+i for i in call.verify))
                k = q if debt <= set(range(q)) else prefix_width(debt, q)
                self.assertEqual(call.verify, tuple(range(k)))

    def test_only_full_2b_can_admit_and_no_phantom_tail(self):
        for q in TIERS:
            for cap in (B, 2*B):
                r = state(q, cap)
                r._spawn = lambda: Canvas(1, StrictRows(48), Sampler())
                def apply(states, pos, sampled, prefix, cold, offer, route):
                    self.assertEqual(offer, q)
                    self.assertEqual(pos, tuple(range(r.origin, r.origin+min(q, cap))))
                    self.assertEqual(sorted(sampled), list(pos))
                    self.assertEqual(len(states), 2 if cap == q == 2*B else 1)
                    return dict(parts=[])
                r._apply = apply
                ev = r._advance(q)
                self.assertEqual(ev["joint_admission"], cap == q == 2*B)
                self.assertEqual(ev["open_F"], 0)

    def test_sparse_warm_rows_match_ordered_rule(self):
        r = state(64)
        r.rows.initialized, r.rows.accepted = FULL, frozenset(range(110))
        r.rows.dirty = frozenset((0, 1, 2, 3))
        def apply(states, pos, sampled, prefix, cold, offer, route):
            self.assertEqual(route, "sparse")
            self.assertEqual(set(prefix), set(range(r.origin+95, r.origin+110)))
            self.assertEqual(set(pos), {r.origin+j for j in (*range(4), *range(95, 155))})
            self.assertEqual(set(sampled), set(pos))
            self.assertEqual(cold, ())
            return dict(parts=[])
        r._apply = apply
        r._advance(64)

    def test_overdrawn_or_misaligned_terminal_debt(self):
        self.assertEqual(close_call(32, 17, 1, 0, range(17, 50)).verify, ())
        self.assertEqual(close_call(32, 17, 1, 249, ()).rows, tuple(range(266, 273)))
        for q, count, cursor, debt in [(32, 2, 0, ()), (64, 1, 4, (100,)),
                                       (512, 2, 0, (529,)), (256, 1, 0, (16,))]:
            with self.assertRaises(ValueError):
                close_call(q, 17, count, cursor, debt)

    def test_partial_prefix_eos_waits_and_all_dirty_paid(self):
        r = state(64)
        r.rows.initialized = r.rows.accepted = FULL
        r.rows.dirty = frozenset((3, 170))
        r._project = lambda states, pos: Tape([7 if i == r.origin+3 else 9 for i in pos])
        first = r._advance(64)
        self.assertEqual((first["q"], first["verify_range"], first["route"]),
                         (64, [0, 63], "verify_paid_prefix"))
        self.assertEqual((r.status, list(r.rows.dirty), r.tokens), ("ready", [], []))
        self.assertEqual((r.rows.age, r.sampler.age), (0, 0))
        second = r._advance(64)
        self.assertEqual((second["verified_eos_end"], r.status, r.tokens), (4, "done", [9,9,9,7]))
        self.assertEqual(second["positions"], list(range(r.origin+63, r.origin+127)))
        self.assertEqual(r.tick, 2)

    def test_full_dual_verify_keeps_promoted_state_not_old_bank(self):
        r = state(512)
        r.rows.initialized = r.rows.accepted = FULL
        t = r.tail = Canvas(1, StrictRows(48), Sampler())
        t.rows.initialized, t.rows.dirty = FULL, frozenset((12, 150))
        r.rows.dirty = frozenset((200,))
        r._project = lambda states, pos: Tape([11]*B + [7]*B)
        def commit():
            self.assertFalse(r.rows.dirty | t.rows.dirty)
            self.assertEqual(len(r.sampler._sealed), B)
            self.assertFalse(t.sampler._sealed)
            r.tokens = list(r.sampler._sealed.values())
            r.rows, r.sampler, r.tail = t.rows, t.sampler, None
            r.bank, r.cache = NS(live=[]), NS(get_seq_length=lambda: r.origin+B)
            r.ordinal, r.rebuild = 1, True
            return True
        r._commit = commit
        ev = r._advance(512)
        self.assertEqual((ev["decoder_Q"], ev["encoder_Q"], ev["promoted"]), (512, 256, 1))
        self.assertIsNone(ev["verified_eos_end"])
        self.assertEqual(r.tokens, [11]*B)
        self.assertEqual(t.sampler.phase, "sample")
        self.assertTrue(r.rebuild)

    def test_unsupported_switch_does_not_poison_request(self):
        r = state(64)
        with self.assertRaisesRegex(ValueError, "fixed"):
            r.step(128)
        self.assertEqual((r.status, r.tick), ("ready",0))
