from types import SimpleNamespace
from unittest import TestCase, main, mock

from experiments.soft_headroom10 import overlay


def act(q, g):
    return SimpleNamespace(offer=q, rows=q, gain=g, flags=0)


class FrontierTest(TestCase):
    def run_arm(self, mode, gains, timings):
        actions = [[act(q, g) for q, g in zip((4, 8, 16, 32), gains)]]
        def lookup(s, flags):
            return dict(status="exact", context="prompt32", phase="head", time_ms=timings[s])
        policy = SimpleNamespace(n=1, db=SimpleNamespace(config={"runtime_row_limit": 32}),
                                 row_target=4, lookup=lookup)
        base = dict(rid="r", offer=4, quoted_rows=4, predicted_m2t=gains[0])
        receipt = dict(predicted_iter=lookup(4, 0), fallback_reason=None)
        with mock.patch.object(overlay, "MODE", mode), mock.patch(
            "experiments.fixed_batch_interp.curve.slice_for", return_value=((), (), .2)
        ):
            overlay.apply(policy, [base], receipt, actions)
        return base, receipt

    def test_looks_past_overlimit(self):
        base, rc = self.run_arm("include_zero", (1, 2, 3, 4), {4: 10, 8: 11, 16: 10.30, 32: 10.79})
        self.assertEqual(base["offer"], 32)
        self.assertLessEqual(rc["hr"]["upper_fraction"], .10)

    def test_zero_vs_positive(self):
        times = {4: 10, 8: 10.05, 16: 10.10, 32: 10.75}
        self.assertEqual(self.run_arm("positive", (1,)*4, times)[0]["offer"], 4)
        self.assertEqual(self.run_arm("include_zero", (1,)*4, times)[1]["hr"]["zero"], 1)


if __name__ == "__main__":
    main()
