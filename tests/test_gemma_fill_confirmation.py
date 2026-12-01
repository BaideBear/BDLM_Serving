import unittest
from tools.gemma_fill_confirmation import physical


class PhysicalBill(unittest.TestCase):
    def setUp(self):
        self.m = dict(correct=True, N=51, D=2, D_Q=258, E=1, E_Q=256, F=3)
        self.raw = dict(metrics=dict(self.m), roles={"peak_Q": 256},
                        physical=[["encoder", 32], ["decoder", 256], ["encoder", 256], ["decoder", 2]])

    def test_prefill_excluded_and_encoder_charged_but_not_in_decoder_rows(self):
        result = physical(self.raw, self.m)
        self.assertEqual((result["F"], result["D_Q"], result["peak_Q"]), (3, 258, 256))

    def test_over_cap_or_missing_tick_rejected(self):
        self.raw["physical"][1][1] = 257
        with self.assertRaises(ValueError):
            physical(self.raw, self.m)
        self.raw["physical"] = self.raw["physical"][:1]
        with self.assertRaises(ValueError):
            physical(self.raw, self.m)
