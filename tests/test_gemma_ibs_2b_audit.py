import unittest

from tools.gemma_ibs_2b_audit import audit_row


TASK = dict(index=0, seed=17000, task_id="case", dataset="gsm8k")


def receipt():
    trace = [
        dict(block=b, step=t, q=q, accepted=a, ready=r, cross=0, visible_end=(b+1)*256)
        for b in range(2)
        for t, (q, a, r) in enumerate(((256, 40, 0), (256, 216, 40), (216, 0, 256)))
    ]
    gen = [["decoder", s["q"]] for s in trace[:3]] + [["encoder", 256]] + [
        ["decoder", s["q"]] for s in trace[3:]]
    return dict(TASK, model="gemma", policy="ibs_512", status="success", output_ids=[7]*256 + [1],
                output_text="ok", output_tokens=256, eos=True, truncated=False, trace=trace,
                events=[["encoder", 8], *gen], generation_forwards=7, generation_query_rows=1712,
                generation_physical_padded_rows=1712, max_q=256, max_decoder_q=256,
                tpf=256/7, token_efficiency=256/1712)


def check(row):
    return audit_row(row, TASK, 8, lambda seq: "ok", {1}, {0, 1}, 10)


class PhysicalAudit(unittest.TestCase):
    def test_paid_suffix_and_encoder(self):
        bill = check(receipt())
        self.assertEqual((bill["decoder_Q"], bill["encoder_Q"], bill["prefill_Q"]), (1456, 256, 8))

    def test_width_below_cap_is_not_enough(self):
        row = receipt()
        row["trace"][2]["q"] = row["events"][3][1] = 215
        with self.assertRaisesRegex(ValueError, "actual suffix Q"):
            check(row)

    def test_cannot_cache_current_tick_admissions(self):
        row = receipt()
        row["trace"][0]["ready"] = 1
        with self.assertRaisesRegex(ValueError, "pre-step frontier"):
            check(row)

    def test_encoder_must_follow_closed_block(self):
        row = receipt()
        row["events"][3], row["events"][4] = row["events"][4], row["events"][3]
        with self.assertRaisesRegex(ValueError, "physical forward sequence"):
            check(row)

    def test_first_eos_is_required(self):
        row = receipt()
        row["output_ids"][91] = 1
        with self.assertRaisesRegex(ValueError, "first EOS"):
            check(row)
