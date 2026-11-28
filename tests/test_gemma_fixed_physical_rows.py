"""Synthetic shape-faithful tapes; no checkpoint, model, GPU, or raw answers."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools import gemma_fixed_physical_rows as audit


TASK = dict(index=0, seed=17000, dataset="gsm8k", task_id="gsm8k/synthetic",
            prompt="Toy prompt", reference="42")
IDENT = {k: TASK[k] for k in audit.IDENTITY}
B, EOS = 256, 106
PROMPT = [2, 123]
SCORE = dict(correct=True, extracted="42", reference="42", metric="numeric_exact_match")


def sample_tape(q, *, cap=False, q64_source=None):
    events, pos, top, boundary = [], [], [], []
    enc = [[list(range(len(PROMPT))), PROMPT[:]]]
    work = [["encoder", len(PROMPT)]]
    cold = {}
    emitted = [11] * (audit.CAP if cap else B + 2)
    emitted[0] = 0  # pad is not a counted token and not an EOS
    if not cap:
        emitted[-1] = EOS

    def append(head, phase, selected, values, *, ef=0, cert=None, terminal=False):
        base = len(PROMPT) + B * head
        width = len(selected)
        sampled = selected if phase == "sample" else []
        physical = [base+p for p in selected]
        e = dict(tick=len(events), ordinal=head, offer=q, decoder_F=1, decoder_Q=width, q=width,
                 history_Q=width, opened=None, discarded=[], positions=physical,
                 head_initialized_before=0 if sampled else B, head_mask_before=B if sampled else 0,
                 route=("dense_single" if q == B else "sparse") if sampled else "verify",
                 dirty_before_absolute=[], dirty_after_absolute=[], written_absolute=[],
                 sampled_absolute=[base+p for p in sampled], encoder_F=ef, encoder_Q=B*ef,
                 encoded=bool(ef), generation_F=1+ef, physical_generation_Q=width+B*ef,
                 parts=[dict(ordinal=head, phase=phase, rows=selected, sampled=sampled, edited=[],
                             admitted=[], input_changed=[], revoked=[], dirty_before=[], dirty_after=[],
                             age_before=0 if sampled else 1, age_after=1)])
        if cert is not None:
            e["full_admission"] = cert
            cold[str(len(events))] = dict(ids=[7]*B, debt=[], accepted=[], age=0, sc=0)
        events.append(e)
        pos.append(physical)
        top.append(values)
        boundary.append(dict(pre=head, post=head+ef, event=head, enc_calls=ef, terminal=terminal))
        work.append(["decoder", width])
        if ef:
            enc.append([list(range(base, base+B)), emitted[head*B:(head+1)*B]])
            work.append(["encoder", B])

    blocks = (len(emitted)+B-1)//B
    for head in range(blocks):
        width = q if head == 0 else B
        cert = None if head == 0 or q == B else dict(
            ordinal=head, nominal_q=q, physical_q=B, valid_rows=B, eligible_rows=B,
            explainable=True, rows=list(range(B)), parent_rows=list(range(q)),
            over_parent_rows=list(range(q, B)), accepted_at_entry=[])
        append(head, "sample", list(range(width)), [11]*width, cert=cert)
        block_tokens = emitted[head*B:(head+1)*B]
        for start in range(0, len(block_tokens), q):
            final = start+q >= len(block_tokens)
            values = (block_tokens+[12]*B)[start:start+q]
            last = head == blocks-1
            append(head, "verify", list(range(start, start+q)), values,
                   ef=int(final and not last), terminal=final and last)

    layers = {name: list(map(len, pos)) for name in audit.PROJECTIONS}
    raw = dict(identity=IDENT.copy(), error=None, events=events, argmax=top, score=SCORE.copy(),
               prompt_sha256=audit.digest(PROMPT))
    if q == 32 or q64_source == "A0":
        return dict(raw, provenance=dict(offer=q, cap=audit.CAP), layer_count=30, positions=pos,
                    decoder=[[r.copy(), [7]*len(r)] for r in pos], encoder=enc, work=work,
                    entry=cold, output=emitted, prompt=PROMPT[:], layers=layers,
                    eos=sorted(audit.EOS), special=sorted(audit.SPECIAL))
    raw.update(hook_issue=None, close_error=None, projection_widths=layers, prompt_q=len(PROMPT),
               decoder_positions=pos, top_level_positions=pos,
               encoder=[dict(positions=p, input_ids=ids) for p, ids in enc], output_ids=emitted,
               eos_ids=sorted(audit.EOS), special_ids=sorted(audit.SPECIAL))
    if q == B:
        raw.update(ordinal_boundary=boundary, decoder_input_hashes=[audit.digest([7]*len(r)) for r in pos])
    return raw


class ToyTokenizer:
    all_special_ids = sorted(audit.SPECIAL)

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, return_dict):
        return {"input_ids": PROMPT}

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return r"\boxed{42}"


class PhysicalRowsTests(unittest.TestCase):
    def test_q64_layouts_have_equal_measured_cost_but_distinct_input_evidence(self):
        reports = []
        for lane, mode in (("A0", "ids"), ("A3", "not_recorded")):
            with self.subTest(lane=lane):
                raw = sample_tape(64, q64_source=lane)
                args = dict(q=64, task=TASK, q64_source=lane, tokenizer=ToyTokenizer(), native_prompt_ids=PROMPT)
                result = audit.rebuild_case(raw, **args)
                self.assertEqual(result["decoder_input_evidence"], mode)
                self.assertTrue(result["official_rescore_verified"] and result["native_prompt_verified"])
                self.assertEqual(result["over"], 192)
                reports.append(tuple(result[k] for k in ("N", "F", "Q", "peak", "over", "terminal", "correct")))
                with self.assertRaisesRegex(ValueError, "explicit A0 or A3"):
                    audit.rebuild_case(raw, q=64, task=TASK)
                with self.assertRaisesRegex(ValueError, "Native prompt IDs"):
                    audit.rebuild_case(raw, **dict(args, native_prompt_ids=[2, 124]))
                projection = raw["layers" if lane == "A0" else "projection_widths"]
                projection["29:k_proj"][0] += 1
                with self.assertRaisesRegex(ValueError, "projection width drift"):
                    audit.rebuild_case(raw, **args)
        self.assertEqual(*reports)

    def test_real_format_adapters(self):
        for q, input_mode in [(32, "ids"), (128, "not_recorded"), (256, "recorded_sha256")]:
            with self.subTest(q=q):
                r = audit.rebuild_case(sample_tape(q), q=q, task=TASK)
                self.assertEqual((r["N"], r["terminal"], r["over"], r["build_Q"], r["peak"]),
                                 (B, "eos", B-q, B if q < B else 0, B))
                self.assertEqual((r["decoder_layers"], r["projection_modules"]), (30, 85))
                self.assertEqual((r["encoder_F"], r["encoder_Q"], r["prefill_Q"]), (1, B, len(PROMPT)))
                self.assertEqual((r["later_first_full_F"], r["later_first_full_Q"]), (1, B))
                self.assertEqual(r["decoder_input_evidence"], input_mode)
                self.assertEqual(r["Q"], r["rolling_Q"]+r["build_Q"])
                self.assertFalse(r["official_rescore_verified"])
                self.assertFalse(r["native_prompt_verified"])

    def test_cap_and_saturated_parent(self):
        r = audit.rebuild_case(sample_tape(256, cap=True), q=256, arm="parent", task=TASK)
        self.assertEqual((r["terminal"], r["N"], r["extra_full_admission_F"]), ("cap", audit.CAP-1, 0))
        self.assertEqual(r["encoder_F"], 7)

    def test_bound_gzip_and_rescore(self):
        raw = sample_tape(256)
        data = gzip.compress(json.dumps(raw).encode())
        with TemporaryDirectory() as d:
            path = Path(d) / "00-candidate.json.gz"
            path.write_bytes(data)
            args = dict(q=256, task=TASK, tokenizer=ToyTokenizer(), native_prompt_sha256=audit.digest(PROMPT))
            r = audit.audit_case(path, expected_raw_sha256=audit.sha256(data).hexdigest(), **args)
            for field in ("official_rescore_verified", "template_prompt_verified",
                          "native_prompt_verified", "raw_sha256_verified"):
                self.assertTrue(r[field])
            with self.assertRaisesRegex(ValueError, "Raw tape digest"):
                audit.audit_case(path, expected_raw_sha256="0"*64, **args)
            path.write_bytes(b'{"events": [], "events": []}')
            with self.assertRaisesRegex(ValueError, "Duplicate raw JSON"):
                audit.audit_case(path, **args)

    def test_rejects_wrong_score_even_with_legal_shape(self):
        raw = sample_tape(128)
        raw["score"]["correct"] = False
        with self.assertRaisesRegex(ValueError, "Official rescore mismatch"):
            audit.rebuild_case(raw, q=128, task=TASK, tokenizer=ToyTokenizer())

    def test_corruption_rejected(self):
        for mutate, reason in [
            (lambda t: t["layers"].pop("28:v_proj"), "30 layers"),
            (lambda t: t["layers"].update({"29:v_proj": t["layers"]["29:k_proj"]}), "shared KV"),
            (lambda t: t["layers"]["29:k_proj"].__setitem__(0, 256), "projection width"),
            (lambda t: t["encoder"][1][1].__setitem__(0, 9), "Encoder did not consume"),
            (lambda t: t["events"][0].__setitem__("offer", 33), "offer"),
            (lambda t: next(e for e in t["events"] if "full_admission" in e).pop("full_admission"), "certificate"),
            (lambda t: t["output"].__setitem__(-1, 9), "Returned IDs"),
            (lambda t: t["special"].remove(0), "special IDs"),
            (lambda t: t["argmax"].pop(), "Incomplete"),
            (lambda t: t["events"][-1].__setitem__("full_admission", {}), "certificate"),
            (lambda t: next(iter(t["entry"].values()))["ids"].__setitem__(0, 9), "fresh-entry"),
        ]:
            with self.subTest(reason=reason):
                raw = sample_tape(32)
                mutate(raw)
                with self.assertRaisesRegex(ValueError, reason):
                    audit.rebuild_case(raw, q=32, task=TASK)

    def test_rejects_unbound_h4_boundary_and_native_mismatch(self):
        raw = sample_tape(256)
        with self.assertRaisesRegex(ValueError, "Native prompt digest"):
            audit.rebuild_case(raw, q=256, task=TASK, native_prompt_sha256="0"*64)
        raw["ordinal_boundary"][-1]["terminal"] = False
        with self.assertRaisesRegex(ValueError, "boundary disagreement"):
            audit.rebuild_case(raw, q=256, task=TASK)


if __name__ == "__main__":
    unittest.main()
