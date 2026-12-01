import json
import tempfile
import unittest
from pathlib import Path

from tools import ordered_request_matrix as matrix


class FixedMatrixTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        name = "llada21-q8.json"
        self.source = json.loads((matrix.ROOT/"paired_results"/name).read_bytes())
        self.path = self.folder/name

    def test_no_interpolation_or_plotting_of_unsealed_arms(self):
        t = matrix.collect(self.folder)
        self.assertNotIn(("llada21", 8, "L (tail OPEN)", "all90"), t)
        self.assertEqual(list(matrix.runs([4, 8, 16], {4, 16})), [[0], [2]])
        self.assertNotIn(("gemma", 512, "S p=1/4", "all90"), t)

    def test_clean_open_must_pay_refresh_and_match_the_stock_panel(self):
        name="llada-clean-q8-pairs.json"
        for key in (name,"llada21-q8.json"):
            (self.folder/key).write_bytes((matrix.ROOT/"paired_results"/key).read_bytes())
        table=matrix.collect(self.folder)
        self.assertEqual(table["llada21",8,"C (refresh then OPEN)","all90"]["correct"],50)
        pairs=json.loads((self.folder/name).read_bytes())
        pairs["rows"][0]["C"]["F"]-=1
        (self.folder/name).write_text(json.dumps(pairs))
        with self.assertRaisesRegex(ValueError,"per-request accounting"):
            matrix.collect(self.folder)

    def test_first_different_token_can_be_resampled_without_being_rewritten(self):
        from experiments.t2t.serving_slots.ordered_p.llada_open_work import first_difference
        ref={"output_ids":[3]}
        c=dict(prefill_Q=32,output_ids=[9],trace=[
            dict(F_index=2,phase="open32",head_rows=[],tail_rows=[32],sampled=[32],
                 updates=[[32,0,9]]),
            dict(F_index=4,phase="ordinary",head_rows=[32],tail_rows=[],sampled=[32],updates=[])])
        w=first_difference(c,ref)
        self.assertEqual((w["role"],w["later_head_sampled"],w["write_F"]),("successor",True,2))
        c["trace"][1]["sampled"]=[]
        self.assertFalse(first_difference(c,ref)["later_head_sampled"])

    def test_q16_clean_uses_q16_parent_and_keeps_ninety(self):
        name="llada-clean-q16-pairs.json"
        for key in (name,"llada21-q16.json"):
            (self.folder/key).write_bytes((matrix.ROOT/"paired_results"/key).read_bytes())
        table=matrix.collect(self.folder)
        point=table["llada21",16,"C (refresh then OPEN)","all90"]
        self.assertEqual((point["correct"],point["n"]),(61,90))
        pairs=json.loads((self.folder/name).read_bytes())
        pairs["q"]=8
        (self.folder/name).write_text(json.dumps(pairs))
        with self.assertRaisesRegex(ValueError,"registration"):
            matrix.collect(self.folder)

    def test_a800_q4_never_labels_the_h800_no_open_as_same_card(self):
        name="llada-clean-A-q4.json"
        source=matrix.ROOT/"paired_results"/name
        self.folder.joinpath(name).write_bytes(source.read_bytes())
        table=matrix.collect(self.folder)
        self.assertEqual(table["llada21",4,"C (refresh then OPEN)","all90"]["correct"],47)
        self.assertNotIn(("llada21",4,"L (tail OPEN)","all90"),table)
        d=json.loads(source.read_bytes())
        d["same_card_S"]=True
        self.folder.joinpath(name).write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"A800 Q4 panel"):
            matrix.collect(self.folder)

    def test_rejects_partial_pair(self):
        self.source["cohorts"]["all90"]["paired"]["L-D"]["comparator"]["cases"] = 89
        self.path.write_text(json.dumps(self.source))
        with self.assertRaisesRegex(ValueError, "invalid result"):
            matrix.collect(self.folder)

    def test_rejects_wrong_efficiency_denominator(self):
        r = self.source["cohorts"]["all90"]["paired"]["L-D"]["comparator"]
        r["pooled_TE"] = r["N"]/(1+r["decoder_Q"])
        self.path.write_text(json.dumps(self.source))
        with self.assertRaisesRegex(ValueError, "not decoder TE"):
            matrix.collect(self.folder)

    def test_exact_parent_and_cohorts(self):
        self.path.write_text(json.dumps(self.source))
        t = matrix.collect(self.folder)
        for co in matrix.COHORTS:
            self.assertEqual(t["llada21",8,"S p=1/8",co]["correct"],
                             self.source["cohorts"][co]["paired"]["L-S"]["comparator"]["correct"])
            self.assertEqual(t["llada21",8,"L (tail OPEN)",co]["macro_TPF"],
                             self.source["cohorts"][co]["paired"]["L-S"]["candidate"]["macro_TPF"])

    def test_sparse_only_cannot_be_published_as_the_full_q64_method(self):
        d = (matrix.ROOT/"paired_results/gemma-q64-sparse-only.json").read_bytes()
        (self.folder/"gemma-q64.json").write_bytes(d)
        with self.assertRaisesRegex(ValueError, "Wrong Q64 drain policy"):
            matrix.collect(self.folder)

    def test_lending_split_must_sum_to_total_rows(self):
        d = json.loads((matrix.ROOT/"paired_results/gemma-q64-sparse-only.json").read_bytes())
        d.update(opening_policy="sparse-plus-eligible-drain",
                 drain_actual=dict(mixed_calls=2,borrowed_Q=32,sampled_Q=17,refresh_Q=16))
        (self.folder/"gemma-q64.json").write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "Wrong Q64 drain policy"):
            matrix.collect(self.folder)

    def test_six_case_q128_proof_is_not_a_formal_result(self):
        d=dict(model="gemma",q=128,p=[1,4],status="qualified")
        (self.folder/"gemma-q128.json").write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Unsealed Q128"):
            matrix.collect(self.folder)

    def test_q32_qualification_only_is_not_a_formal_result(self):
        d=dict(model="gemma",q=32,p=[1,4],phase="full-qual",valid=True)
        (self.folder/"gemma-q32.json").write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Unsealed Q32"):
            matrix.collect(self.folder)

    def test_v5_b32_qualification_cannot_extend_small_tier_curve(self):
        (self.folder/"llada21-v5-b32.json").write_text(json.dumps(
            {"status":"running", "verified_count":89}))
        with self.assertRaisesRegex(ValueError,"Unsealed v5 Q32"):
            matrix.collect(self.folder)

    def test_unfinished_q64_is_not_the_unified_endpoint(self):
        (self.folder/"llada21-v5-2b.json").write_text(json.dumps(
            dict(status="running",verified_count=89)))
        with self.assertRaisesRegex(ValueError,"Unsealed unified LLaDA Q64"):
            matrix.collect(self.folder)

    def test_paid_eos_is_a_separate_q4_pair_and_checks_all_three_metrics(self):
        name="llada-paid-eos-q4.json"
        src=matrix.ROOT/"paired_results"/name
        dst=self.folder/name
        dst.write_bytes(src.read_bytes())
        table=matrix.collect(self.folder)
        d=json.loads(dst.read_bytes())
        for arm,method in (("S","S (EOS control)"),("paid","Paid EOS")):
            for co in matrix.COHORTS:
                row=table["llada21",4,method,co]
                self.assertEqual(row["correct"], d[co][arm]["correct"])
                self.assertAlmostEqual(row["macro_TPF"],d[co][arm]["macro_TPF"])
                self.assertAlmostEqual(row["pooled_decoder_TE"],d[co][arm]["decoder_TE"])
            self.assertNotIn(("llada21",8,method,"all90"),table)
        for key in ("correct","macro_TPF","decoder_TE"):
            d["all90"]["paid"][key]+=1
            dst.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError,"terminal bill"):
                matrix.collect(self.folder)
            d=json.loads(src.read_bytes())
        d["new60"]["tpf_tied"]+=1
        dst.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"paired outcomes"):
            matrix.collect(self.folder)

    def test_closing_verify_uses_the_matched_control_and_checks_cohorts(self):
        name="gemma-closing-small.json"
        p=self.folder/name
        p.write_bytes((matrix.ROOT/"paired_results"/name).read_bytes())
        t=matrix.collect(self.folder)
        for q,correct,off,on in ((64,85,8.068425,8.209644),(128,88,13.047158,13.417716)):
            self.assertAlmostEqual(t["gemma",q,"S (EOS control)","all90"]["macro_TPF"],off,places=5)
            self.assertAlmostEqual(t["gemma",q,"Fused verify","all90"]["macro_TPF"],on,places=5)
            self.assertEqual(t["gemma",q,"Fused verify","all90"]["correct"],correct)
        packet=json.loads(p.read_bytes())
        packet["points"][0]["cohorts"]["new60"]["on"]["Q"]+=1
        p.write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError,"closing summary drift"):
            matrix.collect(self.folder)

    def test_eos_small_tiers_use_only_their_own_90_pairs(self):
        for q in (8,16):
            name=f"llada-paid-eos-q{q}.json"
            (self.folder/name).write_bytes((matrix.ROOT/"paired_results"/name).read_bytes())
        t=matrix.collect(self.folder)
        for q,v in ((8,2.6308765),(16,3.8093522)):
            self.assertAlmostEqual(t["llada21",q,"Paid EOS","all90"]["macro_TPF"],v,places=6)
            self.assertEqual(t["llada21",q,"Paid EOS","all90"]["correct"],75)
        p=self.folder/"llada-paid-eos-q8.json"
        p.write_bytes((self.folder/"llada-paid-eos-q16.json").read_bytes())
        with self.assertRaisesRegex(ValueError,"Unsealed Q8"):
            matrix.collect(self.folder)

    def test_q64_pairs_are_bound_to_the_new_endpoint_and_flow(self):
        pair_name="llada21-v5-2b-pairs.json"
        for name in (pair_name,"llada21-v5-2b.json"):
            (self.folder/name).write_bytes((matrix.ROOT/"paired_results"/name).read_bytes())
        matrix.collect(self.folder)
        p=self.folder/pair_name
        d=json.loads(p.read_bytes())
        d["contrasts"]["flow_w2"]["new60"]["comparator"]["correct"]-=1
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Q64 paired endpoint"):
            matrix.collect(self.folder)

    def test_joint_fallback_shows_both_h800_arms_and_keeps_paired_counts(self):
        name="llada-joint-fallback-q64.json"
        source=matrix.ROOT/"paired_results"/name
        d=json.loads(source.read_bytes())
        p=self.folder/name
        p.write_bytes(source.read_bytes())
        table=matrix.collect(self.folder)
        for case,method in (("stock","Stock fallback (H)"),("single","No second fallback")):
            self.assertEqual(table["llada21",64,method,"all90"]["correct"],
                             d["full90"][case]["correct"])
        d["original30"]["stock_only"]+=1
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Q64 paired outcomes"):
            matrix.collect(self.folder)

    def test_single_post_edit_stays_separate_from_dual_post_edit(self):
        name="llada-q32-post-edit-h4-completion.json"
        path=self.folder/name
        path.write_bytes((matrix.ROOT/"paired_results"/name).read_bytes())
        t=matrix.collect(self.folder)
        self.assertEqual(t["llada21",32,"Single writeback (H4)","all90"]["correct"],77)
        self.assertEqual(t["llada21",32,"Single post-edit (H4)","all90"]["correct"],76)
        self.assertNotIn(("llada21",64,"Single post-edit (H4)","all90"),t)
        d=json.loads(path.read_bytes())
        d["summary"]["original30"]["treatment"]["Q"]-=1
        path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Changed H4 Q32"):
            matrix.collect(self.folder)

    def test_paid_writeback_shows_one_new_point_and_checks_actual_decoder_q(self):
        name="llada_joint_factor_q64_compact.json"
        dst=self.folder/name
        src=matrix.ROOT/"paired_results"/name
        dst.write_bytes(src.read_bytes())
        d=json.loads(dst.read_bytes())
        table=matrix.collect(self.folder)
        self.assertNotIn(("llada21",32,"Writeback T2T","all90"),table)
        for co in matrix.COHORTS:
            a=d["cohorts"][co]["treatment"]
            row=table["llada21",64,"Writeback T2T",co]
            self.assertEqual(row["correct"],a["correct"])
            self.assertAlmostEqual(row["macro_TPF"],a["macro_TPF"])
            self.assertAlmostEqual(row["pooled_decoder_TE"],a["N"]/a["Q"])
        d["cohorts"]["original30"]["treatment"]["Q"]+=1
        dst.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"writeback bill"):
            matrix.collect(self.folder)

    def test_gemma_s_at_b_requires_new_receipt_and_cannot_fill_in_its_l(self):
        name="gemma-v5-b256.json"
        src=matrix.ROOT/"paired_results"/name
        d=json.loads(src.read_bytes())
        dst=self.folder/name
        dst.write_text(json.dumps(d))
        table=matrix.collect(self.folder)
        self.assertEqual(table["gemma",256,"S p=1/4","all90"]["correct"],83)
        self.assertNotIn(("gemma",256,"L (tail OPEN)","all90"),table)
        self.assertNotIn(("gemma",256,"S p=1/8","all90"),table)
        d["compact"]["rows"][20]["decoder_Q"]-=1
        dst.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"physical bill"):
            matrix.collect(self.folder)

    def test_gemma_q512_published_pair_cannot_substitute_another_parent(self):
        name="gemma-q512-s-A2.json"
        d=json.loads((matrix.ROOT/"paired_results"/name).read_bytes())
        path=self.folder/name
        path.write_text(json.dumps(d))
        table=matrix.collect(self.folder)
        self.assertAlmostEqual(table["gemma",512,"S p=1/4","all90"]["macro_TPF"],25.343824243267303)
        self.assertNotIn(("gemma",512,"L (tail OPEN)","all90"),table)
        d["cohorts"]["original30"]["metrics"]["packed_Flow_W2_Q512"]["correct"]-=1
        path.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"comparison source drift"):
            matrix.collect(self.folder)

    def test_gemma_q256_l_requires_real_parent_and_charges_rebuild(self):
        for name in ("gemma-v5-b256-l.json","gemma-v5-b256.json"):
            src=matrix.ROOT/"paired_results"/name
            (self.folder/name).write_bytes(src.read_bytes())
        l=self.folder/"gemma-v5-b256-l.json"
        d=json.loads(l.read_bytes())
        t=matrix.collect(self.folder)
        self.assertEqual(t["gemma",256,"L (tail OPEN)","all90"]["correct"],83)
        self.assertAlmostEqual(t["gemma",256,"L (tail OPEN)","all90"]["macro_TPF"],22.6759869966)
        self.assertNotIn(("gemma",256,"L at B","all90"),t)
        d["compact"]["rows"][0]["rebuild_Q"]-=1
        l.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"rebuild bill"):
            matrix.collect(self.folder)
        (self.folder/"gemma-v5-b256.json").unlink()
        with self.assertRaisesRegex(ValueError,"wrong S parent"):
            matrix.collect(self.folder)

    def test_v5_b32_only_extends_frozen_share_not_other_shares(self):
        # Synthetic figures only exercise table admission, never the frozen result directory.
        p=self.folder/"llada21-v5-b32.json"
        protocol="llada21-tail-open32-v5-b32-p1of8"
        d=dict(status="complete",verified_count=90,exit=["0","0"],missing=[],protocol=protocol,
               preflight=dict(samples=matrix.PANEL,protocol=protocol,q=32,p=[1,8],threshold=[.85,.50],
               frozen_p="e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a"),
               case_hashes={str(i):f"{i:064x}" for i in range(90)},archive_sha256="0"*64,
               qualification_sha256="1"*64,cohorts={})
        for co,n in matrix.COHORTS.items():
            s=dict(F=n,Q=n*32,ordinary_F=n,ordinary_Q=n*32,N=n,macro_TPF=1,pooled_TE=1/32,
                   early_OPEN_F=0,boundary_OPEN_F=0,ordinary_prefix_Q=0,correct=n)
            l=dict(s,F=n*2,Q=n*64,early_OPEN_F=n,macro_TPF=.5,pooled_TE=1/64)
            d["cohorts"][co]=dict(n=n,exposed=n,S=s,L=l)
        p.write_text(json.dumps(d))
        table=matrix.collect(self.folder)
        self.assertIn(("llada21",32,"S p=1/8","all90"), table)
        self.assertNotIn(("llada21",32,"S p=1/4","all90"), table)
        self.assertNotIn(("llada21",32,"S at B","all90"), table)
        d["preflight"]["threshold"]=[.45,.50]
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,"Different v5 Q32"):
            matrix.collect(self.folder)
