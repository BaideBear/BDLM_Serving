"""Build the fixed-Q matrix from published controls and completed paired reports."""
import argparse
import csv
import json
import re
import sys
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

BASE = Path(__file__).resolve().parents[1] / "experiments/t2t/serving_slots"
ROOT = BASE / "ordered_p"
CONTROL = BASE / "controls/coverage-profile-search/fixed-share-comparison.csv"
Q = {"llada21": (4, 8, 16, 32, 64), "gemma": (32, 64, 128, 256, 512)}
NAMES = {"llada21": "LLaDA 2.1", "gemma": "DiffusionGemma"}
SHARES = ("0", "1/8", "1/4", "3/8")
SELECTED = {"llada21":"1/8", "gemma":"1/4"}
COHORTS = {"all90":90, "original30":30, "new60":60}
PANEL = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
SERIES = [*("S p="+p for p in SHARES), "L (tail OPEN)", "D (boundary OPEN)",
          "Direct 2B", "IBS capped", "IBS nominal", "Native", "Flow W1/W2",
          "S at B", "L at B", "D at B", "L sparse steps only","C (refresh then OPEN)",
          "No second fallback","Stock fallback (H)","S (EOS control)","Paid EOS","Fused verify",
          "Writeback T2T","Single writeback (H4)","Single post-edit (H4)"]
BASELINES = {"IBS capped","IBS nominal","Native","Flow W1/W2"}
COLORS = ["#77828b","#17764a","#2974a3","#98682c","#8a237b","#ba4861","#bd4425",
          "#292e33","#585b62","#394f78","#287c81","#224e3b","#8a237b","#ba4861","#8d5842","#00758b",
          "#be6d0c","#65533d","#7b756c","#bc4317","#007c63","#3354ad","#39485a","#954925"]
MARKERS = ["o","o","o","o","P","v","D","s","s","X","^","*","P","v","h","d","p","+","x","D","d","^","s","v"]


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate(ok, why):
    if not ok:
        raise ValueError(why)


def collect(folder):
    table = {}

    def add(model,q,method,cohort,n,correct,tpf,te,source):
        q,n,correct,tpf,te = int(q),int(n),int(correct),float(tpf),float(te)
        key = model,q,method,cohort
        validate(key not in table and method in SERIES and q in Q[model] and n==COHORTS[cohort]
                 and 0 <= correct <= n and isfinite(tpf) and tpf>0 and 0<te<=1,
                 f"Duplicate or invalid result: {key}")
        table[key] = dict(model=model,q_offer=q,method=method,cohort=cohort,n=n,
                          correct=correct,macro_TPF=tpf,pooled_decoder_TE=te,source=source)

    def stats(model,q,method,cohort,r,src):
        validate(r["F"] > 0 and r["decoder_Q"] > 0 and
                 isclose(r["pooled_TE"], r["N"]/r["decoder_Q"],rel_tol=1e-12), "not decoder TE")
        add(model,q,method,cohort,r["cases"],r["correct"],r["macro_TPF"],r["pooled_TE"],src)

    for model in Q:
        path = ROOT/(model+"-s-grid.csv")
        for r in read_csv(path):
            validate(r["model"] == model and r["method"]=="S" and r["p"] in SHARES and
                     int(r["q"]) in Q[model][:3], "wrong p-only source")
            add(model,r["q"],"S p="+r["p"],r["cohort"],r["n"],r["correct"],r["macro_TPF"],
                r["pooled_TE"],path.name)
        validate(sum(k[0]==model for k in table)==36, "incomplete four-share grid")
    for r in read_csv(CONTROL):
        method = r["method"]
        if method not in ("IBS capped","IBS nominal","Native","Flow W1","Flow W2"):
            continue
        add(r["model"],r["q_offer"],"Flow W1/W2" if method.startswith("Flow ") else method,
            {"frozen90":"all90"}.get(r["cohort"],r["cohort"]),r["n"],r["correct"],r["macro_TPF"],
            r["token_efficiency"],r["source"])
    for model,budgets in Q.items():
        for co in COHORTS:
            for method, expected in (("IBS capped",budgets[:4]),("IBS nominal",budgets[-1:]),
                                     ("Flow W1/W2",budgets[-2:]),("Native",budgets[-2:-1])):
                validate(sorted(k[1] for k in table if (k[0],k[2],k[3])==(model,method,co))
                         == list(expected), "incomplete baseline coverage")
    direct = ROOT/"direct64-isolated-pairs-verified.json"
    d = json.loads(direct.read_bytes())
    validate(d["frozen90"] == PANEL, "direct64 different panel")
    for co in COHORTS:
        stats("llada21",64,"Direct 2B",co,
              d["contrasts"]["direct64_isolated-vs-flow_w2"][co]["candidate"],direct.name)
    g = ROOT/"gemma_full2b_report/cohorts.csv"
    for r in read_csv(g):
        if r["arm"] == "direct_q512":
            validate(isclose(float(r["pooled_TE"]), int(r["N"])/int(r["decoder_Q"])), "direct512 TE")
            add("gemma",512,"Direct 2B",{"frozen90":"all90"}.get(r["cohort"],r["cohort"]),
                r["requests"],r["correct"],r["macro_TPF"],r["pooled_TE"],"gemma_full2b_report/cohorts.csv")

    def check_s(model,q,co,r):
        parent=table[model,q,"S p="+SELECTED[model],co]
        validate(r["cases"]==parent["n"] and r["correct"]==parent["correct"] and
                 isclose(r["macro_TPF"],parent["macro_TPF"],rel_tol=1e-12) and
                 isclose(r["pooled_TE"],parent["pooled_decoder_TE"],rel_tol=1e-12),
                 f"paired S != frozen S: {model} Q{q} {co}")

    for p in sorted(folder.glob("llada21-q*.json")):
        d=json.loads(p.read_bytes())
        q=d["q"]
        validate(d["model"]=="llada21" and d["samples_sha256"]==PANEL and d["p"]==[1,8] and
                 q in Q["llada21"][:3] and p.name==f"llada21-q{q}.json" and
                 set(d["shard_seals"])=={"H0","H4"}, f"wrong work report: {p.name}")
        for co in COHORTS:
            paired=d["cohorts"][co]["paired"]
            check_s("llada21",q,co,paired["L-S"]["comparator"])
            validate(paired["L-S"]["candidate"]==paired["L-D"]["candidate"], "different L in pair")
            for method,r in (("L (tail OPEN)",paired["L-S"]["candidate"]),
                             ("D (boundary OPEN)",paired["L-D"]["comparator"])):
                stats("llada21",q,method,co,r,p.name)
    p=folder/"llada21-v5-b32.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        protocol="llada21-tail-open32-v5-b32-p1of8"
        validate(d.get("status")=="complete" and d.get("verified_count")==90 and
                 d.get("exit")==["0","0"] and d.get("missing")==[] and d.get("protocol")==protocol,
                 "Unsealed v5 Q32 pair")
        f=d["preflight"]
        validate(f["samples"]==PANEL and f["protocol"]==protocol and f["q"]==32 and
                 f["p"]==[1,8] and f["threshold"]==[.85,.50] and
                 f["frozen_p"]=="e1f1b143b5bfe5eea340b5aba6ee27fdd78731b29389f12b487d75d03ad4036a"
                 and set(d["case_hashes"])=={str(i) for i in range(90)} and
                 all(re.fullmatch("[0-9a-f]{64}",v) for v in (
                     *d["case_hashes"].values(),d["archive_sha256"],d["qualification_sha256"])),
                 "Different v5 Q32 registration or incomplete receipts")
        for co,n in COHORTS.items():
            c=d["cohorts"][co]
            validate(c["n"]==n and c["S"]["early_OPEN_F"]==c["S"]["boundary_OPEN_F"]==0 and
                     c["S"]["ordinary_prefix_Q"]==0 and 0<=c["exposed"]<=n,
                     "v5 Q32 no-open parent changed")
            for arm,method in (("S","S p=1/8"),("L","L (tail OPEN)")):
                r=c[arm]
                opens=r["early_OPEN_F"]+r["boundary_OPEN_F"]
                validate(r["F"]==r["ordinary_F"]+opens and r["Q"]==r["ordinary_Q"]+32*opens,
                         "v5 Q32 OPEN bill mismatch")
                stats("llada21",32,method,co,dict(r,cases=n,decoder_Q=r["Q"]),p.name)
        validate(d["cohorts"]["all90"]["exposed"]>0, "v5 Q32 treatment never exercised")
    p=folder/"llada21-v5-2b.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d.get("status")=="complete" and d.get("verified_count")==90 and
                 d.get("protocol")=="llada21-v5-fixed-2b-p1of8-v1" and d.get("frozen_samples")==PANEL
                 and (d["q"],d["p"],d["m2t"],d["t2t"])==(64,[1,8],.85,.50)
                 and all(re.fullmatch("[0-9a-f]{64}",d[k]) for k in
                         ("run_log_sha256","source","qualification_sha256")),
                 "Unsealed unified LLaDA Q64")
        g=d["physical_gate"]
        validate(g["status"]=="pass" and (g["physical_F"],g["physical_Q"],g["projection_layers"],
                 g["expert_extra_calls"])==(1,64,20,19) and all(g[k] is True for k in
                 ("repeat_exact","future_head_bitwise_equal","future_changes_own_block",
                  "legal_head_changes_successor","dirty_kv_exact","legal_cached_kv_effect")),
                 "Missing Q64 causal/shape qualification")
        for co in COHORTS:
            r=d["cohorts"][co]
            validate(r["OPEN_Q"]==r["OPEN_F"]==r["optional_prefix_Q"]==0 and
                     r["prefill_F"]==COHORTS[co] and 0<r["full64_F"]<=r["joint_F"]<=r["F"]
                     and r["Q"]>=64*r["full64_F"] and r["Q"]<=64*r["F"]
                     and r["promoted"]>0 and r["discarded_tail_Q"]<=r["tail_Q"]<=r["Q"],
                     "Invalid unified Q64 bill")
            stats("llada21",64,"S p=1/8",co,dict(r,decoder_Q=r["Q"]),p.name)
    pairs=folder/"llada21-v5-2b-pairs.json"
    if pairs.is_file():
        d=json.loads(pairs.read_bytes())
        validate(p.is_file() and d["compact_sha256"]==sha256(p.read_bytes()).hexdigest()
                 and d["frozen_samples"]==PANEL, "Wrong Q64 comparison receipt")
        for co,n in COHORTS.items():
            r=d["contrasts"]["flow_w2"][co]
            for side,method in (("candidate","S p=1/8"),("comparator","Flow W1/W2")):
                v=r[side]
                point=table["llada21",64,method,co]
                validate(v["cases"]==n and v["correct"]==point["correct"]
                         and isclose(v["macro_TPF"],point["macro_TPF"])
                         and isclose(v["pooled_TE"],point["pooled_decoder_TE"]),
                         "Q64 paired endpoint differs from matrix")
            validate(r["TPF_wins"]+r["TPF_losses"]+r["TPF_ties"]==n and
                     r["correct_wins"]+r["correct_both"]==r["candidate"]["correct"] and
                     r["correct_losses"]+r["correct_both"]==r["comparator"]["correct"] and
                     sum(r[k] for k in ("correct_wins","correct_losses","correct_both","correct_neither"))==n,
                     "Invalid Q64 pair counts")
    p=folder/"llada21-bridge-b.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d["status"]=="complete" and d["verified_count"]==90 and d["exit"]==[0,0] and
                 d["errors"]==d["missing"]==[] and d["stack"]["samples"]==PANEL and
                 d["stack"]["protocol"]=="llada-b32-strong-stock-w1-tail-only-v1" and
                 set(d["case_hashes"])=={str(i) for i in range(90)}, "Unsealed strong W1 Q32 bridge")
        for co in COHORTS:
            for arm in ("S","L","D"):
                c = d["cohorts"][co]
                r = c[arm]
                stats("llada21",32,arm+" at B",co,dict(r,cases=c["n"],decoder_Q=r["Q"]),p.name)
    p=folder/"gemma-q512-s-A2.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d.get("schema")=="gemma-q512-fixed-s-compact-v1" and d.get("status")=="sealed"
                 and d.get("exit")==[0,0] and d.get("sample_sha256")==PANEL and
                 d.get("archive_seal_sha256")=="18ba68be92ca6d3242d268621b893d61e0a63fea110d97025adb2e2c883f31c9",
                 "Unsealed fixed Gemma Q512")
        rows=d["rows"]
        validate([x["index"] for x in rows]==list(range(90)) and sha256(b"".join(
                 bytes.fromhex(x["receipt_sha256"]) for x in rows)).hexdigest()==d["ordered_receipts_sha256"]
                 and d["ordered_receipts_sha256"]=="e3673dc502469bf2aea173595b584ddbcc7c93c23abff03255bfcd92df209f31",
                 "Incomplete fixed Gemma Q512 panel")
        for co,part in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            data=[x["S_Q512"] for x in part]
            m=d["cohorts"][co]["metrics"]
            r=m["S_Q512"]
            validate(all(x["F"]==x["decoder_F"]+x["encoder_F"] and x["decoder_Q"]<=512*x["decoder_F"]
                         and x["decoder_Q"]>=256*x["decoder_F"] and x["decoder_Q"]%256==0
                         and x["encoder_Q"]==256*x["encoder_F"] for x in data) and
                     all(r[k]==sum(x[k] for x in data) for k in ("F","decoder_Q","correct","N"))
                     and isclose(r["macro_TPF"],mean(x["N"]/x["F"] for x in data)), "Q512 charge mismatch")
            for key,method,q_offer in (("packed_Flow_W2_Q512","Flow W1/W2",512),
                                       ("native_Q256","Native",256)):
                ref=table["gemma",q_offer,method,co]
                validate(ref["correct"]==m[key]["correct"] and isclose(ref["macro_TPF"],m[key]["macro_TPF"])
                         and isclose(ref["pooled_decoder_TE"],m[key]["pooled_decoder_TE"]),
                         "Q512 comparison source drift")
            stats("gemma",512,"S p=1/4",co,dict(r,pooled_TE=r["pooled_decoder_TE"]),p.name)
    p=folder/"gemma-bridge-b.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d["schema"]=="gemma_q256_a1_native_argmax_open32_paired90_v1" and
                 d["samples_sha"]==PANEL==d["model"]["samples_sha256"] and d["model"]["verified"] is True and
                 d["p"]=="1/4" and d["S"]["kind"]=="same_device_native_argmax_step256" and
                 d["L"]["kind"]=="native_argmax_open32_bridge" and
                 d["receipt_sha"]["panel"]=="b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02" and
                 d["pairs"]["same_task_seed_input"]==d["qa"]["physical_ledger_verified_cases"]==90
                 and d["qa"]["diagnostics_in_formal"] is False and
                 d["qa"]["controlled_safety_witness"]["scored"] is False and
                 d["qa"]["causal"]["checks"] and all(d["qa"]["causal"]["checks"].values()),
                 "Unsealed native Q256 bridge")
        for co in COHORTS:
            for arm in ("S","L"):
                stats("gemma",256,arm+" at B",co,d[arm]["cohorts"][co],p.name)
    p=folder/"gemma-v5-b256.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d.get("schema")=="gemma-v5-b256-sealed-v1" and d.get("status")=="pass" and
                 d.get("qualify_rc")==d.get("run_rc")==0 and d.get("samples_sha256")==PANEL and
                 d.get("raw_sha256")=="f13af707c75a6a29c3f9c539c3c311b11db5411f755999a846a6b5b4111cbe0e",
                 "Unsealed Gemma S Q256")
        c=d["compact"]
        rows=c["rows"]
        validate(c["q"]==c["b"]==256 and c["close"] is False and c["block_share"]==[1,4] and
                 c["profile"]=="dense_stop_joint_verified_eos" and
                 [r["index"] for r in rows]==list(range(90)) and
                 all(r["F"]==r["encoder_F"]+r["decoder_F"] and r["decoder_Q"]==256*r["decoder_F"]
                     and r["encoder_Q"]==256*r["encoder_F"] and type(r["correct"]) is bool for r in rows)
                 and d["score_fixtures"]["native_compare"]["same"]["input"]==90,
                 "Different Gemma S panel, planner, or physical bill")
        for co,part in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            r=c["cohorts"][co]
            validate(all(r[k]==sum(x[k] for x in part) for k in ("correct","F","N","decoder_Q","verify_D"))
                     and isclose(r["macro_TPF"],mean(x["N"]/x["F"] for x in part)),
                     "Gemma S Q256 disagrees with paired per-request bills")
            stats("gemma",256,"S p=1/4",co,r,p.name)
    p=folder/"gemma-v5-b256-l.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        parent=folder/"gemma-v5-b256.json"
        validate(parent.is_file() and d.get("s_sealed_sha256")==sha256(parent.read_bytes()).hexdigest()
                 and d.get("schema")=="gemma-v5-b256-l-sealed-v1" and d.get("status")=="pass"
                 and d.get("run_rc")==d.get("qualify_rc")==0 and d.get("samples_sha256")==PANEL
                 and d.get("raw_sha256")=="0ffae4f8e23a3273039ff00bf29e1ba5a842cdf012dc5ec30fec47c314fbfdf6",
                 "Unsealed Gemma Q256 L or wrong S parent")
        sd=json.loads(parent.read_bytes())
        c=d["compact"]
        rows=c["rows"]
        validate((c["q"],c["b"],c["open_rows"],c["block_share"],c["close"],c["profile"])==
                 (256,256,32,[1,4],False,"dense_stop_joint_verified_eos")
                 and d["s_raw_sha256"]==sd["raw_sha256"]
                 and d["score_fixtures"]["scorer_sha256"]==sd["score_fixtures"]["scorer_sha256"]
                 and [r["index"] for r in rows]==list(range(90))
                 and len(d["s_l_paired"]["per_case"])==90,
                 "Different Q256 L protocol or incomplete pairing")
        for s,r,ab in zip(sd["compact"]["rows"],rows,d["s_l_paired"]["per_case"],strict=True):
            f,g=r["open_F"],r["rebuild_F"]
            ordinary=r["decoder_F"]-f-g
            validate(all(r[k]==s[k] for k in ("index","seed","dataset","task_id","input_sha","origin"))
                     and type(r["correct"]) is bool and ab["index"]==r["index"]
                     and all(ab[a][k]==x[k] for a,x in (("S",s),("L",r))
                             for k in ("correct","N","F","decoder_Q"))
                     and r["ids_equal"]==(r["ids_sha"]==s["ids_sha"]) and
                     (f or all(r[k]==s[k] for k in ("correct","N","F","decoder_Q","ids_sha"))),
                     "Different Q256 L request or incorrect no-open reuse")
            validate(f==len(set(r["opened"]))==len(r["opened"])
                     and g==len(set(r["promoted"]))==len(r["promoted"])
                     and set(r["opened"])==set(r["promoted"])|set(r["discarded"])
                     and not set(r["promoted"]).intersection(r["discarded"]) and ordinary>0
                     and r["F"]==r["encoder_F"]+r["decoder_F"] and r["encoder_Q"]==256*r["encoder_F"]
                     and (r["open_Q"],r["rebuild_Q"],r["decoder_Q"])==(32*f,32*g,256*ordinary+32*(f+g)),
                     "Incorrect Q256 L OPEN/rebuild bill")
        for co,part in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            r=c["cohorts"][co]
            validate(all(r[k]==sum(x[k] for x in part) for k in
                         ("F","N","correct","decoder_Q","decoder_F","encoder_F","open_F","rebuild_F"))
                     and isclose(r["macro_TPF"],mean(x["N"]/x["F"] for x in part))
                     and r["open_F"]>0 and r["rebuild_F"]>0, "Q256 L cohort accounting mismatch")
            stats("gemma",256,"L (tail OPEN)",co,r,p.name)
    for name, drain in (("gemma-q64-sparse-only.json",False),("gemma-q64.json",True)):
        p=folder/name
        if not p.is_file():
            continue
        d=json.loads(p.read_bytes())
        w=d["drain_actual"]
        validate(d["schema"]=="gemma-q64-parent-open32-verified-v1" and
                 (d["model"],d["q"],d["cases"],d["p"])==("gemma",64,90,[1,4]) and
                 d["status"]=="verified" and d["opening_policy"]==(
                     "sparse-plus-eligible-drain" if drain else "sparse-only") and
                 (w["mixed_calls"]>0)==(w["borrowed_Q"]>0)==drain and
                 w["borrowed_Q"]==w["sampled_Q"]+w["refresh_Q"] and min(w.values())>=0 and
                 32*d["paired"]["open_F"]==d["paired"]["OPEN_Q"]>0,
                 "Wrong Q64 drain policy or accounting")
        for co in COHORTS:
            r=d["cohorts"][co]
            check_s("gemma",64,co,r["S"])
            stats("gemma",64,"L (tail OPEN)" if drain else "L sparse steps only",co,r["L"],p.name)
    for q in (32,128):
        p=folder/f"gemma-q{q}.json"
        if not p.is_file():
            continue
        d=json.loads(p.read_bytes())
        validate((d.get("model"),d.get("q"),d.get("p"))==("gemma",q,[1,4]),
                 "Wrong Gemma fixed policy")
        if q==32:
            validate(d["valid"] is True and d["phase"]=="formal90" and
                     d["qualification_repeat_equal"] is True and d["paired"]==d["cohorts"]["all90"]
                     and d["panel_sha256"]==PANEL and d["policy_supports_mixed_drain"] is True
                     and d["opening_policy"]=="sparse-plus-eligible-drain"
                     and all(d["physical_counts"][k]>0 for k in ("open32","mixed","promoted","rebuild"))
                     and all(len(d[k])==64 for k in ("full90_raw_sha256","full90_verify_sha256")),
                     "Unsealed Q32 treatment")
            for co in COHORTS:
                routes=d["costs"][co]
                for k in ("mixed_sparse","mixed_drain"):
                    v=routes[k]
                    validate(0<=v["cases"]<=min(COHORTS[co],v["calls"]) and
                             v["tail_Q"]==v["tail_refresh_Q"]+v["tail_sampled_Q"] and
                             0<=v["tail_Q"]<=v["decoder_Q"]==v["tail_Q"]+v["head_Q"],
                             "Inconsistent Q32 mixed bill")
            routes=d["costs"]["all90"]
            validate(routes["mixed_sparse"]["calls"]+routes["mixed_drain"]["calls"]==
                     d["physical_counts"]["mixed"], "Inconsistent Q32 mixed call count")
        else:
            validate(d["status"]=="verified" and d["schema"]=="gemma-q128-open32-verified-v2" and
                     d["exit_codes"]==dict(worker=0,archive=0) and d["policy"]=="open32+sparse-and-drain"
                     and d["qualification"]["routes"]==["drain","sparse"]
                     and d["reference_sha256"]=="4faf818c84c4366a25b2dcb23fc49a64584685761e04242035e8537837019f45"
                     and d["work"].get("open32_F",0)>0 and d["drain_witnesses"],
                     "Unsealed Q128 treatment")
        for co in COHORTS:
            r=d["cohorts"][co]
            s,l=(dict(r[a],cases=r["cases"]) for a in ("S","L"))
            if q==32:
                for arm in (s,l):
                    arm["pooled_TE"]=arm["pooled_decoder_TE"]
            check_s("gemma",q,co,s)
            stats("gemma",q,"L (tail OPEN)",co,l,p.name)
        for arm in ("S","L"):
            a,b,c=(d["cohorts"][co][arm] for co in COHORTS)
            validate(all(a[k]==b[k]+c[k] for k in ("N","F","decoder_Q")), "Partition totals disagree")
    for model,q,method in {(m,q,a) for m,q,a,_ in table}:
        a,b,c=(table[model,q,method,co] for co in COHORTS)
        validate(a["correct"]==b["correct"]+c["correct"] and
                 isclose(a["macro_TPF"],(b["macro_TPF"]+2*c["macro_TPF"])/3,rel_tol=1e-10),
                 f"cohort mismatch: {model} {q} {method}")
    for p in sorted(folder.glob("llada-clean-q*-pairs.json")):
        d=json.loads(p.read_bytes())
        q=d["q"]
        validate(q in (8,16) and p.name==f"llada-clean-q{q}-pairs.json" and
                 d["schema"]==f"llada-clean-open-q{q}-pairs-v1" and d["p"]==[1,8] and
                 d["model"]=="llada21" and d["samples_sha256"]==PANEL and
                 d["source_sha256"]=="5df4f071e15a581a3182419483892279063bca6d1ae3f697d1cb067fed345586"
                 and set(d["sources"])=={"H0","H4"} and
                 re.fullmatch("[0-9a-f]{64}",d["audit_sha256"]), "Wrong clean-OPEN registration")
        rows=d["rows"]
        validate([r["index"] for r in rows]==list(range(90))
                 and len({r["receipt"] for r in rows})==90
                 and all(re.fullmatch("[0-9a-f]{64}",r["receipt"]) and
                         0<=r["prepay_F"]<=r["prepay_Q"]<=q*r["prepay_F"] for r in rows),
                 "Incomplete clean-OPEN receipts or impossible prepayment")
        for co,rs in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            c=d["cohorts"][co]
            validate(c["prepay_Q"]==sum(r["prepay_Q"] for r in rs)
                     and c["prepay_F"]==sum(r["prepay_F"] for r in rs)
                     and c["exposed"]==sum(r["prepay_F"]>0 for r in rs),
                     "Inconsistent clean-OPEN payments")
            pair=c["paired"]
            validate(pair["C-S"]["candidate"]==pair["C-L"]["candidate"], "Different clean-OPEN cohorts")
            for arm,method,point in (("S","S p=1/8",pair["C-S"]["comparator"]),
                                     ("L","L (tail OPEN)",pair["C-L"]["comparator"]),
                                     ("C","C (refresh then OPEN)",pair["C-L"]["candidate"])):
                raw=[r[arm] for r in rs]
                validate(point["cases"]==len(raw) and all(type(x["correct"]) is bool and
                         x["F"]>0 and 0<=x["N"]<=x["decoder_Q"] for x in raw)
                         and point["correct"]==sum(r["correct"] for r in raw)
                         and all(point[k]==sum(r[k] for r in raw) for k in ("N","F","decoder_Q"))
                         and isclose(point["macro_TPF"],mean(r["N"]/r["F"] for r in raw))
                         and isclose(point["pooled_TE"],point["N"]/point["decoder_Q"]),
                         "Clean-OPEN per-request accounting mismatch")
                if arm=="C":
                    stats("llada21",q,method,co,point,p.name)
                else:
                    old=table.get(("llada21",q,method,co))
                    validate(old and old["correct"]==point["correct"] and
                             isclose(old["macro_TPF"],point["macro_TPF"]) and
                             isclose(old["pooled_decoder_TE"],point["pooled_TE"]),
                             "Changed clean-OPEN parent")
    p=folder/"llada-clean-A-q4.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())
        validate(d["schema"]=="llada-clean-open-A-q4-pairs-v1" and d["frozen_samples"]==PANEL
                 and d["q"]==4 and d["p"]==[1,8] and d["same_card_S"] is False
                 and d["source_sha256"]=="5df4f071e15a581a3182419483892279063bca6d1ae3f697d1cb067fed345586"
                 and set(d["lanes"])=={"A2","A3"} and re.fullmatch("[0-9a-f]{64}",d["final_sha256"])
                 and all(d["lanes"][f"A{i}"]["physical_index"]==i and d["lanes"][f"A{i}"]["cases"]==45
                         for i in (2,3)), "Wrong A800 Q4 panel")
        rows=d["rows"]
        validate(len(rows)==len(panel["samples"])==90 and all(all(r[k]==t[k] for k in
                 ("index","seed","task_id","dataset")) for r,t in zip(rows,panel["samples"])),
                 "A800 Q4 task identity mismatch")
        for co,rs in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            group=d["cohorts"][co]
            pairs=group["paired"]
            validate(pairs["C-L"]["candidate"]==pairs["C-S"]["candidate"] and
                     all(0<=r["prepay_F"]<=r["prepay_Q"]<=4*r["prepay_F"] for r in rs) and
                     all(group[k]==sum(r[k] for r in rs) for k in ("prepay_F","prepay_Q")),
                     "A800 Q4 prepayment or cohort mismatch")
            for arm,point in (("C",pairs["C-L"]["candidate"]),("L",pairs["C-L"]["comparator"]),
                              ("S",pairs["C-S"]["comparator"])):
                raw=[r[arm] for r in rs]
                validate(point["cases"]==len(raw) and all(type(x["correct"]) is bool and x["F"]>0
                         and 0<=x["N"]<=x["decoder_Q"] for x in raw) and
                         all(point[k]==sum(x[k] for x in raw) for k in ("N","F","decoder_Q","correct"))
                         and isclose(point["macro_TPF"],mean(x["N"]/x["F"] for x in raw))
                         and isclose(point["pooled_TE"],point["N"]/point["decoder_Q"]),
                         "A800 Q4 per-request accounting mismatch")
                if arm=="S":
                    check_s("llada21",4,co,point)
                if arm=="C":
                    stats("llada21",4,"C (refresh then OPEN)",co,point,p.name)
    p=folder/"gemma-boundary256-d.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d["schema"]=="gemma-v5-b256-boundary-d-sealed-v1" and d["status"]=="pass"
                 and int(d["qualify_rc"])==int(d["run_rc"])==0 and d["samples_sha256"]==PANEL
                 and d["provenance"]["boundary_only"] and not d["provenance"]["threshold_search"]
                 and d["provenance"]["p"]==[1,4] and d["provenance"]["q"]==256,
                 "Unsealed/wrong boundary D point")
        pair=d["s_d_paired"]["per_case"]
        compact=d["compact"]["rows"]
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())
        validate([r["index"] for r in pair]==list(range(90)) and
                 len(compact)==90 and all(all(r[k]==t[k] for k in ("index","task_id","dataset","seed"))
                 for r,t in zip(compact,panel["samples"])), "Wrong boundary panel")
        for row, receipt in zip(pair,compact):
            validate(all(row["D"][k]==receipt[k] for k in ("correct","N","F","decoder_Q"))
                     and receipt["F"]==receipt["decoder_F"]+receipt["encoder_F"]
                     and receipt["open_Q"]==32*receipt["open_F"]
                     and receipt["rebuild_F"]==receipt["rebuild_Q"]==0,
                     "Changed D receipt or invalid OPEN32 bill")
            if not receipt["opened"]:
                validate(row["S"]==row["D"] and receipt["ids_equal"], "No-boundary fork")
        for co,rs in (("all90",pair),("original30",pair[:30]),("new60",pair[30:])):
            for arm in ("S","D"):
                raw=[r[arm] for r in rs]
                validate(all(r["F"]>0 and r["decoder_Q"]>0 for r in raw),"Invalid bill")
                point={k:sum(r[k] for r in raw) for k in ("correct","N","F","decoder_Q")}
                point.update(cases=len(rs),macro_TPF=mean(r["N"]/r["F"] for r in raw),
                             pooled_TE=point["N"]/point["decoder_Q"])
                if arm=="S":
                    check_s("gemma",256,co,point)
                else:
                    for key,val in point.items():
                        validate(isclose(d["compact"]["cohorts"][co][key],val), "D cohort mismatch")
                    stats("gemma",256,"D (boundary OPEN)",co,point,p.name)
    for q in (64,128):
        p=folder/f"gemma-boundary{q}-d.json"
        if not p.is_file():
            continue
        from experiments.t2t.serving_slots.ordered_p.gemma_next_result import LANES, SCORER, cohort
        d=json.loads(p.read_bytes())
        idx,uuid,control=LANES[q]
        validate(d["schema"]=="gemma-next-boundary-result-v1" and d["samples_sha256"]==PANEL
                 and d["q"]==q and d["p"]==[1,4] and d["lane"]==f"A{idx}" and d["gpu"]==uuid
                 and d["scorer_sha256"]==SCORER and d["controls_sha256"]==control and
                 d["exits"] and all(c=="0" for c in d["exits"]), "Invalid Gemma boundary result")
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())
        rows=d["rows"]
        validate(len(rows)==90 and all(all(r[k]==t[k] for k in ("index","task_id","dataset","seed"))
                 for r,t in zip(rows,panel["samples"])), "Wrong Gemma boundary case set")
        for co,rs in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            group=cohort(rs)
            validate(group==d["cohorts"][co], "Gemma boundary rows/cohort mismatch")
            check_s("gemma",q,co,group["S"])
            stats("gemma",q,"D (boundary OPEN)",co,group["D"],p.name)
    p=folder/"llada-joint-fallback-q64.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        validate(d["protocol"]=="q64-secondary-fallback-v1" and d["samples_sha256"]==PANEL and
                 d["p"]==[1,8] and d["q"]==64 and d["thresholds"]==[.85,.50] and
                 set(d["registration_sha256"])=={"H0","H4"}, "Wrong Q64 fallback experiment")
        rows=d["cases"]
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())
        validate(len(rows)==90 and all(all(r[k]==t[k] for k in ("index","task_id","dataset","seed"))
                 for r,t in zip(rows,panel["samples"])), "Wrong Q64 fallback panel")
        for co,rs,key in (("all90",rows,"full90"),("original30",rows[:30],"original30"),
                          ("new60",rows[30:],"new60")):
            g=d[key]
            validate(g["n"]==len(rs) and
                     g["treated_cases"]==sum(r["first_fork"] is not None for r in rs) and
                     all(g[a+"_only"]==sum(r[a]["correct"] and not r[b]["correct"] for r in rs)
                         for a,b in (("stock","single"),("single","stock"))),
                     "Q64 paired outcomes mismatch")
            for arm in ("stock","single"):
                t=d[key][arm]
                raw=[r[arm] for r in rs]
                validate(all(r["F"]>0 and r["Q"]>0 for r in raw) and
                         all(t[k]==sum(r[k] for r in raw) for k in ("N","F","Q","correct")) and
                         isclose(t["macro_TPF"],mean(r["N"]/r["F"] for r in raw)) and
                         isclose(t["decoder_TE"],t["N"]/t["Q"]), "Q64 accounting mismatch")
                add("llada21",64,"No second fallback" if arm=="single" else "Stock fallback (H)",
                    co,len(rs),t["correct"],t["macro_TPF"],t["decoder_TE"],p.name)
    p=folder/"llada_joint_factor_q64_compact.json"
    if p.is_file():
        d=json.loads(p.read_bytes())
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())["samples"]
        rows=d["cases"]
        validate(d["schema"]=="llada-joint-factor-q64-compact-v1" and d["protocol"]=="q64-writeback-resample-v1"
                 and d["samples_sha256"]==PANEL and d["q"]==64 and d["p"]==[1,8]
                 and (d["m2t"],d["t2t"])==(.85,.50) and d["lane"]=="H4"
                 and d["parent"]["seal"]=="ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3"
                 and d["verified"]["pair_files_match"] and d["verified"]["worker_exit_zero"]
                 and d["exit"]["worker_exit_file"]==0 and d["exit"]["launcher_exit"] is None
                 and d["verified"]["holder_restored"] and len(rows)==d["verified"]["cases"]==90
                 and all(all(r[k]==t[k] for k in ("index","task_id","dataset","seed"))
                         and re.fullmatch("[0-9a-f]{64}",r["pair_sha256"]) for r,t in zip(rows,panel)),
                 "Invalid Q64 writeback intervention or panel")
        for co,rs in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            g=d["cohorts"][co]
            validate(g["cases"]==len(rs) and
                     g["treatment_only"]==sum(r["treatment"]["correct"] and not r["control"]["correct"] for r in rs)
                     and g["control_only"]==sum(r["control"]["correct"] and not r["treatment"]["correct"] for r in rs),
                     "Q64 writeback paired outcomes mismatch")
            for arm in ("control","treatment"):
                a=g[arm]
                raw=[r[arm] for r in rs]
                validate(all(type(r["correct"]) is bool and r["N"]>=0 and 0<r["F"]<=r["Q"]<=64*r["F"] for r in raw)
                         and all(a[k]==sum(r[k] for r in raw) for k in ("correct","N","F","Q"))
                         and isclose(a["macro_TPF"],mean(r["N"]/r["F"] for r in raw))
                         and isclose(a["decoder_TE"],a["N"]/a["Q"]), "Q64 writeback bill mismatch")
            a=g["treatment"]
            add("llada21",64,"Writeback T2T",co,len(rs),a["correct"],a["macro_TPF"],a["decoder_TE"],p.name)
    p=folder/"llada-q32-post-edit-h4-completion.json"
    if p.is_file():
        raw=p.read_bytes()
        validate(sha256(raw).hexdigest()=="0b8e5045f27442f92e841e58fd39757788ac0853812b44326309e787f5994271",
                 "Changed H4 Q32 worker completion receipt")
        d=json.loads(raw)
        validate(len(set(d["files"]))==len(d["files"])==90, "Incomplete H4 Q32 pair manifest")
        for co,n in COHORTS.items():
            g=d["summary"][co]
            for arm,method in (("control","Single writeback (H4)"),("treatment","Single post-edit (H4)")):
                t=g[arm]
                validate(g["cases"]==n and not t["failures"] and 0<t["F"]<=t["Q"]<=32*t["F"]
                         and isclose(t["decoder_TE"],t["N"]/t["Q"]), "H4 Q32 bills mismatch")
                add("llada21",32,method,co,n,t["correct"],t["macro_TPF"],t["decoder_TE"],p.name)
    for offer,lanes in ((4,{"H0","H4","A0","A1","A2","A3"}),(8,{"A0","A1"}),(16,{"A2","A3"})):
        eos=folder/f"llada-paid-eos-q{offer}.json"
        if not eos.is_file():
            continue
        d=json.loads(eos.read_bytes())
        rows=d["rows"]
        panel=json.loads((BASE.parents[2]/"benchmarks/frozen90/manifest.json").read_bytes())["samples"]
        protocol="llada-fixed-q4-paid-eos-frozen90-v1" if offer==4 else "llada-paid-eos-small-q8q16-v1"
        validate(d["protocol"]==protocol and len(rows)==90 and d["samples_sha256"]==PANEL and
                 set(d["receipts"])==lanes and (offer==4 or all(r["offer"]==offer for r in rows)) and
                 all(all(r[k]==t[k] for k in ("index","task_id","dataset","seed"))
                     for r,t in zip(rows,panel)), f"Unsealed Q{offer} paid EOS panel")
        for co,part in (("all90",rows),("original30",rows[:30]),("new60",rows[30:])):
            dirs=[r["paid"]["N"]*r["S"]["F"]-r["S"]["N"]*r["paid"]["F"] for r in part]
            validate(d[co]["cases"] == len(part) and
                     [d[co][k] for k in ("tpf_higher","tpf_tied","tpf_lower")] ==
                     [sum(x>0 for x in dirs), dirs.count(0), sum(x<0 for x in dirs)] and
                     d[co]["same_ids"] == sum(r["S"]["ids_sha256"] == r["paid"]["ids_sha256"]
                                              for r in part), f"Q{offer} paired outcomes mismatch")
            for arm,method in (("S","S (EOS control)"),("paid","Paid EOS")):
                t=d[co][arm]
                rs=[r[arm] for r in part]
                validate(all(0<r["F"]<=r["Q"]<=offer*r["F"] for r in rs) and
                         all(t[k]==sum(r[k] for r in rs) for k in ("N","F","Q","correct")) and
                         isclose(t["macro_TPF"],mean(r["N"]/r["F"] for r in rs)) and
                         isclose(t["decoder_TE"],t["N"]/t["Q"]), f"Q{offer} terminal bill mismatch")
                add("llada21",offer,method,co,len(rs),t["correct"],t["macro_TPF"],t["decoder_TE"],eos.name)
    closing=folder/"gemma-closing-small.json"
    if closing.is_file():
        from tools.gemma_closing_panel import HISTORY, PARTS, Q32_SHA, fold
        packet=json.loads(closing.read_bytes())
        validate(packet["samples_sha256"]==PANEL, "Gemma closing panel changed")
        for pt in packet["points"]:
            q=pt["q"]
            rs=pt["rows"]
            validate(q in (32,64,128) and pt["p"]==[1,4] and
                     pt["sha256"]==(Q32_SHA if q==32 else HISTORY[q][1]) and
                     [r["index"] for r in rs]==list(range(90)), "invalid Gemma closing point")
            for co,ix in PARTS.items():
                observed=fold(rs[ix])
                validate(observed==pt["cohorts"][co], "Gemma closing summary drift")
                for arm,method in (("off","S (EOS control)"),("on","Fused verify")):
                    t=observed[arm]
                    add("gemma",q,method,co,len(rs[ix]),t["correct"],t["macro_TPF"],t["decoder_TE"],closing.name)
    return table


def runs(qs, available):
    """Never join across a missing tier."""
    segment=[]
    for i,q in enumerate(qs):
        if q in available:
            segment.append(i)
        elif segment:
            yield segment
            segment=[]
    if segment:
        yield segment


def chart(table,path, *, focus=False, closing=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    if focus:
        table={k:v for k,v in table.items() if k[2] in BASELINES or k[2]=="S p="+SELECTED[k[0]]}
    if closing:
        table={k:v for k,v in table.items()
               if k[2] in {"S (EOS control)","Paid EOS","Fused verify","IBS capped","Native","Flow W1/W2"}}
    fig=plt.figure(figsize=(16,8.7 if focus or closing else 10.7),layout="constrained")
    grid=fig.add_gridspec(3,6,height_ratios=(1,1,.64 if focus or closing else 1.10))
    axes=[[fig.add_subplot(grid[i,2*j:2*j+2]) for j in range(3)] for i in range(2)]
    for i,(model,qs) in enumerate(Q.items()):
        for ax,(field,title,scale) in zip(axes[i], (("correct","Correct / 90",1),
                ("macro_TPF","Tokens per forward",1),("pooled_decoder_TE","Token efficiency (%)",100))):
            for method,color,marker in zip(SERIES,COLORS,MARKERS):
                pts={q:table[model,q,method,"all90"][field]*scale for q in qs
                     if (model,q,method,"all90") in table}
                selected=method=="S p="+SELECTED[model]
                for xx in runs(qs,pts):
                    xoff = {"D (boundary OPEN)":.028,"L (tail OPEN)":-.028,
                            "IBS nominal":-.04,"Native":-.04,"Flow W1/W2":.04,
                            "S at B":-.085,"D at B":.085,"Stock fallback (H)":-.08,
                            "No second fallback":.08,"Writeback T2T":.15,
                            "Single writeback (H4)":-.15,"Single post-edit (H4)":.15,
                            "S (EOS control)":-.085,"Paid EOS":.085}.get(method,0)
                    ax.plot([x+xoff for x in xx],[pts[qs[x]] for x in xx],
                            color=color,marker=marker,ms=7.5 if method in SERIES[4:] else 4.1,
                            markerfacecolor="none" if method=="IBS nominal" else color,
                            ls="--" if method in BASELINES else "-", lw=2.7 if selected else 1.25,
                            alpha=1 if selected or method in SERIES[4:] else .8)
            ax.set(xticks=range(len(qs)),xticklabels=qs,xlim=(-.27,4.27),xlabel="Fixed regular decoder Q")
            ax.set_title(f"{NAMES[model]}   |   {title}",loc="left",fontsize=10,weight="bold")
            ax.grid(axis="y",alpha=.19)
            ax.spines[["right","top"]].set_visible(False)
        tabax=fig.add_subplot(grid[2,3*i:3*i+3])
        tabax.set_axis_off()
        tabax.set_title(f"{NAMES[model]}: correct / 90   |   TPF   |   TE (%)",loc="left",fontsize=10)
        cells,colors=[],[]
        for method,color in zip(SERIES,COLORS):
            if not any((model,q,method,"all90") in table for q in qs):
                continue
            cell=[method + (" *" if method=="S p="+SELECTED[model] else "")]
            for q in qs:
                r=table.get((model,q,method,"all90"))
                cell.append(f"{r['correct']} | {r['macro_TPF']:.2f} | {100*r['pooled_decoder_TE']:.2f}"
                            if r else "")
            cells.append(cell)
            colors.append(color)
        tab=tabax.table(cellText=cells,colLabels=["Method",*[f"Q{q}" for q in qs]],
                        colWidths=[.21,*[.158]*5],cellLoc="center",bbox=(0,.01,1,.97))
        tab.auto_set_font_size(False)
        tab.set_fontsize(8)
        for (ri,ci),c in tab.get_celld().items():
            c.set_edgecolor("#d9dce0")
            c.set_linewidth(.45)
            if ri==0:
                c.set_facecolor("#eef0f2")
                c.set_text_props(weight="bold")
            elif ci==0:
                c.set_text_props(color=colors[ri-1],weight="bold",ha="left")
    handles=[Line2D([],[],color=c,marker=m,ls="--" if s in BASELINES else "-",
                    markerfacecolor="none" if s=="IBS nominal" else c,label=s)
             for s,c,m in zip(SERIES,COLORS,MARKERS) if any(k[2]==s for k in table)]
    fig.legend(handles=handles,loc="outside lower center",ncol=6,frameon=False,fontsize=9)
    title=("Closing rules with paired controls and fixed-budget references (90 requests per point)" if closing else
           "One fixed policy per model vs. baselines (90 matched requests)" if focus else
           "Fixed budgets on the same 90 requests")
    fig.suptitle(title,fontsize=15,weight="bold")
    fig.savefig(path,dpi=155,bbox_inches="tight")
    plt.close(fig)


def write(table,folder):
    folder.mkdir(exist_ok=True,parents=True)
    rows=sorted(table.values(),key=lambda r:(r["model"],list(COHORTS).index(r["cohort"]),
                                              r["q_offer"],SERIES.index(r["method"])))
    with (folder/"matrix.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    doc=["# Fixed-Q request comparison","",
         "Each reported point uses the same frozen 90 questions. "
         "Each cell is **correct/90 · macro TPF · decoder token efficiency**. "
         "An empty cell is not an estimate or a zero.","","![Fixed budget comparison](matrix.png)","",
         "TPF is the mean of per-request delivered non-special tokens / generation forwards. "
         "Generation encodes, verify, rebuild and OPEN forwards are charged. "
         "Efficiency is total delivered non-special tokens / total selected decoder Q; "
         "encoder Q is excluded. Neither is elapsed time.",""]
    if (folder/"gemma-closing-small.json").is_file():
        doc.extend(["[Closing-only figure with numerical labels and the reference baselines](closing-policy.png). "
                    "LLaDA stops sampling at the known EOS and pays all pending KV; Gemma uses slack "
                    "in the final KV writeback to verify part of the prefix. Each change has its own "
                    "same-device S control. Do not read this as a shared sampling rule or a timing benchmark.",""])
    full_policy=all((model,q,"S p="+SELECTED[model],"all90") in table
                    for model,qs in Q.items() for q in qs)
    if full_policy:
        doc[2:2]=["[Focused chart: the two frozen policies vs. native, IBS and Flow](selected-policy.png). "
                  "Only measured operating points are shown; the native reference has one budget.",""]
    for model,qs in Q.items():
        doc.extend(["## "+NAMES[model],"","| Method | "+" | ".join(f"Q{q}" for q in qs)+" |",
                    "|---|"+"---:|"*len(qs)])
        for name in SERIES:
            fields=[]
            for q in qs:
                r=table.get((model,q,name,"all90"))
                fields.append(f"{r['correct']}/90 · {r['macro_TPF']:.3f} · "
                              f"{100*r['pooled_decoder_TE']:.2f}%" if r else "")
            if any(fields):
                label=f"**{name}**" if name=="S p="+SELECTED[model] else name
                doc.append("| "+label+" | "+" | ".join(fields)+" |")
        doc.append("")
    doc.extend(["S is the no-early-opening four-share ablation at the three small tiers. "
                "Bold S is the single share selected per model. L receives an independent OPEN32 at "
                "the tail; D receives it at a block boundary. OPEN is billed in both F and decoder Q, "
                "so equal regular Q does not imply equal total work.","",
                "S/L/D at B use a separately qualified parent: strong Flow W1 on LLaDA "
                "(MASK .45, T2T .50, post-16), same-device native argmax on Gemma. "
                "On Gemma the native parent still computes all 256 head rows on ordinary steps; "
                "the comparison isolates a separate 32-row early open, including the cost of "
                "rebuilding those rows after a head commit. The Gemma Q256 same-device S is "
                "not numerically identical to the previously archived native control. "
                "LLaDA D labels the existing boundary call; it is not an additional forward. "
                "The separate at-B controls are not evidence that small-budget thresholds extrapolate. "
                "The Gemma `S p=1/4` point at Q256 instead uses the small-tier verified-EOS "
                "sampler with a full head and counts its terminal verification. The matched "
                "`L (tail OPEN)` at Q256 uses this same sampler, charges stand-alone OPEN32 and "
                "post-commit rebuilds, and reuses S only when no early opening occurs. No additional "
                "shares were searched there. At Q512 the `S p=1/4` series uses two whole "
                "block-causal canvases on ordinary calls and verification whenever both fit, "
                "without an OPEN grant. This common top-budget rule is measured once, "
                "not counted as two independent S/L or four prefix-share ablations. "
                "Full-block controls are shown only at their own budgets. Direct 2B is the separately "
                "qualified two-block experiment, not an extrapolation of the small-budget rule. "
                "Gemma Q64 'L sparse steps only' lends spare rows on ordinary sparse steps but "
                "not on dirty-row drain steps. It is a separate diagnostic, not the full L policy. "
                "The nominal 2B IBS point is a one-block saturation control, not a two-block update. "
                "The Gemma W1 and native points coincide. Horizontal marker offsets separate coincident "
                "markers; the printed Q is the actual regular offer.","",
                "[Numeric CSV: full 90, original 30 and new 60](matrix.csv). "
                "[Regeneration script](../../../../../tools/ordered_request_matrix.py)."])
    p=folder/"llada_joint_factor_q64_compact.json"
    if p.is_file():
        g=json.loads(p.read_bytes())["cohorts"]["all90"]
        a,b=g["control"],g["treatment"]
        doc.extend(["",f"Q64 writeback T2T, paired on H4: control → treatment "
                    f"{a['correct']} → {b['correct']}/90, macro TPF {a['macro_TPF']:.3f} → {b['macro_TPF']:.3f}, "
                    f"decoder TE {a['decoder_TE']:.2%} → {b['decoder_TE']:.2%}. Both arms project two full blocks "
                    f"when available. Only the treatment samples resolved dirty rows on a block's first eligible "
                    f"writeback, and any edit incurs new debt. [Same-device receipts]({p.name})."])
    if ("llada21",64,"S p=1/8","all90") in table:
        doc.extend(["","At LLaDA Q64 the highlighted policy uses both physical blocks when eligible "
                    "(MASK .85, T2T .50). It has no separate OPEN and no optional prefix rows. "
                    "Its position on the `S p=1/8` line identifies the policy family, not an "
                    "effect of p. Flow W2 and the earlier Direct 2B are separate measurements."])
        pairs=folder/"llada21-v5-2b-pairs.json"
        if pairs.is_file():
            r=json.loads(pairs.read_bytes())["contrasts"]["flow_w2"]["all90"]
            doc.extend(["",f"On the 90 paired items, only this Q64 policy was correct on "
                        f"{r['correct_wins']}, and only Flow W2 was correct on {r['correct_losses']}. "
                        f"The Q64 policy had higher / equal / lower TPF on "
                        f"{r['TPF_wins']} / {r['TPF_ties']} / {r['TPF_losses']} items. "
                        f"[Paired results and original 30 / new 60 splits]({pairs.name})."])
    fall=folder/"llada-joint-fallback-q64.json"
    if fall.is_file():
        f=json.loads(fall.read_bytes())["full90"]
        s=f["stock"]
        doc.extend(["",f"The same-H800 Q64 fallback control is **{s['correct']}/90, TPF "
                    f"{s['macro_TPF']:.3f}, TE {100*s['decoder_TE']:.2f}%**. Without a second "
                    f"below-threshold fallback, {f['single_only']} questions changed from wrong to "
                    f"right and {f['stock_only']} from right to wrong. {f['treated_cases']}/90 "
                    "requests reached a differing write. Both arms still compute two whole blocks "
                    "and accept all ordinary threshold-passing writes. The A800 point on the S "
                    f"line is not the matched control. [Paired data]({fall.name})."])
    if (folder/"llada-q64-successor-fork-pilot.json").is_file():
        doc.extend(["","[Follow-up: natural successor writes](../llada_successor_fork.md). The "
                    "90-case parent audit and eight new same-device, one-write counterfactual pairs "
                    "are separate from the 90-case score curves. In all eight probes the next "
                    "measured MASK proposal agreed and still passed the original threshold."])
    if (folder/"llada-fixed-parity.json").is_file():
        doc.extend(["","[Follow-up: fixed Q4–64 request parity and terminal KV payments](../paid_eos.md). "
                    "The four-prompt implementation check and five-budget stop replay are not new 90-task points."])
    for q in (4,8,16):
        eos=folder/f"llada-paid-eos-q{q}.json"
        if not eos.is_file():
            continue
        r=json.loads(eos.read_bytes())["all90"]
        boards="six-card" if q==4 else "two-A800"
        doc.extend(["",f"Q{q} paid EOS vs S (EOS control) is a separate {boards} comparison on all 90: "
                    f"{r['triggered']} triggers, {r['same_ids']} identical delivered sequences. "
                    f"The paid arm won / tied / lost on per-task TPF on "
                    f"{r['tpf_higher']} / {r['tpf_tied']} / {r['tpf_lower']} tasks. "
                    f"Do not use the historical H800-only S grid as its matched arm. [Receipts]({eos.name})."])
    for q in (64,128):
        pair=folder/f"gemma-boundary{q}-d.json"
        if pair.is_file():
            d=json.loads(pair.read_bytes())
            g=d["cohorts"]["all90"]
            doc.extend(["",f"Gemma Q{q}: S and D ran on the same {d['lane']} GPU on "
                        f"all 90 tasks. D changes the first ordinary call after a continuing "
                        f"encoder commit to a paid 32-row call and then resumes Q{q}. "
                        f"{g['exposed']}/90 requests crossed a boundary; "
                        f"{g['boundary_calls']} boundary calls. D alone was correct on "
                        f"{g['D_only']}, S alone on {g['S_only']}. "
                        f"[Paired bills and split cohorts]({pair.name})."])
    eq=folder/"gemma-boundary32-equivalence.json"
    if eq.is_file():
        d=json.loads(eq.read_bytes())
        validate(d["valid"] and d["protocol"]=="gemma-q32-p1of4-boundary-only-v1" and
                 d["archive"]["reused_S_cases"]==90 and d["archive"]["new_D90_cases"]==0
                 and d["added_F"]==d["added_decoder_Q"]==0, "Invalid Q32 equivalence receipt")
        s=table["gemma",32,"S p=1/4","all90"]
        doc.extend(["",f"Gemma Q32 boundary-only D replaces the first 32-row ordinary call on the "
                    f"new head. It reuses S: **{s['correct']}/90, TPF {s['macro_TPF']:.3f}, "
                    f"TE {100*s['pooled_decoder_TE']:.2f}%**. All {len(d['gate_cases'])} GPU gate "
                    f"pairs agreed. The original 90 have {d['archive']['boundary_calls']} such "
                    "calls already charged. There is no second independently measured D90 point. "
                    "[Proof and run details](../gemma_boundary32.md)."])
    l_eq=ROOT/"llada_boundary32_receipt.json"
    if l_eq.is_file():
        d=json.loads(l_eq.read_bytes())
        s=table["llada21",32,"S p=1/8","all90"]
        validate(d["new_gpu_requests"]==d["added_decoder_Q"]==d["added_F"]==0 and
                 d["stock_replay"]["correct"]==s["correct"] and isclose(
                     d["macro_TPF_reused"],s["macro_TPF"]), "Different Q32 v5 reuse")
        doc.extend(["",f"LLaDA Q32 at the fixed .85/.50 thresholds likewise has no separate D90 "
                    f"point: replay verified {d['stock_replay']['boundary_F']:,} boundary calls "
                    "already paid by S. This is not the .45 strong W1 measurement. "
                    "[Evidence](../llada_boundary32.md)."])
    if (folder/"gemma-v5-b256-l.json").is_file():
        doc.extend(["","[Q256 fixed-parent OPEN: paired scores, actual work, and provenance]"
                    "(../gemma_q256_open.md)."])
    a4=folder/"llada-clean-A-q4.json"
    if a4.is_file():
        d=json.loads(a4.read_bytes())
        pair=d["cohorts"]["all90"]["paired"]["C-L"]
        l=pair["comparator"]
        doc.extend(["",f"The LLaDA Q4 C point uses two A800 shards. Its **same-card L comparator** "
                    f"scored {l['correct']}/90, macro TPF {l['macro_TPF']:.3f}, decoder TE "
                    f"{100*l['pooled_TE']:.2f}%. C alone was correct on {pair['correct_wins']} tasks, "
                    f"L alone on {pair['correct_losses']}. The plotted L and S curves are the original "
                    f"H800 series, not re-labelled A800 results. [Paired data]({a4.name})."])
    for p in sorted(folder.glob("llada-clean-q*-pairs.json")):
        d=json.loads(p.read_bytes())
        c=d["cohorts"]["all90"]
        pair=c["paired"]["C-L"]
        doc.extend(["",f"LLaDA Q{d['q']} C pays outstanding head KV after the same tail signal, "
                    f"then decodes on the independent OPEN32. {c['exposed']}/90 requests triggered "
                    f"the change ({c['prepay_F']:,} extra writeback calls, {c['prepay_Q']:,} rows, "
                    f"all charged). Relative to L, only C is correct on {pair['correct_wins']} "
                    f"and only L on {pair['correct_losses']}. "
                    f"[Matched C/L/S and both cohorts]({p.name})."])
    native_compare=folder/"gemma-q256-native-receipt-comparison.json"
    if native_compare.exists():
        d=json.loads(native_compare.read_bytes())
        n=d["cases"]
        match=d["matches"]
        validate(n==90 and all(match[k]==n for k in ("input","task","seed")),
                 "Mismatched native-reference cohorts")
        doc.extend(["",f"The archived H800 native reference and the A800 Q256 no-open parent "
                    f"agree on all {n} task IDs, inputs and seeds. Output token IDs agree on "
                    f"{match['ids']}/{n}; {len(d['score_changes'])} scores change. "
                    "This is a comparison across executions, not an estimate of the effect of "
                    "early opening or proof of a hardware cause. "
                    f"[Compact receipt comparison]({native_compare.name})."])
    cost=folder/"open-cost-diagnostic.json"
    if cost.is_file():
        doc.extend(["","### What do the extra calls cost?","",
                    "The last two columns are accounting diagnostics, not measured algorithms. "
                    "They remove specific calls from **each request's** measured denominator, "
                    "keeping its exact output and all other calls unchanged. They cannot tell "
                    "what quality or speed an implementation without those calls would achieve.","",
                    "| Contrast (90 tasks) | S TPF | L TPF | L, waive early OPEN | L, waive all OPEN and rebuild |",
                    "|---|---:|---:|---:|---:|"])
        for key,cohorts in json.loads(cost.read_bytes())["contrasts"].items():
            r=cohorts["all90"]
            model,q,method=(("gemma",256,"L at B") if key=="gemma_Q256_native" else
                            ("llada21",32,"L at B") if key=="llada21_Q32_strong" else
                            (key.split("_Q")[0],int(key.split("_Q")[1]),"L (tail OPEN)"))
            l=r["L"]
            s_method="S at B" if method=="L at B" else "S p="+SELECTED[model]
            validate(all(isclose(table[model,q,arm,"all90"]["macro_TPF"],value,rel_tol=1e-12)
                         for arm,value in ((method,l["measured"]["macro_TPF"]),(s_method,r["S_macro_TPF"]))),
                     f"cost replay changed: {key}")
            doc.append(f"| {NAMES[model]} Q{q} ({'strong W1' if key.endswith('strong') else s_method}) "
                       f"| {r['S_macro_TPF']:.3f} | {l['measured']['macro_TPF']:.3f} "
                       f"| {l['free_early']['macro_TPF']:.3f} | {l['free_all_open_and_rebuild']['macro_TPF']:.3f} |")
        doc.extend(["","[Counts and original 30 / new 60 breakdown](open-cost-diagnostic.json)."])
    (folder/"README.md").write_text("\n".join(doc)+"\n",encoding="utf-8")
    chart(table,folder/"matrix.png")
    if (folder/"gemma-closing-small.json").is_file():
        chart(table,folder/"closing-policy.png",closing=True)
    if full_policy:
        chart(table,folder/"selected-policy.png",focus=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=ROOT/"paired_results")
    a=p.parse_args()
    write(collect(a.folder),a.folder)
