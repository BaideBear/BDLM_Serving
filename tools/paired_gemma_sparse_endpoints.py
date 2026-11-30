"""Reduce sealed Gemma fixed-endpoint receipts on n164 without importing CUDA."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .paired_fixed_endpoints import compare, load, require
else:
    from paired_fixed_endpoints import compare, load, require


RESULTS = Path("/data1/project_data/gx-erqw-20261123/results")
SMALL = RESULTS/"gemma-combined-sparse-h0.0ERJQb17"
Q128 = RESULTS/"gemma-combined-sparse-h0.q128.oWm7WLQl"
H4_STAGE = RESULTS/"ordered-mask-right-prefix-1130-v1/gemma-combined-h4-v1"
H4 = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
SHA = {
    32: "e160cb4a6765e81d8ec650ff047e164085e60c47196f5258f1f9ec717e509141",
    64: "559a54165b5ee36b50f4bd59eec55f466a3dc0d5d2b5a515302130c4f33cf39c",
    128: "f990db7f405a32844714117caba59494c9a8d447fd140869fbd8edab9f4a6f11",
    256: "95ee9e670b6fed803e6b0024a7550cdc0b6bd5746182364dd755490f2b769129",
}
H4_REPEAT = "39e52b84bcfce497b7a4efbb25e345184f4d54eb72b38df9efaeb73ca3a932a6"
REQUEST = "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655"
REG = {
    SMALL: "ce8b9c5aacc21395518153b071c229d59eafa3df1351e4a6e567fd490a81ee00",
    Q128: "e54b33988c2c3632281a949a4f60aeb2802f59a9ba10b6988f8b5d25644ee1e0",
}
SLOTS = Path("experiments/t2t/serving_slots")
ENTRY = SLOTS/"ordered_p/gemma_combined_request.py"
CHECKPOINT = Path("benchmarks/checkpoints/diffusiongemma.json")
BEHAVIOR = [ENTRY, *(SLOTS/f"gemma_{name}.py" for name in (
    "budget_family", "fixed_dual", "fullstop", "quote", "strict_project", "strict_request",
    "strict_rows", "strict_sampler", "unified", "verified_eos", "wave_kv", "unified_audit",
    "strict_eval")),
    SLOTS/"ordered_p/gemma_stock_open_parent_experts.py",
    SLOTS/"mask_pair_gemma.py", Path("bdlm_serving/evaluation/scoring.py"),
    *(Path(f"bdlm_serving/methods/t2t/{name}.py") for name in
      ("active_coverage", "budget_family", "unified_rows"))]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def canonical_h0(row, identity, q):
    require(row["index"] == identity["index"] and all(k not in row or row[k] == identity[k]
            for k in ("dataset", "task_id", "seed", "input_sha256")), "H0 case identity")
    require(row.get("q", q) == q and type(row["correct"]) is bool and row["N"] >= 0
            and row["F"] == row["decoder_F"] + row["encoder_F"]
            and 0 < row["decoder_F"] <= row["decoder_Q"] <= q*row["decoder_F"]
            and len(row["output_sha256"]) == 64, "H0 case bill/hash")
    return dict(row, dataset=identity["dataset"], input_sha256=identity["input_sha256"],
                output_ids_sha256=row["output_sha256"])


def cohorts(left, right):
    require(len(left) == len(right) == 90, "not 90 sealed cases on both sides")
    pairs = list(zip(left, right))
    require([a["index"] for a, _ in pairs] == list(range(90)), "not 90 ordered frozen cases")
    out = {}
    for label, group in (("all90", pairs), ("original30", pairs[:30]), ("new60", pairs[30:])):
        c = compare(group)
        c["upper_minus_lower"] = {k: c["upper_totals"][k]-c["lower_totals"][k]
                                  for k in c["lower_totals"]}
        c["macro_TPF"] = [mean(pair[j]["N"]/pair[j]["F"] for pair in group) for j in (0, 1)]
        out[label] = c
    return out


def behavior(stages):
    paths = [*BEHAVIOR, CHECKPOINT]
    hashes = {str(p): sha(stages[0]/"source"/p) for p in paths}
    require(hashes[str(ENTRY)] == REQUEST, "not the sealed combined candidate")
    for root in stages:
        manifest = {str(Path(name)): digest for digest, name in (line.split(maxsplit=1)
                    for line in (root/"source.sha256").read_text().splitlines())}
        require(all(sha(root/"source"/p) == hashes[str(p)]
                    and manifest.get(str(p), hashes[str(p)]) == hashes[str(p)] for p in paths),
                f"candidate behavior / checkpoint differs at {root}")
    return sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def h4_published(reg):
    primary, repeat = [H4_STAGE/"H4"/p for p in ("run-q256.v1", "run-q256")]
    end, rows = load(primary, SHA[256])
    check, again = load(repeat, H4_REPEAT)
    require(end["q"] == check["q"] == 256, "not Q256 completions")
    evidence = {}
    for lane, seal in ((primary, end), (repeat, check)):
        ver = seal["version"]
        stack = ver["stack"]
        restored = read(lane/"holder-restore-independent.json")
        before, = read(lane/"holder-before.json")
        require(restored["gpu"] == before["gpu"] == 4
                and restored["uuid"] == before["instance"]["gpu_uuid"] == before["gpu_status"]["uuid"] == H4
                and restored["only_holder_compute"] and (lane/"exit").read_text().strip() == "0",
                "not a successful physical H4 run")
        require(ver["request_sha256"] == REQUEST and ver["samples_sha256"] == stack["samples_sha"] == reg["samples"]
                and stack["scorer"] == reg["scorer"] and stack["model"] ==
                str(RESULTS.parent/"models/diffusiongemma-cd40195") and stack["model_ok"]
                and (stack["torch"], stack["transformers"], stack["math_verify"]) ==
                ("2.9.0+cu128", "5.12.0", "0.8.0"), "H4 runtime or identity differs")
        require(sha256(b"".join(bytes.fromhex(x) for x in seal["cases"])).hexdigest() ==
                seal["chain_sha256"], "wrong H4 case chain")
        evidence[str(lane)] = dict(completion_sha256=sha(lane/"complete.json"),
                                   harness_sha256=ver["harness_sha256"],
                                   archived_gpu_proof_sha256=sha(lane/"holder-restore-independent.json"))
    require(check["version"]["harness_sha256"] ==
            sha(H4_STAGE/"source"/SLOTS/"ordered_p/gemma_combined_h.py"), "H4 replay harness changed")
    # The older published harness is corroborated by the sealed witness repeat.
    require(all(a == {k: v for k, v in b.items() if k != "witnesses"}
                and "witnesses" in b for a, b in zip(rows, again)),
            "published and source-verifiable H4 candidate measurements differ")
    for row in rows:
        require(row["decoder_Q"] == 256*row["decoder_F"] and row["encoder_Q"] == 256*row["encoder_F"]
                and row["output_ids_sha256"] == sha256(json.dumps(
                    row["output_ids"], separators=(",", ":")).encode()).hexdigest(), "bad H4 physical bill/output digest")
    return rows, evidence


def run():
    from gemma_combined_sparse_receipt import GPU, standalone_q128, tier

    regs = {}
    for root, pin in REG.items():
        file = root/"H0/registration.json"
        require(sha(file) == pin, "wrong H0 registration")
        regs[root] = read(file)
        r = regs[root]
        require(r["gpu"] == GPU and r["p"] == [1, 4] and r["cap"] == 2048
                and r["sources"] == sha(root/"source.sha256"), "wrong H0 candidate registration")
    s, t = regs[SMALL], regs[Q128]
    require(all(s[k] == t[k] for k in ("cases", "samples", "checkpoint", "scorer"))
            and s["combined_sha"] == t["combined_sha256"] == REQUEST
            and s["checkpoint"] == sha(SMALL/"source"/CHECKPOINT)
            and not t["opens"] and t["fixed"], "H0 input/candidate pairing mismatch")
    request_stack = behavior((SMALL, Q128))
    rows, sources = {}, {}
    for q in (32, 64, 128):
        root = Q128 if q == 128 else SMALL
        lane = root/"H0"/f"Q{q}"
        report = standalone_q128(root) if q == 128 else tier(lane, q, regs[root])
        require(report["state"] == "formal_complete" and report["complete_sha256"] == SHA[q],
                f"not the published H0 Q{q} completion")
        require(report["exits"] == {"worker": 0, "launcher": 0} if q == 128 else report["pairs"] == 90,
                f"incomplete Q{q}")
        rows[q] = [canonical_h0(read(lane/f"{i:02d}.json"), ident, q)
                   for i, ident in enumerate(regs[root]["cases"])]
        sources[str(q)] = dict(path=str(lane), completion_sha256=SHA[q], registration_sha256=REG[root],
                               source_manifest_sha256=regs[root]["sources"], gpu=GPU)
    pairs = {f"{lo}:{hi}": dict(physical_cards=["H0", "H0"], same_physical_card=True,
                                cohorts=cohorts(rows[lo], rows[hi])) for lo, hi in ((32, 64), (64, 128))}
    try:
        require(behavior((SMALL, Q128, H4_STAGE)) == request_stack, "candidate source mismatch across cards")
        upper, evidence = h4_published(t)
        cross = dict(state="verified_cross_card", physical_cards=["H0", "H4"], same_physical_card=False,
                     cohorts=cohorts(rows[128], upper), h4_gpu=H4, h4_evidence=evidence)
    except (ValueError, KeyError, OSError) as exc:
        cross = dict(state="excluded", reason=str(exc))
    return dict(schema="gemma-sparse-fixed-adjacent-v1", analysis_only=True,
                definition="TPF compares exact per-request N/F; F includes generation encoders, not prompt prefill",
                reducer_sha256=sha(Path(__file__)),
                pair_helper_sha256=sha(Path(__file__).with_name("paired_fixed_endpoints.py")),
                samples_sha256=t["samples"], scorer_sha256=t["scorer"], candidate_request_sha256=REQUEST,
                candidate_behavior_and_checkpoint_sha256=request_stack, h0_sources=sources,
                same_H0=pairs, cross_card={"128:256": cross})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, allow_nan=False))
