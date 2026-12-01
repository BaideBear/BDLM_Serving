"""Compare the frozen large Gemma offers to their measured references (no inference)."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from tools.gemma_q128_tpf_gap import check, decompose
from tools.paired_fixed_endpoints import load


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results"
H4 = Path("results/ordered-mask-right-prefix-1130-v1/gemma-combined-h4-v1/H4")
BILLS = ("N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inputs(base):
    from transformers import AutoProcessor
    import torch
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    check(torch.cuda.device_count() == 0, "hide CUDA for this tokenizer-only archive audit")
    tasks = frozen90.load_tasks(base / "runtime/t2t-native-1125/prefix90/samples.json")
    proc = AutoProcessor.from_pretrained(base / "models/diffusiongemma-cd40195", local_files_only=True)
    result = []
    for t in tasks:
        x = proc.apply_chat_template([dict(role="user", content=t["prompt"])], tokenize=True,
                                     add_generation_prompt=True, return_dict=True, return_tensors="pt")
        result.append(dict(index=t["index"], task_id=t["task_id"], dataset=t["dataset"], seed=t["seed"],
                           input_sha256=input_digest(x), prefill_rows=x["input_ids"].shape[1],
                           prompt_ids_sha256=digest(x["input_ids"][0].tolist())))
    return result


def check_pair(a, b, ident, *, allow_length_only=False):
    for k in ("index", "task_id", "dataset", "seed"):
        check(a[k] == b[k] == ident[k], f"wrong {k} at index {ident['index']}")
    check(a["input_sha256"] == ident["input_sha256"], f"fixed processor input differs at {ident['index']}")
    check(b["prefill_rows"] == ident["prefill_rows"], "original prompt length differs from fixed input")
    if b["prompt_ids_sha256"] is None:
        check(allow_length_only, "original prompt IDs were not retained")
    else:
        check(b["prompt_ids_sha256"] == ident["prompt_ids_sha256"], "reference token IDs differ")
    for r in (a,b):
        check(r["N"] >= 0 and 0 < r["decoder_F"] <= r["decoder_Q"] and r["encoder_F"] >= 0 and
              r["F"] == r["decoder_F"] + r["encoder_F"] and r["encoder_Q"] == 256*r["encoder_F"] and
              r["correct"] in (True, False), "broken accounting")
    check(a["output_ids_sha256"] == digest(a["output_ids"]), "broken fixed output ID digest")


def group(pairs):
    if not pairs:
        return dict(n=0)
    parts = [decompose(a,b) for a,b in pairs]
    deltas = [p["total"] for p in parts]
    def arm(i):
        rows = [pair[i] for pair in pairs]
        s = {k: sum(r[k] for r in rows) for k in (*BILLS,"correct")}
        return dict(**s, macro_TPF=mean(r["N"]/r["F"] for r in rows),
                    pooled_TE=s["N"]/s["decoder_Q"])
    return dict(n=len(pairs), fixed=arm(0), reference=arm(1),
                only_fixed=sum(bool(a["correct"]) and not b["correct"] for a,b in pairs),
                only_reference=sum(bool(b["correct"]) and not a["correct"] for a,b in pairs),
                TPF_up=sum(x>0 for x in deltas), TPF_down=sum(x<0 for x in deltas),
                TPF_tied=deltas.count(0), median_delta_TPF=float(median(deltas)),
                macro_delta={k:float(mean(p[k] for p in parts)) for k in parts[0]})


def characterize(pairs):
    check(len(pairs)==90 and all(a["index"]==b["index"]==i for i,(a,b) in enumerate(pairs)), "not frozen90")
    order = sorted(pairs, key=lambda ab:(-ab[1]["N"], ab[1]["index"]))
    deficit = lambda items: sum(max(0, Fraction(b["N"],b["F"])-Fraction(a["N"],a["F"])) for a,b in items)
    negative = deficit(order)
    cohorts = dict(all90=pairs, original30=pairs[:30], new60=pairs[30:],
                   longest_reference_23=order[:23], remaining_67=order[23:])
    if all(b.get("output_ids_sha256") for _,b in pairs):
        exact = [(a,b) for a,b in pairs if a["output_ids_sha256"] == b["output_ids_sha256"]]
        check(all(a["N"] == b["N"] and a["correct"] == b["correct"] for a,b in exact),
              "identical delivered IDs but different length or grade")
        cohorts["identical_output_ids"] = exact
    return dict(cohorts={k:group(v) for k,v in cohorts.items()},
                longest_reference_23_min_N=order[22][1]["N"],
                longest_23_share_of_negative_delta=float(deficit(order[:23])/negative) if negative else None)


def run(base):
    from tools.gemma_dense_ref_rows import native_flow_rows
    from tools.gemma_ibs512_ref_rows import ibs512_rows

    identities = inputs(base)
    refs = native_flow_rows(base, ROOT)
    refs["ibs_C512"] = ibs512_rows(base, ROOT)
    out, seals = {}, {}
    for q, names in ((256, ("native",)), (512, ("flow_W2","ibs_C512"))):
        stamp = sha256((RESULTS / f"gemma-q{q}-complete.json").read_bytes()).hexdigest()
        end, fixed = load(base / H4 / f"run-q{q}.v1", stamp)
        check(end["q"]==q and end["version"]["request_sha256"] ==
              "79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655", "not the fixed v1 request")
        seals[str(q)] = stamp
        for name in names:
            check(len(refs[name])==len(identities)==90, "incomplete reference panel")
            pairs = list(zip(fixed, refs[name]))
            for (a,b), ident in zip(pairs, identities):
                check_pair(a,b,ident,allow_length_only=True)
            out[f"Q{q}_vs_{name}"] = dict(characterize(pairs),
                reference_prompt_ids_verified=sum(b["prompt_ids_sha256"] is not None for _,b in pairs),
                task_seed_prefill_length_verified=len(pairs))
    return dict(schema="gemma-fixed-v1-dense-reference-pairs-v1", release_sha256=seals,
                reference_rows_sha256={k:digest(v) for k,v in refs.items()}, input_bindings_sha256=digest(identities),
                direction="fixed minus reference; matched task, seed and prefill length; reference prompt IDs checked only when recorded; no common physical board assumed",
                comparisons=out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cluster_base", type=Path)
    print(json.dumps(run(cli.parse_args().cluster_base), indent=2, allow_nan=False, sort_keys=True))
