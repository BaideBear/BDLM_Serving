"""Read-only CPU comparison of two independently measured H0 Q128 endpoints."""
import argparse
from collections import Counter
from hashlib import sha1, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from statistics import mean

if __package__:
    from .gemma_combined_sparse_receipt import GPU, read, sha, standalone_q128
else:
    from gemma_combined_sparse_receipt import GPU, read, sha, standalone_q128

ROOT = Path("/data1/project_data/gx-erqw-20261123")
RUNTIME = ROOT / "runtime/t2t-native-1125"
DATA = RUNTIME / "prefix90"
HIST = RUNTIME / "private-optimus-cap90-v1"
IBS = HIST / "gemma-optimus-cap90-v1"
CAND = ROOT / "results/gemma-combined-sparse-h0.q128.oWm7WLQl"
WEIGHTS = ROOT / "models/diffusiongemma-cd40195"
POLICY, Q, B, CAP = "ibs_cap_128", 128, 256, 2048
KEYS = ("N", "F", "decoder_Q")
SCORER = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
PINS = {
    HIST/"launch_prefix90_cap.py": "10519d60fc41b6180c3916b3d157db7ea6b94ad5bf525c384a15d33d0462337e",
    HIST/"optimus_cap_handoff.py": "1f4149aa25834000ae9fbffb3076762cbaf504236dde2805ba3e8a4a6bcce3ea",
    HIST/"diffusiongemma_optimus.py": "a09d04477361cb2a260dac85ce2195c0bfee9218306b7cfb96d7ddf4f1dba9af",
    HIST/(IBS.name+".log"): "b05d477cf7c15622ba241f8c84a2bdca8baa368e5b26e811a7a884fe39b4eb0b",
    HIST/"queue-after-deps.log": "ca860e85b94bf3644d2ba14d10c376672220ca69dd5eb914e9e5d0a6a474104a",
    IBS/"run.json": "8675ed5de76a4b24e70dac0213a1e275840f4fa3bee7a8e2fa16d5845b187b9a",
    IBS/"qualified-logits.json": "228fc69735c909e25c9cab283764b7765db4ac975c718ccb2f980484f5b2ac47",
    IBS/f"complete-{POLICY}.json": "a09e2c6331e88da8ce5bc00b0c3d6fc9cf154f01f986665d0a11bca10eb562ca",
    DATA/"samples.json": "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed",
    DATA/"fixed-family-reference-case-ledger-v1.json": "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce",
    CAND/"source.sha256": "8afddb07a53906f8006575703ebf4343e400975d73fd7571a784df3a4a7e5c8a",
    CAND/"H0/registration.json": "e54b33988c2c3632281a949a4f60aeb2802f59a9ba10b6988f8b5d25644ee1e0",
    CAND/"H0/Q128/complete.json": "f990db7f405a32844714117caba59494c9a8d447fd140869fbd8edab9f4a6f11",
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def historical_log(text, queue):
    before, marker, after = text.rpartition("\n[\n")
    need(marker and f"Verified 8 policies, 90 cases each: {IBS}" in queue, "missing supervisor completion")
    restored, = json.loads("[\n" + after)
    released, = json.JSONDecoder().raw_decode(before[before.index("[\n"):])[0]
    need((released["gpu"], released["result"]) == (0, "stopped") and "fully on GPU" in before
         and restored["running"] and restored["gpu"] == restored["gpu_status"]["index"] == 0
         and restored["gpu_status"]["uuid"] == restored["instance"]["gpu_uuid"] == GPU,
         "historical GPU0 handoff evidence")
    return [(task, int(n), int(f), int(q)) for task, n, f, q in re.findall(
        rf"^{POLICY} (\S+) N=(\d+) F=(\d+) Q=(\d+)$", before, re.MULTILINE)]


def ibs_bill(row, prompt_len, eos, special):
    from bdlm_serving.runtime.optimus_limits import validate_trace

    need(validate_trace(row, block=B) == Q, "not a fixed 128 cap")
    trace, seq = row["trace"], row["output_ids"]
    hits = [i for i, t in enumerate(seq) if t in eos]
    need(0 < len(seq) <= CAP and (hits == [len(seq)-1] if hits else len(seq) == CAP)
         and row["eos"] is bool(hits) and row["truncated"] is (not hits), "invalid first EOS / cap")
    block, tick, ready, paid, dirty = 0, 0, 0, set(), set()
    expected = [["encoder", prompt_len]]
    binds = removed = 0
    blocks = (len(seq) + B - 1)//B
    for s in trace:
        width, proposal = s["q"], s["proposed_q"]
        picked, admitted = set(s["positions"]), set(s["admitted"])
        start = block * B
        need(s["step"] == tick and s["block"] == block < blocks
             and 0 < width == min(proposal, Q) <= Q and proposal <= B-ready
             and all(start+ready <= i < start+B for i in picked)
             and not s["cross"] and dirty <= picked and not (paid & admitted), "actual capped plan / payment")
        need(all(s["ready"] != B or start+j in paid for j in range(B))
             and s["ready"] >= ready, "retired before replay")
        binds += proposal > Q
        removed += proposal - width
        expected.append(["decoder", width])
        dirty = admitted
        paid |= admitted
        ready = s["ready"]
        tick += 1
        if ready == B:
            need(not dirty, "dirty rows at retirement")
            block, tick, ready, paid = block+1, 0, 0, set()
            if block < blocks:
                expected.append(["encoder", B])
    n = sum(t not in special for t in seq)
    dq, eq = sum(s["q"] for s in trace), B*(blocks-1)
    need(block == blocks and expected == row["events"] and n == row["output_tokens"]
         and row["tpf"] == n/(len(expected)-1) and row["token_efficiency"] == n/(dq+eq),
         "physical forward bill")
    return dict(N=n, F=len(expected)-1, decoder_Q=dq, decoder_F=len(trace), encoder_F=blocks-1,
                encoder_Q=eq, eos=bool(hits), binding_calls=binds, removed_proposed_rows=removed,
                max_decoder_Q=max(s["q"] for s in trace), max_proposed_Q=max(s["proposed_q"] for s in trace))


def summary(pairs):
    def metrics(rows):
        totals = {k: sum(r[k] for r in rows) for k in (*KEYS, "correct", "decoder_F", "encoder_F", "encoder_Q", "eos")}
        return dict(totals, cap=len(rows)-totals["eos"], macro_TPF=mean(r["N"]/r["F"] for r in rows),
                    pooled_decoder_TE=totals["N"]/totals["decoder_Q"])
    candidate, ibs = (metrics([p[arm] for p in pairs]) for arm in ("candidate", "ibs"))
    counts = Counter(p["quality"] for p in pairs)
    return dict(cases=len(pairs), candidate=candidate, ibs=ibs,
                candidate_minus_ibs={k: candidate[k]-ibs[k] for k in (*KEYS, "correct", "macro_TPF", "pooled_decoder_TE")},
                quality={k: counts[k] for k in ("gain", "loss", "both_correct", "both_incorrect")},
                gain_indices=[p["index"] for p in pairs if p["quality"] == "gain"],
                loss_indices=[p["index"] for p in pairs if p["quality"] == "loss"],
                hard_cap=dict(binding_cases=sum(p["ibs"]["binding_calls"] > 0 for p in pairs),
                   binding_calls=sum(p["ibs"]["binding_calls"] for p in pairs),
                   removed_proposed_rows=sum(p["ibs"]["removed_proposed_rows"] for p in pairs),
                   max_decoder_Q=max(p["ibs"]["max_decoder_Q"] for p in pairs),
                   max_proposed_Q=max(p["ibs"]["max_proposed_Q"] for p in pairs)))


def run():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only comparison")
    import torch
    import transformers
    from transformers import AutoProcessor
    from bdlm_serving.evaluation import frozen90, scoring
    from bdlm_serving.evaluation.frozen import ROOT as CODE
    from bdlm_serving.runtime import optimus_limits
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    need(torch.cuda.device_count() == 0 and transformers.__version__ == "5.12.0"
         and str(torch.__version__) == "2.9.0+cu128" and version("math-verify") == "0.8.0", "runtime drift")
    for path, pin in PINS.items():
        need(sha(path) == pin, f"provenance drift: {path}")
    need(sha(Path(scoring.__file__)) == SCORER and sha(Path(optimus_limits.__file__)) ==
         "842f078e06b5f79b336165b060d1212e947e01182e167379a1d1dbb9f62b5376", "validator/scorer bytes")
    log = historical_log((HIST/(IBS.name+".log")).read_text(), (HIST/"queue-after-deps.log").read_text())
    status = standalone_q128(CAND)
    reg, meta = read(CAND/"H0/registration.json"), read(IBS/"run.json")
    m = CODE/"benchmarks/checkpoints/diffusiongemma.json"
    ck_meta = {}
    for e in read(m):
        if e["name"].endswith(".safetensors"):
            continue
        raw = (WEIGHTS/e["name"]).read_bytes()
        need(len(raw) == e["bytes"] and (sha256(raw).hexdigest() == e["sha256"] if "sha256" in e else
             sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == e["git_blob_sha1"]), "checkpoint asset drift")
        ck_meta[e["name"]] = sha256(raw).hexdigest()
    ledger = read(DATA/"fixed-family-reference-case-ledger-v1.json")
    need(status["state"] == "formal_complete" and status["exits"] == dict(worker=0, launcher=0)
         and status["measured_cases"] == len(log) == 90 and sha(m) == reg["checkpoint"]
         and reg["samples"] == ledger["samples"] == meta["samples_sha256"] == PINS[DATA/"samples.json"]
         and reg["scorer"] == ledger["scorer"] == SCORER and meta["revision"] == "cd40195554d3cfcb56f34b9adfb66efc790ed5b6"
         and meta["hard_q_cap"] is True and [Q] in meta["capped_plans"] and POLICY in meta["policies"]
         and (meta["suite"], meta["seed_offset"], meta["batch_size"], meta["cap"], meta["canvas"]) == ("frozen90", 0, 1, CAP, B)
         and meta["cap_clock"] == "all_decoder_forwards_request_local" and meta["cap_excludes"] == "encoder"
         and (meta["attention"], meta["experts"], meta["dtype"]) == ("sdpa", "grouped_mm", "bfloat16")
         and read(IBS/f"complete-{POLICY}.json") == dict(policy=POLICY, requests=90), "endpoint registration")
    proc = AutoProcessor.from_pretrained(WEIGHTS, local_files_only=True)
    cfg = read(WEIGHTS/"generation_config.json")
    eos = set(cfg["eos_token_id"])
    special = eos | set(proc.tokenizer.all_special_ids) | {cfg["pad_token_id"]}
    tasks = frozen90.load_tasks(DATA/"samples.json")
    pairs = []
    for i, (task, score_was, logline) in enumerate(zip(
            tasks, ledger["arms"]["gemma:"+POLICY]["items"], log, strict=True)):
        ident = frozen90.register(task)
        p, c = IBS/f"{i:02d}-{POLICY}.json", CAND/f"H0/Q128/{i:02d}.json"
        old, candidate = read(p), read(c)
        item = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}],
               tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        input_hash = input_digest(item)
        need(dict(ident, input_sha256=input_hash) == reg["cases"][i] and candidate["input_sha256"] == input_hash
             and all(old[k] == score_was[k] == ident[k] for k in ("index", "task_id", "seed", "dataset"))
             and (old["model"], old["policy"], old["status"]) == ("gemma", POLICY, "success"),
             f"endpoint input/identity mismatch: {i}")
        bill = ibs_bill(old, item["input_ids"].shape[1], eos, special)
        text = proc.tokenizer.decode(old["output_ids"], skip_special_tokens=True)
        bill["correct"] = bool(scoring.score(text, task)["correct"])
        need(text == old["output_text"] and (bill["N"], bill["F"], bill["correct"], bill["decoder_Q"]+bill["encoder_Q"])
             == (score_was["N"], score_was["F"], score_was["correct"], score_was["Q"])
             and logline == (task["task_id"], bill["N"], bill["F"], score_was["Q"]), f"score/physical bill drift: {i}")
        live = {k: candidate[k] for k in (*KEYS, "correct", "decoder_F", "encoder_F", "encoder_Q")}
        live["eos"] = candidate["eos"] is not None
        a, b = live["correct"], bill["correct"]
        quality = ("both_correct" if b else "gain") if a else ("loss" if b else "both_incorrect")
        pairs.append(dict(index=i, dataset=task["dataset"], task_id=task["task_id"], seed=task["seed"],
             input_sha256=input_hash, candidate=live, ibs=bill,
             candidate_minus_ibs={k: live[k]-bill[k] for k in KEYS}, quality=quality,
             candidate_receipt_sha256=sha(c), ibs_receipt_sha256=sha(p)))
    cohorts = {k: summary(v) for k, v in (("all90", pairs), ("original30", pairs[:30]), ("new60", pairs[30:]))}
    need(cohorts["all90"]["hard_cap"]["binding_calls"] > 0, "cap did not bind")
    return dict(schema="gemma-Q128-same-H0-fixed-endpoint-v1", gpu=GPU, q=Q, newly_measured=False,
        scope="same-card endpoint comparison, not a single-factor experiment",
        input_evidence="IBS pinned snapshot+launcher replay on CPU and actual prefill widths; matches sealed candidate input hashes",
        scorer=SCORER, source_sha256=sha(Path(__file__)), pinned_evidence={str(k): v for k, v in PINS.items()},
        checkpoint_asset_sha256=ck_meta, cohorts=cohorts, pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run()
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(result["cohorts"], indent=2))
