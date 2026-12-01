"""Seal the A2 receipt on n164 and export only compact paired measurements."""
import argparse
from collections import Counter
import csv
from hashlib import sha1, sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from .gemma_q512_s import B, CAP, P, Q, digest, geometry, need, terminal
from .gemma_q512_s_run import EOS, EVIDENCE_SHA, GATE, GPU, SAMPLES_SHA, SCORER_SHA, scorer_fixtures


PID, TICKS = 2375906, 50381640
GATE_SHA = "1227fb24e043b48d412c4db76f28d1042f22ebe530ce9f0f9777f3d79a28b1cd"
NATIVE_COMPLETE_SHA = "146a0c7b2ceb5b998786c99e9f5ad32168234da6c0258c3657eefe8e8659f72c"
NATIVE_CSV = "024190ba9c9827f0f83c1adea30bfee865c2368cac2e3a19164056a20a14b177"
W2_CSV = "f5d668dad0af258193d26356dda47366c0e90db06483868cd013eb8f165173de"
W2_ORDERED = "cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7"
IDENTITY = ("index", "dataset", "task_id", "seed")
WORK = ("N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q", "Q", "correct")
BASE = Path("/data1/project_data/gx-erqw-20261123")
LANE = BASE/"results/ordered-mask-right-prefix-1130-v1/gemma-q512-s-A2.tJN8dxwR"
LABELS = ("S_Q512", "native_Q256", "packed_Flow_W2_Q512")
PRE = ["preflight_pass", "start", "scorer_pass", "loaded", "counterfactual",
       *(["qualification_case"]*len(GATE)), "last_block_diagnostic", "qualification_pass", "formal_start"]


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def ordered(hashes):
    return digest(b"".join(bytes.fromhex(x) for x in hashes))


def verify_work(row, origin):
    """Replay archived states, without claiming to rerun the live hardware taps."""
    trace, projection = row["trace"], row["projection"]
    cap = row["cap"]
    head, sealed, enc, debt, ages = 0, [], [], set(), {}
    widths, ordinary, verify, eos_sampled = Counter(), 0, 0, 0
    seen_successors = set()
    ended = False
    need(trace and len(trace) == len(projection), "Missing projection receipt")
    for tick, (e, pr) in enumerate(zip(trace, projection)):
        pos = list(geometry(origin, head, cap))
        base, q = pos[0], len(pos)
        full = q == Q
        launch = full and head+1 not in seen_successors
        if launch:
            seen_successors.add(head+1)
        widths[q] += 1
        eos_sampled += int(full and e["sampled_head_eos"])
        need(not ended and (e["tick"], e["ordinal"], e["offer"], e["q"]) == (tick, head, Q, q)
             and e["positions"] == pos and not e["open_F"] and e["joint_admission"] == launch
             and e["epoch_refresh"] == (tick > 0 and trace[tick-1]["encoded"])
             and pr["mask_layers"] == 30 and len(pr["sc_rows"]) == q//B
             and all(n in (0,B) for n in pr["sc_rows"]) and len(e["parts"]) == q//B,
             "Position, mask, OPEN or epoch mismatch")
        need(e["dirty_before_absolute"] == sorted(debt) and debt <= set(pos), "Unpaid debt")
        written, sampled = set(), set()
        for j, part in enumerate(e["parts"]):
            start, ordinal = base+j*B, head+j
            local = part["sampled"]
            need(part["ordinal"] == ordinal and part["rows"] == list(range(B))
                 and local in ([], list(range(B))) and not part.get("prefix")
                 and part["age_before"] == ages.get(ordinal, 0)
                 and part["age_after"] == part["age_before"]+bool(local)
                 and part["dirty_before"] == sorted(x-start for x in debt if start <= x < start+B),
                 "Invalid independent sampler/row tape")
            changed = set().union(*(part.get(k, ()) for k in ("admitted", "revoked", "input_changed")))
            need(changed <= set(local) and part["dirty_after"] == sorted(changed), "Part debt mismatch")
            ages[ordinal] = part["age_after"]
            sampled.update(start+x for x in local)
            written.update(start+x for x in changed)
        debt = written
        need(e["written_absolute"] == e["dirty_after_absolute"] == sorted(debt), "Global debt mismatch")
        if e["route"] == "s_full_sample":
            ordinary += 1
            need(sampled and not e["encoded"] and not e["promoted"] and not e["discarded"],
                 "Sampler call committed unexpectedly")
        else:
            verify += 1
            draft = e["verified_head_ids"]
            end = terminal(draft, EOS)
            sealed.extend(draft[:end])
            ended = end is not None or len(sealed) == cap
            need(e["route"] == "s_full_verify" and not sampled and not debt
                 and [p["phase"] for p in e["parts"]] == ["verify"] + ["drain"]*full
                 and e["verified_eos_end"] == end and e["encoded"] == (not ended)
                 and e["promoted"] == (None if ended else head+1)
                 and e["discarded"] == ([head+1] if ended and full else []), "Bad verified EOS or promotion")
            if not ended:
                enc.append([draft, pos[:B]])
                head += 1
    d = len(trace)
    e = len(enc)
    dq = sum(k*v for k,v in widths.items())
    expected = dict(F=d+e, Q=dq+B*e, decoder_F=d, decoder_Q=dq, encoder_F=e, encoder_Q=B*e,
                    physical_widths=[t["q"] for t in trace], mixed_calls=widths[Q], open_F=0,
                    mask_layer_calls=30*d, expert_group_calls=60*widths[Q], epoch_refreshes=e,
                    ordinary_F=ordinary, verify_F=verify, sampled_eos_while_dual=eos_sampled,
                    measured_eos=trace[-1]["verified_eos_end"])
    need(ended and enc == row["encoder"] and sealed == row["output_ids"]
         and all(row[k] == value for k,value in expected.items()), "Output, encoder or work receipt mismatch")


def matches(row, task):
    return all(row[k] == task[k] for k in IDENTITY)


def score_row(row, task, proc, scoring, *, rescore=True):
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    data = proc.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                    add_generation_prompt=True, return_dict=True, return_tensors="pt")
    ids = row["output_ids"]
    n = sum(i not in set(proc.tokenizer.all_special_ids) | EOS for i in ids)
    need(matches(row, task) and row["input_sha256"] == input_digest(data) and row["N"] == n,
         f"Input/identity/token count mismatch at {task['index']}")
    verify_work(row, data["input_ids"].shape[1])
    want = scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)["correct"] if rescore else None
    need(row["correct"] is want, f"Independent frozen score mismatch at {task['index']}")


def summary(rows):
    sums = {k: sum(r[k] for r in rows) for k in WORK}
    return dict(cases=len(rows), **sums, macro_TPF=math.fsum(r["N"]/r["F"] for r in rows)/len(rows),
                pooled_decoder_TE=sums["N"]/sums["decoder_Q"])


def baselines(native_path, w2_path, tasks):
    need(digest(native_path.read_bytes()) == NATIVE_CSV and digest(w2_path.read_bytes()) == W2_CSV,
         "Unsealed baseline CSV")
    with native_path.open(newline="") as f:
        native = [r for r in csv.DictReader(f) if r["arm"] == "native"]
    with w2_path.open(newline="") as f:
        w2 = list(csv.DictReader(f))
    need(len(native) == len(w2) == len(tasks) == 90
         and ordered(r["w2_json_sha256"] for r in w2) == W2_ORDERED
         and all(r["w2_json_sha256"] == r["w2_reference_json_sha256"] for r in w2), "Baseline order or hash drift")
    out = []
    for task, n, w in zip(tasks, native, w2):
        need(int(n["index"]) == int(w["index"]) == task["index"] and n["dataset"] == task["dataset"]
             and w["dataset"] == task["dataset"] and w["task_id"] == task["task_id"]
             and int(w["seed"]) == task["seed"], "Baseline identity mismatch")
        bn = {k:int(n[v]) for k,v in zip(
            (k for k in WORK if k != "Q"), ("N", "F", "D", "D_Q", "E", "E_Q", "correct"))}
        bw = {k:int(w[f"w2_{k}"]) for k in WORK if k != "Q"}
        for arm, physical_q in ((bn,B), (bw,Q)):
            arm["Q"] = arm["decoder_Q"] + arm["encoder_Q"]
            need(arm["F"] == arm["decoder_F"]+arm["encoder_F"] and arm["encoder_Q"] == B*arm["encoder_F"]
                 and arm["decoder_Q"] == physical_q*arm["decoder_F"], "Baseline bill mismatch")
        out.append((bn,bw))
    return out


def cohorts(rows):
    out = {}
    for name, arm in (("original30",rows[:30]), ("new60",rows[30:]), ("all90",rows)):
        metrics = {label: summary([r[label] for r in arm]) for label in LABELS}
        paired = {}
        for other in LABELS[1:]:
            a, b = metrics[LABELS[0]], metrics[other]
            paired[other] = dict(
                correct_delta=a["correct"]-b["correct"], macro_TPF_delta=a["macro_TPF"]-b["macro_TPF"],
                pooled_decoder_TE_delta_pp=100*(a["pooled_decoder_TE"]-b["pooled_decoder_TE"]),
                improved_indices=[r["index"] for r in arm if r[LABELS[0]]["correct"] > r[other]["correct"]],
                regressed_indices=[r["index"] for r in arm if r[LABELS[0]]["correct"] < r[other]["correct"]])
        out[name] = dict(metrics=metrics, paired_S_minus_reference=paired)
    return out


def no_replace(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            need(path.read_bytes() == raw, f"Conflicting existing seal: {path}")


def seal(native_path, w2_path):
    from bdlm_serving.evaluation import frozen90, scoring
    from transformers import AutoProcessor, __version__

    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and __version__ == "5.12.0"
         and version("math-verify") == "0.8.0", "Must score on the pinned CPU stack")
    paths = ("exit", "stderr", "queued", "receipts.ndjson")
    files = {p: (LANE/p).read_bytes() for p in paths}
    need(files["exit"].split() == [b"0", b"0"]
         and f"event=worker_exec pid={PID} start_ticks={TICKS} gpu={GPU}".encode() in files["stderr"]
         and b"Traceback (most recent call last)" not in files["stderr"], "Missing clean worker and relay exits")
    lines = files["receipts.ndjson"].splitlines(keepends=True)
    need(all(line.endswith(b"\n") for line in lines), "Torn NDJSON record")
    recs = [(json.loads(line), digest(line[:-1])) for line in lines]
    need([r["kind"] for r,_ in recs] == PRE+["formal_case"]*90+["complete"], "Wrong receipt sequence")
    (pre,_), (start,st), (scorer,sh), (loaded,_), (replay,rh), *_ = recs
    formal, done = recs[len(PRE):-1], recs[-1][0]
    panel = recs[5:8]
    (last,lh), (gate,gh), (launch,_) = recs[8:11]
    need((gh, launch["qualification_sha"], done["qualification_sha"]) == (GATE_SHA,)*3
         and (gate["start_sha"],gate["scorer_sha"],gate["counterfactual_sha"],gate["last_sha"]) == (st,sh,rh,lh)
         and gate["panel"] == list(GATE) == [r["index"] for r,_ in panel]
         and gate["case_shas"] == [h for _,h in panel] and done["cases"] == launch["cases"] == 90
         and all(r["pid"] == PID for r in (start,loaded,launch)) and start["gpu"] == GPU
         and (start["q"],start["B"],start["p"],start["cap"]) == (Q,B,list(P),CAP)
         and start["sample_sha"] == SAMPLES_SHA and start["evidence_sha"] == EVIDENCE_SHA
         and pre["constructor_bind"] == "pass" and pre["imports"] == "pass"
         and all(v["strict_equal"] and v["mask_all_30"] for v in replay["checks"].values())
         and set(replay["checks"]) == {"cold","warm_both","warm_head_cold_tail"}
         and set(last["physical_widths"]) == {B}
         and all(r["sampler_replays"] >= 3 and r["verified_projection_sites"] == 85
                 and r["encoder_tape_matches"] for r,_ in panel), "Corrupt qualification")
    chain = ordered(h for _,h in formal)
    need(done["ordered_receipts_sha"] == chain
         and all(r["index"] == i and r["qualification_sha"] == gh and r["cap"] == CAP
                 for i,(r,_) in enumerate(formal)), "Formal receipt chain or indices differ")
    need(digest(Path(scoring.__file__).read_bytes()) == SCORER_SHA, "Scorer source drift")
    fixtures = scorer_fixtures(scoring)
    need(fixtures == pre["fixtures"] == {k:v for k,v in scorer.items() if k != "kind"},
         "Archived scorer and fresh fixture disagree")
    ckpt = BASE/"models/diffusiongemma-cd40195"
    source_root = Path(__file__).resolve().parents[4]
    metadata = {}
    for row in json.loads((source_root/"benchmarks/checkpoints/diffusiongemma.json").read_bytes()):
        if row["name"].endswith(".safetensors"):
            continue
        blob = (ckpt/row["name"]).read_bytes()
        got = digest(blob) if "sha256" in row else sha1(f"blob {len(blob)}\0".encode()+blob).hexdigest()
        need(len(blob) == row["bytes"] and got == row.get("sha256", row.get("git_blob_sha1")),
             "Tokenizer/processor provenance mismatch")
        metadata[row["name"]] = got
    proc = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
    tasks = frozen90.load_tasks(BASE/"runtime/t2t-native-1125/prefix90/samples.json")
    baseline = baselines(native_path, w2_path, tasks)
    for r,_ in panel:
        score_row(r,tasks[r["index"]],proc,scoring)
    score_row(last,tasks[last["index"]],proc,scoring,rescore=False)
    rows = []
    for (r,h), task, (native,w2) in zip(formal,tasks,baseline):
        score_row(r,task,proc,scoring)
        rows.append(dict(**{k:r[k] for k in IDENTITY}, receipt_sha256=h,
                         S_Q512={k:r[k] for k in WORK}, native_Q256=native, packed_Flow_W2_Q512=w2))
    results = cohorts(rows)
    check = results["all90"]["metrics"][LABELS[0]]
    need(all(check[k] == v for k,v in done["totals"].items())
         and math.isclose(check["macro_TPF"],done["macro_TPF"],rel_tol=1e-12)
         and check["pooled_decoder_TE"] == done["pooled_decoder_TE"], "Worker and independent aggregate differ")
    need(digest((BASE/"results/gemma-native-argmax-h0-v4/complete.json").read_bytes()) == NATIVE_COMPLETE_SHA,
         "Wrong upstream native comparison seal")
    archive = dict(schema="gemma-q512-fixed-s-A2-archive-v1", status="sealed", worker_pid=PID,
                   start_ticks=TICKS, exit=[0,0], files_sha256={k:digest(v) for k,v in files.items()},
                   qualification_sha256=gh, complete_sha256=recs[-1][1], ordered_receipts_sha256=chain,
                   formal_receipts_sha256=[h for _,h in formal], verified_and_rescored=90,
                   stage_sha256=start["stage_sha"], scorer=fixtures, checkpoint_metadata=metadata,
                   seal_source_sha256=digest(Path(__file__).read_bytes()))
    archive_raw = encoded(archive)
    no_replace(LANE/"archive-seal.json", archive_raw)
    return dict(schema="gemma-q512-fixed-s-compact-v1", status="sealed", archive=f"n164:{LANE}",
                archive_seal_sha256=digest(archive_raw), qualification_sha256=gh, worker_pid=PID,
                sample_sha256=SAMPLES_SHA, scorer=fixtures, exit=[0,0], ordered_receipts_sha256=chain,
                comparison_scope="matched frozen requests, archived baselines; not a same-device latency experiment",
                baselines=dict(native_csv_sha256=NATIVE_CSV,native_complete_sha256=NATIVE_COMPLETE_SHA,
                               packed_w2_csv_sha256=W2_CSV,packed_w2_ordered_sha256=W2_ORDERED),
                cohorts=results, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("w2", type=Path)
    a = parser.parse_args()
    sys.stdout.buffer.write(encoded(seal(a.native, a.w2)))


if __name__ == "__main__":
    main()
