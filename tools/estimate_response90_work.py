"""Retrospective frozen90 planning estimate. Standard library only; no inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


BASE = Path("/data1/project_data/gx-erqw-20261123")
SAMPLE = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
ID = ("index", "dataset", "task_id", "seed")
GPU = dict(gemma="GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
           llada21="GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e")
GEMMA_PIN = "f990db7f405a32844714117caba59494c9a8d447fd140869fbd8edab9f4a6f11"
LLADA_PIN = "5b563d673acf97767dcb8cd3c666ca89e238e1079755cb9f537695771d6f8c89"
W2 = {
    "gemma": ("gemma-wave-reference90",
              "5242852266962f31f582fc696fab32177b9d3c984f640f198b235f198234d6ae",
              "cbf117abab137ca09135078298dcb0d5516954ef13b92e6aac5192243d330ab7"),
    "llada21": ("llada21-reference90-wave",
                "8c3de0a47443b8aa656dd3b6b5657a9aca72b7dd8ff8f8926349b72d2dfec3cc",
                "04bd66c3ffdc78c04d483a0b2459dd2e330941ef6af7349ee94134f02e62d3d4"),
}
LLADA_PACKED = "7445d6865bfd9199795be8535546a49e1f9452f4a8b900e10317d5c6256b74ac"
TIMING_PINS = {
    "gemma": ("8b81cab0ea588ba811f9d5e49ae5014d2a30aa906ddd0bcf5128b9fbd5388c26",
              "064ca49960b6d3a53488f232bc50edf5bfaf34dd311a43d466540cd34265903f",
              "0caea3426b0807c0760e3d5411ea7b64bb39864f1c54daee3e55ff71ee2fff84"),
    "llada21": ("70779ae50939f00bc30c5ad5c99aa86b68c0ff6fd4fc5ee1542a1d3a0aa95215",
                "04821c861953c8c7341d49e2c514b6eba96bce20f3b7bed0f9f332dd19f70b6e",
                "f4a33d53f9cba86d4545efd2dc0e3411a398ee3b567b260e3201ae1259e6aaba"),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin=None):
    raw = path.read_bytes()
    require(pin is None or pin == digest(raw), f"source hash differs: {path}")
    return json.loads(raw)


def proof(path):
    return dict(path=str(path), sha256=digest(path.read_bytes()))


def keyed_hash(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def panel(rows, tasks):
    require(len(rows) == len(tasks) == 90 and all(all(r[k] == t[k] for k in ID)
            for r, t in zip(rows, tasks)), "not the frozen90 task/seed panel")


def physical(n, f, d, dq, eq=0):
    require(0 <= n and 0 < d <= f and dq >= d and eq >= f-d, "bad physical bill")
    return dict(N=n, F=f, decisions=d, decoder_Q=dq, encoder_Q=eq, encoder_F=f-d)


def native_panel(root, tasks, model, b):
    rows, bills, receipts = [], [], []
    for i in range(90):
        path = root/model/f"{i:02d}-native{b}.json"
        receipts.append(digest(raw := path.read_bytes()))
        r = json.loads(raw)
        rows.append(r)
        ev = r["events"][1:]
        f = r["generation_forwards"]
        require(f == len(ev) and r["status"] == "success"
                and (r["eos"], r["truncated"]) in ((True, False), (False, True)),
                f"native ledger {model}/{i}")
        if model == "gemma":
            sizes = r["decoder_steps_per_canvas"]
            expected = [["decoder", b]] * sizes[0]
            for nd in sizes[1:]:
                expected += [["encoder", b]] + [["decoder", b]] * nd
            require(ev == expected and len(sizes)-1 == r["reencode_forwards"], "native Gemma atomic commit")
            d, commits, paid = sum(sizes), len(sizes), len(sizes)-1
            eq = paid*b
        else:
            # The native wrapper may start a block with right-padded prompt
            # logits. A commit without denoise supplies one atomic decision.
            d = commits = 0
            block = None
            denoises = 0
            for event in ev:
                require(event["q_tokens"] == b and event["phase"] in ("denoise", "commit")
                        and (block is None or event["block"] == block), "native LLaDA block ledger")
                block = event["block"]
                if event["phase"] == "commit":
                    d += max(1, denoises)
                    commits += 1
                    block, denoises = None, 0
                else:
                    denoises += 1
            require(block is None, "unclosed native LLaDA atomic commit")
            paid, eq = commits, 0
        q = r["generation_physical_padded_rows"]
        require(q == f*b, "bad native padded bill")
        bills.append(dict(N=r["output_tokens"], F=f, decisions=d, atomic_commits=commits,
                          commit_physical_F=paid, generation_Q=q, encoder_Q=eq,
                          eos=int(r["eos"]), truncated=int(r["truncated"])))
    panel(rows, tasks)
    return rows, bills, dict(archive=str(root/model), ordered_case_hex_list_sha256=keyed_hash(receipts))


def w2_panel(root, tasks, model, b):
    folder, run_pin, case_pin = W2[model]
    archive = root/"prefix90"/folder
    reg, end = archive/"run.json", archive/"complete-flow_w2.json"
    meta = read(reg, run_pin)
    require(meta["samples_sha256"] == SAMPLE and meta["batch_size"] == 1
            and "flow_w2" in meta["policies"] and meta["suite"] == "frozen90"
            and read(end, "bdf15643cd947b086a0ac5974d0b163e32bc43545222416499b312a844c5bb62")
            == dict(policy="flow_w2", requests=90), f"original W2 registration: {model}")
    hashes, rows, bills = sha256(), [], []
    for i in range(90):
        path = archive/f"{i:02d}-flow_w2.json"
        blob = path.read_bytes()
        hashes.update(sha256(blob).digest())
        r = json.loads(blob)
        rows.append(r)
        require(r["status"] == "success" and r["policy"] == "flow_w2"
                and (r["eos"], r["truncated"]) in ((True, False), (False, True)), f"W2 status: {path}")
        prefill, *events = r["events"]
        if model == "gemma":
            require(prefill[0] == "encoder" and r["model"] == "diffusiongemma"
                    and all(e in (["decoder", 2*b], ["encoder", b]) for e in events)
                    and events and events[0][0] == "decoder", f"Gemma W2 physical events: {path}")
            dec = [q for kind, q in events if kind == "decoder"]
            require([e["q"] for e in r["trace"]] == dec
                    and all(e["width"] == 2 and e["active"] in (1, 2) for e in r["trace"]),
                    f"Gemma W2 wave trace: {path}")
            # Every decoder loop absorbs its retirement/encoder work, even
            # when the last physical event is an encoder before EOS/cap.
            d, f = len(dec), len(events)
            eq = (f-d)*b
        else:
            require(prefill["phase"] == "prefill" and r["phase"] == "formal"
                    and r["model"] == model and r["generation_cap"] == 2048
                    and r["request_failure"] is None, f"LLaDA W2 identity: {path}")
            p = r["extra"]["provenance"]
            require((p["window"], p["gate"], p["gate_threshold"], p["block_size"]) ==
                    (2, "acceptance_ratio", .8, b)
                    and p["source_hashes"]["flowblock_packed.py"] == LLADA_PACKED,
                    f"LLaDA W2 original source: {path}")
            require(len(r["calls"]) == len(events)+1 and all(
                e["phase"] == "flowblock_packed" and e["physical_forwards"] == c["batch"] == 1
                and e["q_tokens"] == c["rows"] == c["physical_rows"] == 2*b
                for e, c in zip(events, r["calls"][1:]))
                and len(events) == r["logical_iterations"], f"LLaDA W2 packed calls: {path}")
            # Packed-loop writeback and retirement are within each iteration.
            d = f = len(events)
            eq = 0
        q = 2*b*d + eq
        require(d > 0 and f == r["generation_forwards"] and
                q == r["generation_query_rows"] == r["generation_physical_padded_rows"],
                f"W2 physical bill: {path}")
        bills.append(dict(N=r["output_tokens"], F=f, decisions=d, generation_Q=q,
                          encoder_F=f-d, encoder_Q=eq, eos=int(r["eos"]),
                          truncated=int(r["truncated"])))
    panel(rows, tasks)
    require(hashes.hexdigest() == case_pin, f"original W2 case digest: {archive}")
    return bills, dict(registration=proof(reg), completion=proof(end),
                       ordered_case_sha256_bytes_sha256=case_pin,
                       packed_source_sha256=LLADA_PACKED if model == "llada21" else None)


def fixed_half(results, tasks, model):
    if model == "gemma":
        lane = results/"gemma-combined-sparse-h0.q128.oWm7WLQl/H0/Q128"
        complete, registration = lane/"complete.json", lane.parent/"registration.json"
        end, reg = read(complete, GEMMA_PIN), read(registration)
        panel(reg["cases"], tasks)
        require(reg["samples"] == SAMPLE and reg["gpu"] == GPU["gemma"], "Gemma Q128 registration")
        rows = []
        for i, (task, ident) in enumerate(zip(tasks, reg["cases"])):
            r = read(lane/f"{i:02d}.json", end["cases_sha256"][str(i)])
            require(all(r[k] == task[k] for k in ("index", "task_id", "seed"))
                    and r["input_sha256"] == ident["input_sha256"], "Gemma Q128 case seal")
            rows.append(physical(r["N"], r["F"], r["decoder_F"], r["decoder_Q"], r["encoder_Q"]))
        require(all(sum(r[k] for r in rows) == end["cohorts"]["all90"][k]
                    for k in ("N", "F", "decoder_Q")), "Gemma Q128 cohort bill")
        return rows, dict(completion=proof(complete), registration=proof(registration))

    path = results/"ordered-mask-right-prefix-1130-v1/llada-small-release90.a5oQMeIR/verified-small-full.json"
    a = read(path, LLADA_PIN)
    require(a["formal"] and a["samples_sha256"] == SAMPLE, "LLaDA Q16 seal")
    raw = sorted((r for r in a["rows"] if r["q"] == 16), key=lambda r: r["index"])
    panel(raw, tasks)
    counts = [r["score"] for r in raw]
    require(all(r.get("failure") is None for r in counts), "LLaDA Q16 failed requests")
    return [physical(r["N"], r["F"], r["F"], r["Q"]) for r in counts], dict(completion=proof(path))


def timing_panel(root, tasks, native, model, b):
    folder = root/("prefix90/gemma-slots-native256-128" if model == "gemma" else
                   "private-llada-native-slot90-v1/llada21-slots-native16-32")
    clock = folder/"timing"
    scope_path = clock/"scope.json"
    scope = read(scope_path, TIMING_PINS[model][0])
    require(scope["visible_device"] == GPU[model] and scope["samples_sha256"] == SAMPLE
            and scope["model"] == model and scope["batch_size"] == 1, "unqualified timing scope")
    reports = {}
    for j, (label, tag) in enumerate((("native_bridge", f"{b}n"), ("older_same_offer_half_B", str(b//2))), 1):
        name = f"slottrace_{tag}"
        path = clock/f"{name}.json"
        timing = read(path, TIMING_PINS[model][j])
        require(timing["policy"] == name and len(timing["requests"]) == len(tasks) == 90, "timing panel")
        rows = timing["requests"]
        for t, task, n in zip(rows, tasks, native):
            r = read(folder/f"{task['index']:02d}-{name}.json")
            require(all(t[k] == task[k] for k in ("index", "task_id", "seed"))
                    and all(r[k] == task[k] for k in ID) and t["wall_ns"] > 0, "timed identity")
            keys = ("output_tokens", "generation_forwards", "generation_physical_padded_rows")
            bill = tuple(t[k] for k in ("N", "F", "physical_Q"))
            require(tuple(r[k] for k in keys) == bill and r["status"] == "success", "timed physical bill")
            if j == 1:
                require(tuple(n[k] for k in keys) == bill and r["output_ids"] == n["output_ids"],
                        "native bridge differs from frozen reference")
        reports[label] = dict(source=proof(path), matched_receipts=len(rows),
            sum_elapsed_s=sum(t["wall_ns"] for t in rows)/1e9, F=sum(t["F"] for t in rows),
            pooled_ms_per_F=sum(t["wall_ns"] for t in rows)/1e6/sum(t["F"] for t in rows),
            median_request_ms_per_F=median(t["wall_ns"]/1e6/t["F"] for t in rows),
            matches_native_output_and_bill=(j == 1),
            note=("native output/bill bridge" if j == 1 else
                  "same numeric offer only; historical slottrace implementation, not current fixed candidate"))
    return dict(scope=scope, scope_source=proof(scope_path), arms=reports)


PATHS = ("native", "original_W2", "random_non2B_proxy")
SCENARIOS = {"E=0": 4, "E=K": 5}
DEVICES_PER_MODEL = 2


def summarize(mothers, half, timing):
    n = len(half)
    per_path = {}
    for name, bills in mothers.items():
        require(len(bills) == n and all(r["decisions"] > 0 for r in bills), f"missing T: {name}")
        per_path[name] = dict(
            **{k: sum(r[k] for r in bills) for k in bills[0]},
            K=sum(r["decisions"]-1 for r in bills),
            one_arm_suffix_F_proxy=sum((r["decisions"]-1)*h["F"] for r, h in zip(bills, half))/2,
        )
    k = sum(a["K"] for a in per_path.values())
    one_arm = sum(a["one_arm_suffix_F_proxy"] for a in per_path.values())
    mother_f = sum(a["F"] for a in per_path.values())
    scenarios, sensitivity = {}, []
    for case, arms in SCENARIOS.items():
        suffixes, suffix_f = arms*k, arms*one_arm
        scenarios[case] = dict(E=(arms-4)*k, first_step_branch_decisions=suffixes,
                               suffix_F_proxy_including_first_step=suffix_f,
                               total_generation_F_proxy=mother_f+suffix_f)
        for clock, ref in timing["arms"].items():
            ms = ref["pooled_ms_per_F"]
            mother_h = mother_f*ms/3.6e6
            for speedup in (.5, 1, 2, 4, 8):
                branch_h = suffix_f*ms/(speedup*3.6e6)
                device_h = mother_h+branch_h
                sensitivity.append(dict(scenario=case, clock=clock,
                    assumed_branch_throughput_multiplier=speedup, mother_device_h=mother_h,
                    suffix_device_h=branch_h, total_device_h=device_h,
                    ideal_two_gpu_elapsed_h=device_h/DEVICES_PER_MODEL))
    return dict(questions=n, mothers=n*len(PATHS), K=k, E=None, exact_branch_count=None,
                baseline_branch_decisions=4*k, mother_generation_F_proxy=mother_f,
                one_arm_suffix_F_proxy=one_arm, per_path=per_path, scenarios=scenarios,
                elapsed_h_sensitivity=sensitivity)


def run(base):
    rt = base/"runtime/t2t-native-1125"
    samples = rt/"prefix90/samples.json"
    tasks = read(samples, SAMPLE)["samples"]
    require([r["index"] for r in tasks] == list(range(90))
            and Counter(r["dataset"] for r in tasks) == dict(gsm8k=30, math500=30, humaneval=30),
            "bad frozen90 identities")
    native_root = rt/"frozen90-native"
    manifest = native_root/"manifest.json"
    verified = native_root/"verified.json"
    read(manifest, "1294449151750ab00a6ee843f0cbbb31ef1f507fe3c854a4c372661d636a0a86")
    read(verified, "c25be5a470dff608cc7d3e030502f47dea80cf8301a78f2627bd04d08c8aec4f")
    results = base/"results"
    models = {}
    for model, b in (("gemma", 256), ("llada21", 32)):
        native, counts, native_source = native_panel(native_root, tasks, model, b)
        w2, w2_source = w2_panel(rt, tasks, model, b)
        timing = timing_panel(rt, tasks, native, model, b)
        half, half_source = fixed_half(results, tasks, model)
        random_proxy = [{k: r[k] for k in ("decisions", "F")} for r in half]
        mothers = dict(zip(PATHS, (counts, w2, random_proxy)))
        target = (dict(gpu="H800", host_alias="n164", physical_indices=[0, 4]) if model == "gemma"
                  else dict(gpu="A800", physical_indices=[2, 3]))
        models[model] = dict(B=b, fixed_suffix_proxy_Q=b//2, target_hardware=target,
            historical_effective_elapsed=timing, native_evidence=native_source,
            original_W2_evidence=w2_source, fixed_B_half_evidence=half_source,
            per_task_columns=["index", "C_i", "T_native", "T_original_W2", "T_random_proxy",
                              "F_native", "F_original_W2"],
            per_task=[[i, h["F"], a["decisions"], w["decisions"], h["decisions"], a["F"], w["F"]]
                      for i, (a,w,h) in enumerate(zip(counts, w2, half))],
            cohorts={name: summarize({p: s[lo:hi] for p, s in mothers.items()}, half[lo:hi], timing)
                     for name, lo, hi in (("all90", 0, 90), ("original30", 0, 30), ("new60", 30, 90))})
    combined = []
    a, b = [m["cohorts"]["all90"]["elapsed_h_sensitivity"] for m in models.values()]
    match = ("scenario", "clock", "assumed_branch_throughput_multiplier")
    for x, y in zip(a, b):
        require(all(x[k] == y[k] for k in match), "paired timing scenarios disagree")
        combined.append({**{k: x[k] for k in match},
            "sum_device_h": x["total_device_h"]+y["total_device_h"],
            "gemma_two_gpu_elapsed_h": x["ideal_two_gpu_elapsed_h"],
            "llada21_two_gpu_elapsed_h": y["ideal_two_gpu_elapsed_h"],
            "ideal_elapsed_h_max_of_two_model_groups":
                max(x["ideal_two_gpu_elapsed_h"], y["ideal_two_gpu_elapsed_h"])})
    all90 = [m["cohorts"]["all90"] for m in models.values()]
    k = sum(a["K"] for a in all90)
    return dict(schema="response90-archive-work-v2", protocol="2026-11-30 three-mother all-anchor",
        model_inference_executed=False, measured_packed_end_to_end=None,
        archive_host="n164", estimator_sha256=digest(Path(__file__).read_bytes()),
        samples=proof(samples), native_manifest=proof(manifest), native_verification=proof(verified),
        scope=dict(questions_per_model=90, mother_paths=list(PATHS), gpus_per_model=DEVICES_PER_MODEL,
                   random_offers_B_fractions=["1/8", "1/4", "1/2", "1"], routine_branches_per_anchor=4,
                   actual_E=None, anchor_rule="all post-step nonterminal states, K=sum(T_ip-1)",
                   branch_count_rule="4K+E; 2B iff original opening legal or legal successor already present"),
        totals=dict(mothers=sum(a["mothers"] for a in all90), K_proxy=k, E=None,
                    one_arm_suffix_F_proxy=sum(a["one_arm_suffix_F_proxy"] for a in all90),
                    scenarios={s: {key: sum(a["scenarios"][s][key] for a in all90)
                                   for key in all90[0]["scenarios"][s]} for s in SCENARIOS}),
        assumptions=[
            "Native and original W2 are archived frozen90 workload, not new protocol observations. Commit, encoder, retirement and promotion are atomic inside a decision; physical F is still billed. Commit-only native LLaDA blocks are one decision. No prefill anchor or terminal anchor.",
            "Random non-2B mother T and F are proxied by the same question's fixed B/2. Gemma fixed decoder calls are decisions with encoder charged inside; LLaDA fixed step uses one physical F. Only the random component of K is a length proxy.",
            "No complete sealed paired legality ledger exists here. E is not inferred from W2 padding, observed active width, or later events. E=0 and E=K are planning scenarios, not claims about actual eligibility.",
            "For one arm sum (T_ip-1)*C_i/2, where C_i is that question's fixed B/2 physical generation F. Multiply this paired sum by four or five for the two scenarios, inclusive of first step. This is neither measured suffix F nor a mathematical time bound.",
            "The live mother stays resident; no replay charge in normal operation. Recovery replay is exceptional and not modeled.",
            "Historical effective elapsed is synchronized batch-one execution divided by physical generation F; includes prompt processing, tracing and result packaging, not scoring, disk, model load or queue. These are older H800 runs for both models, not packed throughput or a calibrated A800 transfer.",
            "Each clock applies one historical pooled rate to mother and suffix F proxies. Hypothetical speedups apply only to suffixes. Ideal balance divides each model's device-hours by two; cross-model elapsed is the max of those two groups, not aggregate device-hours divided by four.",
            "Packed end-to-end calibration must include load/compile, tokenization/prefill, mother work, legal-gate observations, state fork/restore, packed first steps and continuations to EOS/cap, scoring/storage/transfer, synchronization, tails and failures/recovery. No calibrated completion time is claimed.",
        ], models=models, combined_sensitivity=combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    data = json.dumps(run(opts.base), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if opts.output:
        opts.output.write_text(data)
    else:
        print(data, end="")
