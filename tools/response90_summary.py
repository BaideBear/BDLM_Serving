"""Reduce formal Response90 JSONL to aggregate counters without exporting raw data.

Run from the repository on each archive host, using the same registration:
  n32:  python -m tools.response90_summary --registration REG --llada21 L_ROOT
  n164: python -m tools.response90_summary --registration REG --gemma G_SHARD [...]
Repeat --llada21 for the W2 archive and both repaired archive roots.
G_SHARD is a registered Gemma shard (or its enclosing directory), not a
qualification run. Transfer only stdout, not the JSONL. --require-complete
checks only selected models; omission of the other host is not missing data.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random

from bdlm_serving.evaluation import frozen, frozen90
from experiments.t2t.serving_slots.response90 import gemma_audit
from experiments.t2t.serving_slots.response90 import llada_joint_audit
from experiments.t2t.serving_slots.response90.online import random_offer
from tools import response90_tape_audit as tape_audit
from tools import response90_support as support


PROTOCOL = "first-step-90-llada512-gemma1024"
PATHS = ("native", "flow_w2", "uniform")
CAPS = {"llada21": 512, "gemma": 1024}
BASE = {"llada21": (4, 8, 16, 32), "gemma": (32, 64, 128, 256)}
METRICS = ("dN", "m2t", "t2t", "decoder_f", "decoder_q", "encoder_f", "encoder_q")
STATUSES = ("complete", "missing", "unfinished", "unsupported", "rejected", "duplicate")


class ReceiptError(Exception):
    def __init__(self, reason, status="rejected"):
        self.reason, self.status = reason, status
        super().__init__(reason)


def need(condition, reason, status="rejected"):
    if not condition:
        raise ReceiptError(reason, status)


def seal(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    blob = path.read_bytes()
    return json.loads(blob), sha256(blob).hexdigest()


def nums(*values):
    return all(type(x) is int and x >= 0 for x in values)


def popcount(x):
    return bin(x).count("1")  # n32's system Python 3.8


def task_key(row):
    return tuple(row[k] for k in ("index", "dataset", "task_id", "seed"))


def membership(samples=None):
    manifest, full_hash = read(frozen90.MANIFEST)
    original, old_hash = read(frozen.MANIFEST)
    frozen90.validate(manifest["samples"])
    panel = {r["index"]: task_key(r) for r in manifest["samples"]}
    old = {task_key(r) for r in original["samples"]}
    need(len(panel) == 90 and len(old) == 30 and old <= set(panel.values())
         and manifest["original_samples_sha256"] == original["samples_sha256"],
         "frozen_membership_mismatch")
    if samples is not None:
        frozen90.load_tasks(samples)
    return panel, old, manifest["samples_sha256"], dict(full90=full_hash, original30=old_hash)


def invalidated(path):
    return any((p/"INVALIDATED.json").is_file() for p in (path, *path.parents))


def inventories(model, roots, panel, sample_hash):
    candidates = defaultdict(list)
    reasons, manifests, assignment = Counter(), [], set()
    directories = set()
    for root in sorted(set(Path(p).resolve() for p in roots)):
        if not root.is_dir() or invalidated(root):
            reasons["invalidated_root" if root.is_dir() else "missing_root"] += 1
            continue
        if model == "llada21":
            for dirname in ("native", "flow2", "flow_w2", "uniform"):
                if (root/dirname/"INVALIDATED.json").is_file():
                    reasons["invalidated_llada_path"] += 1
                    continue
                p = "flow_w2" if dirname == "flow2" else dirname
                for i in panel:
                    candidates[i, p].append((root/dirname/f"{i:02d}.jsonl", None))
            continue
        directories.update(p.parent for p in root.rglob("manifest.json"))
    for directory in sorted(directories):
        if invalidated(directory):
            reasons["invalidated_shard"] += 1
            continue
        try:
            m, checksum = read(directory/"manifest.json")
            identity = m["identity"]
            need(m["cap"] == CAPS[model] and identity["samples_sha256"] == sample_hash
                 and identity["model"] == "diffusiongemma" and not m.get("link_test")
                 and not identity.get("link_test") and "qualification" not in directory.name.lower()
                 and "validation" not in directory.name.lower(), "unregistered_gemma_shard")
            indices = [t["index"] for t in m["tasks"]]
            paths = m["paths"]
            need(bool(indices) and len(set(indices)) == len(indices)
                 and all(task_key(t) == panel[t["index"]] for t in m["tasks"])
                 and bool(paths) and len(set(paths)) == len(paths)
                 and set(paths) <= set(PATHS) and identity.get("paths", paths) == paths,
                 "gemma_shard_assignment_mismatch")
            manifests.append((checksum, m.get("complete") is True and not m.get("failures")))
            for i in indices:
                for p in paths:
                    assignment.add((i, p))
                    candidates[i, p].append((directory/"paths"/f"task-{i:03d}-{p}.jsonl", identity))
        except ReceiptError as exc:
            reasons[exc.reason] += 1
        except (KeyError, TypeError, ValueError, OSError):
            reasons["bad_shard_manifest"] += 1
    if model == "gemma" and not directories and not reasons:
        reasons["no_registered_gemma_shards"] += 1
    return candidates, reasons, manifests, assignment


def read_groups(model, row, arms):
    explicit = row.get("shared_physical_calls")
    # Gemma retains a matching copy per lane; count only distinct groups.
    copies = {}
    if model == "gemma":
        for a in arms.values():
            for raw in a["physical_calls"]:
                g = {k: v for k, v in raw.items() if k != "lane_used_rows"}
                key = g["group_id"]
                need(key not in copies or copies[key] == g, "conflicting_shared_group")
                copies[key] = g
    if explicit is None:
        need(bool(copies), "unrecorded_shared_group", "unsupported")
        explicit = list(copies.values())
    groups = {}
    counter = Counter()
    for g in explicit:
        key = g["group_id"]
        need(type(key) is int and key >= 0 and key not in groups, "duplicate_shared_group")
        groups[key] = {k: v for k, v in g.items() if k != "lane_used_rows"}
        if model == "gemma":
            paid, used, count, widths = g["paid_rows"], g["used_rows"], g["batch"], g["widths"]
            physical_f = 1
        else:
            paid, used, widths = g["physical_rows"], g["useful_rows"], g["lane_widths"]
            physical_f, count = g["physical_F"], len(g["lanes"])
        need(bool(widths) and nums(paid, used, count, *widths)
             and physical_f == 1 and count == len(widths) and all(widths)
             and used == sum(widths) and paid == count*g["qpad"] <= 512
             and max(widths) <= g["qpad"] and g["padding_rows"] == paid-used,
             "physical_group_bill_mismatch")
        counter.update(dict(physical_f=physical_f, paid_rows=paid, useful_rows=used,
                            padding_rows=paid-used))
    if model == "gemma":
        need(groups == copies, "explicit_group_differs_from_lane_copies")
    else:
        need(len(groups) == 1, "llada_expected_one_shared_group")
        g = next(iter(groups.values()))
        need(g["lanes"] == list(arms) and g["lane_widths"] == [a["Q"] for a in arms.values()]
             and all(a.get("group_id") == g["group_id"] for a in arms.values()),
             "llada_lane_group_mismatch")
    return counter


def add_metrics(counts, values):
    for name in METRICS:
        value = values.get(name)
        if value is not None:
            need(type(value) is int and value >= 0, "invalid_measurement")
            counts[name] += value
            counts[name+"_measured"] += 1


def uniform_offers(model, seed):
    if model == "llada21":
        stream = random.Random(seed ^ 0x5EED)
        while True:
            yield stream.choice(BASE[model])
    step = 0
    while True:
        yield random_offer(256, seed, step)
        step += 1


def check_uniform_offer(model, row, expected):
    if model == "gemma":
        q = row.get("mother_offer")
        bill = row["mother_bill"]
        f, used = bill["decoder_f"], bill["decoder_q"]
    else:
        q, bill = row.get("offer"), row["mother"]
        f, used = bill["F"], bill["Q"]
        need(bill.get("offer") == q, "uniform_inner_offer_mismatch")
    need(type(q) is int and q == expected, "uniform_mother_seed_mismatch")
    need(nums(f, used) and f > 0 and 0 < used <= f*q, "uniform_mother_work_exceeds_offer")
    return f, used


def gemma_decision(r, replay):
    need(r["state"]["open_legal"] is not None, "gemma_unknown_budget_gate", "unsupported")
    issues = []
    gemma_audit.audit_decision(r, issues, Counter(), replay)
    need(not issues, "gemma_decision_audit_failed")
    arms = {int(k): a for k, a in r["arms"].items()}
    values = {q: dict(a["work"], dN=a.get("dN")) for q, a in arms.items()}
    return arms, values


def llada_decision(r, replay, prompt, cap):
    menu, scan, state = r["menu"], r["scan"], r["state"]
    base = list(BASE["llada21"])
    need(menu in (base, base+[64]) and menu == [a["offer"] for a in scan]
         and type(r["q64_admitted"]) is bool
         and (64 in menu) == r["q64_admitted"], "llada_menu_mismatch")
    head = state["head"]
    hstart = head["start"] if isinstance(head, dict) else head
    tape = r["block_tape"]
    res = state.get("succ_resident", False)
    gate = r.get("gate") or {}
    if 64 in menu and not res:
        need(gate.get("block_start") == hstart and gate.get("fired") is True and
             gate.get("complete") is True, "llada_unwitnessed_q64")
    need(set(tape) == ({"head", "tail"} if res else {"head"}), "llada_tape_roles")
    for role, packet in tape.items():
        start, ids, flags = replay.read(packet, role)
        block = head if role == "head" else state["successor"]
        start_want = hstart if role == "head" else hstart+32
        n = min(32, prompt+cap-start)
        need(start == start_want and 0 < n == len(ids) and flags[0] is None and
             flags[2] == sum(1 << j for j in range(n) if start+j >= prompt)
             and flags[3] is not None, "llada_tape_geometry")
        b = block if isinstance(block, dict) else state
        eligible = flags[2]
        need(sum(t == replay.mask_id for j, t in enumerate(ids) if eligible & (1 << j)) == b["M"]
             and popcount(eligible & ~flags[3]) == b["U"]
             and (flags[1] is None or popcount(eligible & flags[1]) == b["D"]),
             "llada_tape_state_disagrees")
    arms = dict(zip(menu, scan))
    values = {}
    for q, a in arms.items():
        selected = a["selected_rows"]
        need(nums(a["F"], a["Q"], a["m2t"], a["t2t"])
             and a["F"] == 1 and 0 < a["Q"] == a["rows"] == len(set(selected)) == len(selected) <= q
             and a["m2t"]+a["t2t"] == len(a["updates"]) and not a.get("error"),
             "llada_arm_bill_mismatch")
        if q <= 32:
            need(all(max(hstart, prompt) <= r < hstart+32 for r in selected), "llada_tail_in_head_arm")
        values[q] = dict(dN=a.get("dN"), m2t=a["m2t"], t2t=a["t2t"],
                         decoder_f=a["F"], decoder_q=a["Q"],
                         encoder_f=a.get("encoder_f"), encoder_q=a.get("encoder_q"))
    return arms, values


def profile(model, path, candidate, task, identity, *, state_support=False):
    cap = CAPS[model]
    g = model == "gemma"
    header_kind, end_kind = ("header", "terminal") if g else ("start", "end")
    digest = sha256()
    all_counts, mother, physical = Counter(), Counter(), Counter()
    by_q = defaultdict(Counter)
    cells = Counter()
    paired_base, delivery = Counter(), Counter()
    terminal = None
    previous_head = None
    offers = uniform_offers(model, task[3]) if path == "uniform" else None
    with candidate.open("rb") as stream:
        stat = candidate.stat()
        for n, raw in enumerate(stream):
            digest.update(raw)
            try:
                row = json.loads(raw)
            except ValueError:
                raise ReceiptError("invalid_jsonl", "unfinished" if not raw.endswith(b"\n") else "rejected") from None
            kind = row["kind"]
            if n == 0:
                header = row
                source = row.get("task", row)
                need(kind == header_kind and row["cap"] == cap and task_key(source) == task
                     and row["path"] in (path, "flow2" if path == "flow_w2" else path)
                     and not row.get("link_test") and (not g or row["identity"] == identity),
                     "formal_header_mismatch")
                need(type(row.get("mask_id")) is int and row["mask_id"] >= 0
                     and (g or row.get("tape_source") == "block_tape"),
                     "unregistered_block_codec", "unsupported")
                if not g and path == "uniform":
                    need(row.get("gate_policy") == "full_pre_head_v1",
                         "uncertified_uniform_gate_policy", "unsupported")
                replay = tape_audit.BlockReplay(row["mask_id"])
                continue
            need(terminal is None, "records_after_footer")
            if kind == end_kind:
                terminal = row
                continue
            if not g and kind == "source":
                continue
            need(kind == "decision", "unexpected_row_kind")
            ordinal = all_counts["mother_decision_rows"]
            need(row["index" if g else "decision"] == ordinal, "noncontiguous_decisions")
            all_counts["mother_decision_rows"] += 1
            if offers is not None:
                q = next(offers)
                f, used = check_uniform_offer(model, row, q)
                all_counts.update({f"uniform_offer_{q}": 1, "uniform_billed_f": f, "uniform_billed_q": used})
            if not g:
                need(row["index"] == task[0] and row["path"] == header["path"], "llada_decision_identity")
                bill = row["mother"]
                need(nums(bill["F"], bill["Q"]) and bill["F"] > 0 and bill["Q"] > 0,
                     "invalid_mother_bill")
                mother.update(F=bill["F"], Q=bill["Q"])
                if row.get("terminal") or row.get("skip"):
                    need(not row.get("scan") and not row.get("menu")
                         and not row.get("shared_physical_calls") and not row.get("block_tape"),
                         "non_anchor_carries_probes")
                    all_counts["terminal_decision_rows" if row.get("terminal") else "skipped_decision_rows"] += 1
                    previous_head = None
                    continue
                errors = llada_joint_audit.issues(row, header["prompt_rows"], cap, previous_head)
                if llada_joint_audit.clipped_padding_signal(row, header["prompt_rows"], cap, previous_head):
                    all_counts["ineligible_native_padding_signals"] += 1
                if path == "uniform" and header.get("gate_policy") == "full_pre_head_v1":
                    errors += llada_joint_audit.uniform_gate_issues(row, header["prompt_rows"], cap, previous_head)
                if errors:
                    raise ReceiptError(errors[0])
                gate = row.get("gate") or {}
                if header.get("gate_policy") == "full_pre_head_v1":
                    all_counts["certified_gate_policy_states"] += 1
                    all_counts["gate_observation_f"] += gate.get("observation_F", 0)
                    all_counts["gate_observation_q"] += gate.get("observation_Q", 0)
                    if gate.get("context") == "full_reference" and gate.get("mother_fired") is not None:
                        all_counts["paired_sparse_gate_decisions"] += 1
                        all_counts["paired_sparse_gate_flips"] += gate["mother_fired"] != gate["fired"]
                previous_head = llada_joint_audit.head_mark(row)
            arms, values = (gemma_decision(row, replay) if g else
                            llada_decision(row, replay, header["prompt_rows"], cap))
            if state_support:
                cells[support.cell(model, row, header.get("prompt_rows"), cap)] += 1
            batch = read_groups(model, row, arms)
            need(batch["useful_rows"] == sum(a["decoder_q"] for a in values.values()),
                 "shared_useful_rows_differ_from_arm_decoder_q")
            physical.update(batch)
            all_counts.update(states=1, arms=len(arms))
            for q, v in values.items():
                by_q[q].update(states=1, arms=1)
                add_metrics(by_q[q], v)
            base = BASE[model][-1]
            if 2*base in values:
                paired_base.update(states=1, arms=1)
                add_metrics(paired_base, values[base])
                lo, hi = values[base].get("dN"), values[2*base].get("dN")
                if lo is not None and hi is not None:
                    delivery["more" if hi > lo else "less" if hi < lo else "equal"] += 1
                    delivery["both_zero"] += int(lo == hi == 0)
    need(terminal is not None, "missing_terminal", "unfinished")
    need(not terminal.get("link_test") and terminal["path"] == header["path"]
         and terminal["decisions"] == all_counts["mother_decision_rows"], "invalid_footer")
    if g:
        ids = terminal["output_ids"]
        reason, N, correct = terminal["reason"], terminal["final_non_special"], terminal["score"]
        gen_len = len(ids)
        need(terminal["terminal"] is True and terminal["output_ids_sha256"] == gemma_audit.digest(ids)
             and gemma_audit.valid_bill(terminal["mother_bill"]), "gemma_terminal_bill_or_hash")
        mother.update(terminal["mother_bill"])
        if offers is not None:
            # The Gemma terminal stores cumulative work but not its own offer.
            # Reconcile the residual bill; never count an RNG prediction as an observation.
            f = mother["decoder_f"]-all_counts["uniform_billed_f"]
            used = mother["decoder_q"]-all_counts["uniform_billed_q"]
            need(f > 0 and 0 < used <= f*next(offers), "uniform_terminal_work_outside_seed_budget")
            all_counts.update(uniform_unrecorded_terminal=1, uniform_terminal_f=f, uniform_terminal_q=used)
    else:
        need(terminal["done"] is True and type(terminal["eos"]) is bool
             and isinstance(terminal["output_sha256"], str)
             and len(terminal["output_sha256"]) == 64
             and mother["F"] == terminal["F"] and mother["Q"] == terminal["Q"]
             and all_counts["terminal_decision_rows"] == 1, "llada_terminal_bill_or_hash")
        reason, N, correct = ("eos" if terminal["eos"] else "cap"), terminal["N"], terminal["score"]["correct"]
        gen_len = terminal["gen_len"]
    need(reason in ("eos", "cap") and nums(N, gen_len) and N <= gen_len <= cap
         and (gen_len == cap if reason == "cap" else gen_len > 0) and type(correct) is bool,
         "invalid_terminal_measurements")
    generation_f = mother["decoder_f"] + mother["encoder_f"] if g else mother["F"]
    need(type(generation_f) is int and generation_f > 0, "no_generation_forward")
    wall_s = terminal.get("wall_s")
    need(wall_s is None or (type(wall_s) in (int, float) and math.isfinite(wall_s) and wall_s >= 0),
         "invalid_path_wall_seconds")
    try:
        tape = tape_audit.audit(candidate)
    except (ValueError, TypeError, KeyError, OSError):
        raise ReceiptError("block_tape_audit_failed") from None
    final = candidate.stat()
    need((stat.st_ino, stat.st_size, stat.st_mtime_ns) == (final.st_ino, final.st_size, final.st_mtime_ns),
         "file_changed_during_read", "unfinished")
    need(tape["anchors"] == all_counts["states"], "tape_state_denominator_mismatch")
    return dict(counts=all_counts, by_q=by_q, paired_base=paired_base, delivery=delivery,
                batch=physical, tape=tape, mother=mother, cells=cells,
                terminal=Counter(paths=1, correct=int(correct), output_non_special=N, output_length=gen_len),
                generation_f=generation_f, path_wall_s=wall_s,
                reason=reason, digest=digest.hexdigest())


def partial(candidates):
    return any(any(p.parent.glob(p.name+".partial*")) or p.with_name(p.name+".error").exists()
               for p, _ in candidates)


def arm_totals(c):
    return dict(states=c["states"], arms=c["arms"], metrics={
        k: dict(total=c[k] if c[k+"_measured"] else None, measured_arms=c[k+"_measured"],
                missing_arms=c["arms"]-c[k+"_measured"]) for k in METRICS})


def fold(rows, model, expected, state_support=False):
    cov, why, counts, physical, mother, tape = (Counter() for _ in range(6))
    out, by_q = defaultdict(Counter), defaultdict(Counter)
    paired_base, delivery = Counter(), Counter()
    paired_questions = 0
    for status, reason, r in rows:
        cov[status] += 1
        if reason:
            why[reason] += 1
        if r:
            counts.update(r["counts"])
            physical.update(r["batch"])
            mother.update(r["mother"])
            tape.update(r["tape"])
            out[r["reason"]].update(r["terminal"])
            for q, v in r["by_q"].items():
                by_q[q].update(v)
            paired_base.update(r["paired_base"])
            delivery.update(r["delivery"])
            paired_questions += int(r["paired_base"]["states"] > 0)
    base = BASE[model][-1]
    metrics = {str(q): arm_totals(by_q[q]) for q in (*BASE[model], 2*base)}
    pairs = paired_base["states"]
    need(pairs == by_q[2*base]["states"], "unpaired_2b_decision")
    extra = {}
    completed = [r for _, _, r in rows if r is not None]
    gen_f = sum(r["generation_f"] for r in completed)
    non_special = sum(r["terminal"]["output_non_special"] for r in completed)
    correct = sum(r["terminal"]["correct"] for r in completed)
    timers = [r["path_wall_s"] for r in completed if r["path_wall_s"] is not None]
    extra["mother_request_metrics"] = dict(completed=len(completed), correct=correct, generation_f=gen_f,
        non_special_tokens=non_special, request_mean_tpf=(math.fsum(
            r["terminal"]["output_non_special"]/r["generation_f"] for r in completed
            )/len(completed) if completed else None),
        pooled_tpf=non_special/gen_f if gen_f else None,
        timed_paths=len(timers), sum_recorded_path_wall_s=math.fsum(timers) if timers else None)
    measured_offers = {str(q): counts[f"uniform_offer_{q}"] for q in BASE[model]}
    if sum(measured_offers.values()) or counts["uniform_unrecorded_terminal"]:
        extra["uniform_mother_offers"] = dict(observed=measured_offers,
            unrecorded_terminal_offers=counts["uniform_unrecorded_terminal"],
            decoder_f_on_unrecorded_terminal=counts["uniform_terminal_f"],
            decoder_q_on_unrecorded_terminal=counts["uniform_terminal_q"])
    if state_support:
        extra["state_support"] = support.fold(r["cells"] for _, _, r in rows if r is not None)
        need(extra["state_support"]["anchors"] == counts["states"], "state_support_denominator")
    return dict(**extra, expected_paths=expected, coverage={k: cov[k] for k in STATUSES},
                full_structural_coverage=cov["complete"] == expected, exclusions=why,
                states=counts["states"], arms=counts["arms"],
                mother_decision_rows=counts["mother_decision_rows"],
                skipped_decision_rows=counts["skipped_decision_rows"],
                output={k: {m: out[k][m] for m in ("paths", "correct", "output_non_special", "output_length")}
                        for k in ("eos", "cap")},
                by_q=metrics, mother_work=mother or None, decoder_batch_work=physical or None,
                same_state_b_vs_2b=dict(anchors=pairs, questions=paired_questions,
                    by_q={str(base): arm_totals(paired_base), str(2*base): metrics[str(2*base)]},
                    two_b_delivery_vs_b={**{k: delivery[k] for k in ("more", "equal", "less", "both_zero")},
                        "missing": pairs-sum(delivery[k] for k in ("more", "equal", "less"))}),
                gate_observations=(dict(states=counts["certified_gate_policy_states"],
                    extra_f=counts["gate_observation_f"], extra_q=counts["gate_observation_q"],
                    paired_sparse=counts["paired_sparse_gate_decisions"], flips=counts["paired_sparse_gate_flips"])
                    if counts["certified_gate_policy_states"] else None),
                ineligible_native_padding_signals=(counts["ineligible_native_padding_signals"]
                    if model == "llada21" and counts["states"] else None),
                compact_tape=dict(tape) if cov["complete"] else None)


def complete_for(model, data):
    exclusions = set(data["root_exclusions"])
    if not data["full_structural_coverage"] or set(data["paths"]) != set(PATHS):
        return False
    required = METRICS if model == "gemma" else ("dN", "m2t", "t2t", "decoder_f", "decoder_q")
    for path in data["paths"].values():
        group = path["full90"]
        if group["skipped_decision_rows"] or any(
                arm["metrics"][k]["missing_arms"] for arm in group["by_q"].values() for k in required):
            return False
    if model == "llada21":
        # A deliberately quarantined path is allowed only with every question
        # supplied exactly once by another, independently verified receipt.
        return not exclusions - {"invalidated_llada_path"}
    return (not exclusions
            and 0 < data["registered_shards"] == data["declared_closed_shards"]
            and data["shard_assignments"] == len(PATHS)*90)


def summarize(registration, model_roots, samples=None, *, state_support=False):
    panel, old, sample_hash, cohort_manifests = membership(samples)
    reg, reg_hash = read(registration)
    need(reg["protocol"] == PROTOCOL and reg["samples_sha256"] == sample_hash, "not_formal_registration")
    models, digests = {}, {}
    for model, roots in model_roots.items():
        registered = reg["models"][model]
        need(registered["max_new_tokens"] == CAPS[model] and set(registered["paths"]) == set(PATHS)
             and registered["expected_paths"] == len(panel)*len(PATHS), "wrong_model_registration")
        files, root_reasons, manifests, assignment = inventories(model, roots, panel, sample_hash)
        paths, included = {}, []
        cells_by_path = {p: {} for p in PATHS}
        for path in PATHS:
            results = []
            for i, task in sorted(panel.items()):
                choices = files[i, path]
                found = [(p, identity) for p, identity in choices if p.is_file()]
                if len(found) > 1:
                    result = ("duplicate", "multiple_formal_candidates", None)
                elif not found:
                    result = (("unfinished", "partial_or_error_file", None) if partial(choices)
                              else ("missing", None, None))
                else:
                    p, identity = found[0]
                    try:
                        r = profile(model, path, p, task, identity, state_support=state_support)
                        if state_support:
                            cells_by_path[path][i] = r["cells"]
                        included.append((i, path, r["digest"]))
                        result = ("complete", None, r)
                    except ReceiptError as exc:
                        result = (exc.status, exc.reason, None)
                    except (ValueError, KeyError, TypeError, IndexError, OSError):
                        result = ("rejected", "malformed_receipt", None)
                results.append((task in old, result))
            paths[path] = dict(full90=fold([r for _, r in results], model, len(panel), state_support),
                               original30=fold([r for original, r in results if original], model, len(old), state_support))
        models[model] = dict(cap=CAPS[model], paths=paths, root_exclusions=root_reasons,
                             registered_shards=len(manifests), declared_closed_shards=sum(ok for _, ok in manifests),
                             shard_assignments=len(assignment), included_paths=len(included),
                             full_structural_coverage=len(included) == len(panel)*len(PATHS),
                             external_numeric_gpu_qualification="not_inferred_by_reducer")
        if state_support:
            comparisons, joint_support = {}, {}
            for name, ids in (("full90", set(panel)), ("original30", {t[0] for t in old})):
                cases = {p: {i: cells for i, cells in by_i.items() if i in ids}
                         for p, by_i in cells_by_path.items()}
                comparisons[name] = {ref: {target: support.paired(cases[ref], cases[target])
                                           for target in PATHS if target != ref} for ref in PATHS}
                joint_support[name] = support.joint(cases)
            models[model]["paired_state_support"] = comparisons
            models[model]["three_path_state_support"] = joint_support
        digests[model] = seal(dict(registration=reg_hash, manifests=sorted(manifests), included=included))
    report = dict(schema="response90-summary-v1", protocol=PROTOCOL, registration_sha256=reg_hash,
                  samples_sha256=sample_hash, cohort_manifests_sha256=cohort_manifests,
                  source_data_sha256=digests, models=models,
                  measurement_notes=[
                      "Only complete, structurally audited registered paths enter totals; missing and excluded paths are not zero observations.",
                      "dN is recorded non-special first-step delivery only; raw Gemma token-length changes are not dN.",
                      "LLaDA encoder work is absent unless separately recorded. Batch totals count only decoder groups, once per anchor and group, not once per arm.",
                      "Tape encoded bytes count ASCII packets only, excluding JSON keys, quotes, separators and transfer compression.",
                      "Coverage and structural reconciliation do not certify numerical equality, GPU qualification, or missing off-record work."
                  ])
    report["summary_sha256"] = seal(report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registration", type=Path, required=True)
    p.add_argument("--samples", type=Path, help="optionally reverify the registered raw panel on its archive host")
    for model in CAPS:
        p.add_argument("--"+model, type=Path, action="append", default=[])
    p.add_argument("--require-complete", action="store_true")
    p.add_argument("--state-support", action="store_true",
                   help="include anchor and distinct question counts by observed pre-decision state")
    args = p.parse_args()
    roots = {model: getattr(args, model) for model in CAPS if getattr(args, model)}
    if not roots:
        p.error("give --llada21 on n32 or --gemma on n164")
    try:
        report = summarize(args.registration, roots, args.samples, state_support=args.state_support)
    except (ReceiptError, KeyError, TypeError, ValueError, OSError):
        p.error("registration or frozen cohort metadata failed verification")
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return int(args.require_complete and not all(complete_for(model, m)
                                                 for model, m in report["models"].items()))


if __name__ == "__main__":
    raise SystemExit(main())
