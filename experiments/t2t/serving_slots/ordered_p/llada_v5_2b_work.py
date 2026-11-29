"""Replay the sealed v5 .85 Q64 and frozen W2 work; never run inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from bdlm_serving.evaluation.frozen90 import load_tasks
from experiments.t2t.serving_slots.ordered_p import llada_2b_work as work
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import CAP, PROTOCOL, audit, digest, require

V5_SHA = "024d9949f71c9af7dc087becfdbbad77e02eb9f95cbb8f5e80d3c91dba33e038"
W2_SHA = "3569a3fc7485afd4659dc63c5456e0a5b03b15ed775abc862f5617a3debac8ce"
W2_REG = "a2561d031948307b04f29b95ed9893d7f8fb309c26ba538d8d4dbe03698eb97b"
PACKED_SHA = "7445d6865bfd9199795be8535546a49e1f9452f4a8b900e10317d5c6256b74ac"
W2_ARMS = ("flow_w2", "active_w2")
COUNTERS = (
    "cases", "F", "decoder_Q", "head_Q", "successor_Q", "unopened_padding_Q", "full64_F",
    "joint_F", "joint_F_no_successor_write", "joint_F_no_successor_update_eligible",
    "joint_F_eligible_no_successor_write", "joint_F_head_only_write",
    "joint_F_neither_write", "successor_admissions", "successor_edits", "successor_revocations",
    "successor_Q_beyond_final", "output_id_positions", "output_once_written_as_successor",
    "output_equal_at_last_successor_write", "output_carried_no_head_rewrite",
    "successor_written_positions_outside_output",
)
V5_EXTRA = ("successor_sampled_Q", "successor_paid_dirty_Q", "discarded_tail_Q")


def sha(raw):
    return sha256(raw).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or sha(raw) == expected, f"Hash mismatch: {path}")
    return json.loads(raw)


def note_joint(c, tail_writes, head_writes, eligible):
    require(not tail_writes or eligible, "Successor wrote without update eligibility")
    c.update(joint_F=1, joint_F_no_successor_write=not tail_writes,
             joint_F_no_successor_update_eligible=not eligible,
             joint_F_eligible_no_successor_write=eligible and not tail_writes,
             joint_F_head_only_write=head_writes and not tail_writes,
             joint_F_neither_write=not head_writes and not tail_writes)


def v5_account(row, mask, eos):
    origin, ids = row["origin"], row["output_ids"]
    audit(row, origin, CAP, mask, eos)
    require(not row["failure"], "No delivered IDs on a failed sealed case")
    state, tail_state, changed_as_head = {}, {}, set()
    c = Counter(discarded_tail_Q=row["discarded_tail_Q"])
    delivered_end = origin + len(ids)
    for e in row["trace"]:
        h, t = set(e["head_rows"]), set(e["tail_rows"])
        w = set()
        c.update(F=1, decoder_Q=e["q"], head_Q=len(h), successor_Q=len(t), full64_F=e["q"] == 64,
                 successor_sampled_Q=len(t.intersection(e["sampled"])),
                 successor_paid_dirty_Q=len(t.intersection(e["dirty_paid"])),
                 successor_Q_beyond_final=sum(p >= delivered_end for p in t))
        for p, old, new in e["updates"]:
            require(p in h | t and state.get(p, mask) == old and old != new, "Invalid token write")
            state[p] = new
            w.add(p)
            if p in t:
                tail_state[p] = new
                c["successor_admissions" if old == mask else
                  "successor_revocations" if new == mask else "successor_edits"] += 1
            elif p in tail_state:
                changed_as_head.add(p)
        if t:
            note_joint(c, bool(t & w), bool(h & w), bool(t.intersection(e["sampled"])))
    require([state.get(p, mask) for p in range(origin, delivered_end)] == ids
            and (c["F"], c["decoder_Q"], c["joint_F"], c["successor_Q"])
            == (row["F"], row["Q"], row["joint_F"], row["tail_Q"])
            and c["decoder_Q"] == c["head_Q"] + c["successor_Q"], "v5 output/work mismatch")
    return work.carry(c, origin, ids, tail_state, changed_as_head)


def v5_rows(root, tasks):
    compact = read(root/"compact-verified.json", V5_SHA)
    raw = (root/"run.log").read_bytes()
    require(compact["status"] == "complete" and compact["verified_count"] == 90
            and (compact["protocol"], compact["q"], compact["m2t"], compact["t2t"], compact["p"])
            == (PROTOCOL, 64, .85, .50, [1, 8])
            and compact["frozen_samples"] == work.s.SAMPLE_SHA
            and sha(raw) == compact["run_log_sha256"]
            and (root/"exit").read_text().split() == ["0", "0"], "Not the sealed .85 v5 endpoint")
    stack = None
    rows, hashes, by = [], [], {}
    complete = False
    for line in raw.splitlines():
        if not line.startswith(b'{"kind":'):
            continue
        row = json.loads(line)
        kind = row.pop("kind")
        require(not complete, "Rows after v5 terminal marker")
        if kind == "qualification":
            require(stack is None and row["qualification_sha256"] == compact["qualification_sha256"]
                    and row["physical"] == compact["physical_gate"]
                    and row["stack"]["source"] == compact["source"], "Qualification drift")
            stack = row["stack"]
        elif kind == "case":
            i = len(rows)
            require(stack is not None and i < 90 and all(row[k] == tasks[i][k] for k in work.audit.ID)
                    and row["input_sha256"] == stack["inputs"][i]
                    and row.pop("qualification_sha256") == compact["qualification_sha256"],
                    "Unpaired v5 task")
            expected = row.pop("case_sha256")
            # Restore the runtime integer keys before canonical JSON sorting.
            ordered = dict(row, retirement_F={int(k): v for k, v in row["retirement_F"].items()})
            require(digest(ordered) == expected, "v5 case digest mismatch")
            c = v5_account(row, stack["mask_id"], stack["eos_id"])
            rows.append((row["input_sha256"], row["origin"]))
            hashes.append(expected)
            aggregate(by, row, c)
        elif kind == "complete":
            require(len(rows) == 90 and row["cases"] == hashes
                    and row["qualification_sha256"] == compact["qualification_sha256"],
                    "Wrong v5 terminal marker")
            complete = True
        else:
            require(kind in ("preflight", "physical_gate", "witness_ineligible"), "Unknown v5 record")
    require(complete and len(rows) == 90, "Incomplete v5 panel")
    return compact, rows, by


def verify_w2_widths(r, m):
    calls, ev, ticks = r["calls"], r["events"], r["ticks"]
    widths = [c["physical_rows"] for c in calls]
    require(len(widths) == len(ev) == len(ticks)+1 and len(r["layers"]) == 20
            and all(tape == widths for tape in r["layers"])
            and widths == [e["q_tokens"] for e in ev] == [c["rows"] for c in calls]
            and all(c["batch"] == 1 for c in calls) and ev[0]["phase"] == "prefill"
            and widths[0] == m["prefill_Q"] == max(32, len(r["prompt_ids"])//32*32),
            "W2 native QKV width tape mismatch")
    for t, e, c in zip(ticks, ev[1:], calls[1:]):
        n = t["open"]
        w = 64 if r["arm"] == "flow_w2" else 32*n
        require(n in (1, 2) and w == t["written_KV"] == t["physical_width"]
                == e["q_tokens"] == c["physical_rows"] and e["phase"] == "flowblock_packed"
                and e["physical_forwards"] == 1
                and e["absolute_positions"][:32*n] == list(range(t["head"], t["head"]+32*n))
                and e["kv_length"] == c["kv_rows"], "W2 decoder projection/positions")
    one = sum(t["open"] == 1 for t in ticks)
    require(m["F"] == len(ticks) and m["Q"] == sum(widths[1:])
            and (m["one"], m["two"]) == (one, len(ticks)-one), "W2 compact bill mismatch")
    official, = r["official"]
    require(official["spawn_signal"] == "acceptance_ratio"
            and official["spawn_threshold"] == .8 and official["window_size"] == 2
            and official["block_length"] == 32
            and official["total_forward_calls"] == official["steps"] == len(ticks),
            "Wrong stock W2 policy")


def w2_account(r, m):
    verify_w2_widths(r, m)
    c = work.stock_account(r)
    c.update(decoder_Q=m["Q"], full64_F=sum(t["physical_width"] == 64 for t in r["ticks"]))
    extra = Counter()
    for tick in r["ticks"]:
        if tick["open"] != 2:
            continue
        head, tail = tick["slots"]
        # Flow computes top-1 even for finished slots. This counts eligibility
        # to write, not whether its top-1 kernel physically evaluated the row.
        eligible = not tail["fin0"] and (156895 in tail["ids"] or tail["pe0"]+1 <= 16)
        note_joint(extra, tail["ids"] != tail["new"], head["ids"] != head["new"], eligible)
    for key in ("joint_F", "joint_F_no_successor_write"):
        require(c[key] == extra.pop(key), "W2 stock replay and derived counts disagree")
    c.update(extra)
    require(c["decoder_Q"] == c["head_Q"] + c["successor_Q"] + c["unopened_padding_Q"]
            and c["F"] == m["F"] and c["joint_F"] == m["two"], "W2 work reconciliation")
    return c


def w2_rows(root, tasks, stock_refs, v5):
    raw = (root/"compact.ndjson").read_bytes()
    require(sha(raw) == W2_SHA, "Unknown W2 source ledger")
    registration = read(root/"registration.json", W2_REG)
    require(registration["samples_sha256"] == work.s.SAMPLE_SHA, "Wrong W2 sample set")
    by = {arm: {} for arm in W2_ARMS}
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        i = row["index"]
        require(0 <= i < 90 and i not in seen and row["fresh_matches_archive"] and row["reg"] == W2_REG
                and all(row[k] == tasks[i][k] for k in work.audit.ID)
                and (row["prompt_sha256"], row["prompt_len"]) == v5[i], "Unpaired W2 prompt/case")
        seen.add(i)
        for arm in W2_ARMS:
            r = read(root/f"{i:02}-{arm}.json")
            m = row[arm]
            require(r["arm"] == arm and all(r[k] == row[k] for k in work.audit.ID)
                    and work.audit.ids_hash(r["prompt_ids"]) == row["prompt_sha256"]
                    and work.audit.ids_hash(r["output_ids"]) == m["ids_sha256"]
                    and r["cap"] == CAP and r["remaining_masks"] == 0
                    and r["N"] == m["N"] and r["eos"] == m["eos"], "Wrong W2 raw case/IDs")
            if arm == "flow_w2":
                b = stock_refs[i]
                require(row["prompt_sha256"] == b["prompt_sha256"]
                        and r["output_ids"] == b["ids"] and m["F"] == b["F"] and m["Q"] == b["decoder_Q"]
                        and m["correct"] == b["correct"] and m["N"] == b["N"], "Wrong W2 reference")
            aggregate(by[arm], row, w2_account(r, m))
    require(seen == set(range(90)), "Incomplete W2 panel")
    return by


def reference_arms(data):
    # Reuse the existing frozen stock bill validator. This needs only the W2
    # receipt and original ledger, not a re-verification of the native Q32 run.
    tasks = load_tasks(data/"samples.json")
    ledger = read(data/"fixed-family-reference-case-ledger-v1.json", work.audit.LEDGER_SHA)
    ref = data/"llada21-reference90-wave"
    require(ledger["samples"] == work.s.SAMPLE_SHA
            and read(ref/"run.json")["samples_sha256"] == work.s.SAMPLE_SHA
            and read(ref/"complete-flow_w2.json") == dict(requests=90, policy="flow_w2"),
            "Wrong original W2 reference")
    items = ledger["arms"]["llada21:flow_w2"]["items"]
    require(len(tasks) == len(items) == 90, "Incomplete original W2 reference")
    rows = []
    for i, (task, item) in enumerate(zip(tasks, items)):
        r = read(ref/f"{i:02}-flow_w2.json")
        b = work.audit.baseline_row("llada21", 64, task, item, r, "flow_w2")
        rows.append(dict(b, ids=r["output_ids"], prompt_sha256=work.audit.ids_hash(r["prompt_ids"])))
    return tasks, rows


def aggregate(by, row, counts):
    for name in ("full90", "original30" if row["index"] < 30 else "new60", row["dataset"]):
        by.setdefault(name, Counter()).update(counts)


def cohorts(by, extra=()):
    out = {}
    for name, c in by.items():
        require(c["cases"] == (90 if name == "full90" else 60 if name == "new60" else 30)
                and c["joint_F_no_successor_write"] ==
                c["joint_F_no_successor_update_eligible"] + c["joint_F_eligible_no_successor_write"]
                == c["joint_F_head_only_write"] + c["joint_F_neither_write"]
                and c["output_carried_no_head_rewrite"] <= c["output_equal_at_last_successor_write"]
                <= c["output_once_written_as_successor"], f"Inconsistent cohort {name}")
        out[name] = {k: c[k] for k in COUNTERS + extra}
    return out


def run(root, data):
    tasks, refs = reference_arms(data)
    compact, ids, v5 = v5_rows(root, tasks)
    w2_root = root.parent.parent/"llada-flow-active-w2-h4-v1"
    w2 = w2_rows(w2_root, tasks, refs, ids)
    all90 = v5["full90"]
    measured = compact["cohorts"]["all90"]
    require(all90["full64_F"] == measured["full64_F"] and all90["joint_F"] == measured["joint_F"]
            and all90["successor_Q"] == measured["tail_Q"] and all90["decoder_Q"] == measured["Q"],
            "v5 physical accounting differs from seal")
    return dict(
        schema="llada-v5-2b-work-v1", status="verified", matches=90, frozen_samples=work.s.SAMPLE_SHA,
        sources=dict(v5_archive=str(root), v5_compact_sha256=V5_SHA,
                     v5_stream_sha256=compact["run_log_sha256"], w2_archive=str(w2_root),
                     w2_compact_sha256=W2_SHA, w2_registration_sha256=W2_REG,
                     w2_packed_source_sha256=PACKED_SHA),
        definitions=dict(
            successor_Q="live successor rows only; unopened W2 padding is separate",
            output_carried_no_head_rewrite="delivered position last written while successor and never rewritten as head",
            output_id_positions="delivered token ID positions including special IDs",
            successor_Q_beyond_final="live successor row positions at or past end of delivered IDs",
            update_eligible="v5: successor rows passed to sampler; W2: active successor not finished or post-edit-exhausted",
            no_write="no successor token ID changed; the call still bills all physical rows/KV writes",
        ),
        arms=dict(v5_q64_85=cohorts(v5, V5_EXTRA), **{k: cohorts(v) for k, v in w2.items()}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("v5", type=Path)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.v5, args.data), sort_keys=True, separators=(",", ":"), allow_nan=False))
