"""Track witnessed early successor IDs against the *same W2 mother's* final sequence."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tools.response90_empirical import SEALED, summary


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def score_positions(first, ids, eos):
    """Use physical output offsets, not a string search; score each witnessed position once."""
    groups = defaultdict(Counter)
    for p, (token, source) in first.items():
        check(p >= 0, "prompt position in early work")
        if p >= len(ids):
            check(eos, "outside cap without EOS")
            outcome = "beyond_eos"
        elif eos and p == len(ids)-1:
            outcome = "final_eos_same" if token == ids[p] else "final_eos_changed"
        else:
            outcome = "same" if token == ids[p] else "changed"
        for k in ("all", source):
            groups[k].update({"positions": 1, outcome: 1})
    return groups


def missing_positions(unframed, witnessed, before_stop):
    missing = unframed.difference(witnessed)
    return dict(possible_unwitnessed_positions=len(missing),
                possible_unwitnessed_before_stop=sum(p < before_stop for p in missing))


class LLaDA:
    def __init__(self, h):
        self.origin, self.mask = h["prompt_rows"], h["mask_id"]
        self.ids = [self.mask]*h["cap"]
        self.first, self.stats = {}, Counter()

    def observe(self, row):
        m = row["mother"]
        h = m["physical_positions"][0]
        live = m["active_blocks_before"]
        check(live in (1, 2), "invalid W2 width")
        self.stats["joint_ticks"] += live == 2
        for p, old, new in m["updates"]:
            j = p-self.origin
            check(0 <= j < len(self.ids) and self.ids[j] == old and h <= p < h+32*live,
                  "unreplayable mother update")
            self.ids[j] = new
            if p >= h+32 and old == self.mask and new != self.mask:
                self.first.setdefault(j, (new, "tail_write"))

    def finish(self, t):
        ids = self.ids[:t["tokens"]]
        check(len(ids) == t["gen_len"] and sha256(str(ids).encode()).hexdigest() == t["output_sha256"],
              "replayed LLaDA output differs from sealed final IDs")
        return score_positions(self.first, ids, t["eos"])


class Gemma:
    def __init__(self, h):
        self.tape = summary.tape_audit.BlockReplay(h["mask_id"])
        self.cap = h["cap"]
        self.first, self.stats = {}, Counter()
        self.origin = self.prev_tail = None
        self.unframed = set()

    def missing_tail(self):
        self.stats["joint_ticks_without_post_frame"] += 1
        lo = self.prev_tail-self.origin
        check(0 <= lo and lo+256 <= self.cap, "unframed successor outside output cap")
        self.unframed.update(range(lo, lo+256))

    def observe(self, row):
        state = row["state"]
        head = state["head"]
        origin = head["start"]-256*head["ordinal"]
        check(origin >= 0 and (self.origin is None or self.origin == origin), "shifted prompt origin")
        self.origin = origin
        frames = {role: self.tape.read(packet, role) for role, packet in row["block_tape"].items()}
        current_tail = state["tail"]["start"] if state["tail"] is not None else None
        check(set(frames) == ({"head", "tail"} if current_tail is not None else {"head"}),
              "missing or unexpected role")
        for role, (start, ids, flags) in frames.items():
            check(start == state[role]["start"] and len(ids) == 256 and flags[0] is not None
                  and bin(flags[0]).count("1") == 256-state[role]["M"], "bad W2 block frame")
        if current_tail is not None:
            check(current_tail == head["start"]+256, "nonadjacent W2 blocks")
        if self.prev_tail is not None:
            self.stats["joint_ticks"] += 1
            if self.prev_tail == head["start"]:
                role, source = "head", "promotion_frame"
            elif self.prev_tail == current_tail:
                role, source = "tail", "resident_frame"
            else:
                check(self.prev_tail < head["start"], "unexplained lost successor")
                role = None  # Both blocks retired in one tick, before another snapshot.
            if role is None:
                self.missing_tail()
            else:
                start, ids, flags = frames[role]
                for j, token in enumerate(ids):
                    if flags[0] >> j & 1:
                        self.first.setdefault(start-origin+j, (token, source))
        if current_tail is not None and current_tail != self.prev_tail:
            check(frames["tail"][2][0] == 0, "new successor already sampled before admission")
        self.prev_tail = current_tail

    def finish(self, t):
        if self.prev_tail is not None:
            self.stats["joint_ticks"] += 1
            self.missing_tail()
        ids = t["output_ids"]
        check(summary.gemma_audit.digest(ids) == t["output_ids_sha256"], "Gemma final ID hash mismatch")
        eos = set(t["eos_token_ids"])
        check(ids and len(ids) <= self.cap and not any(tok in eos for tok in ids[:-1])
              and (ids[-1] in eos) == (t["reason"] == "eos"), "invalid final EOS boundary")
        ends_eos = ids[-1] in eos
        self.stats.update(missing_positions(self.unframed, self.first, len(ids)-int(ends_eos)))
        return score_positions(self.first, ids, ends_eos)


def read_path(model, name, expected, panel):
    g = model == "gemma"
    digest = sha256()
    term = None
    with name.open("rb") as f:
        raw = next(f)
        digest.update(raw)
        h = json.loads(raw)
        task = summary.task_key(h.get("task", h))
        path = h["path"]
        check(h["kind"] == ("header" if g else "start") and task == panel[task[0]], "wrong path identity")
        w2 = path == ("flow_w2" if g else "flow2")
        check(w2 or path == "native", "unexpected mother policy")
        observer = (Gemma(h) if g else LLaDA(h)) if w2 else None
        n = 0
        for raw in f:
            digest.update(raw)
            row = json.loads(raw)
            check(term is None, "row after terminal")
            if row["kind"] == ("terminal" if g else "end"):
                term = row
            elif row["kind"] == "decision":
                check(row["index" if g else "decision"] == n, "missing decision")
                n += 1
                if observer:
                    observer.observe(row)
            else:
                check(not g and row["kind"] == "source", "unexpected record")
    check(digest.hexdigest() == expected and term is not None and term["decisions"] == n,
          "changed or incomplete receipt")
    if g:
        bill = term["mother_bill"]
        F, N, correct = bill["decoder_f"]+bill["encoder_f"], term["final_non_special"], term["score"]
    else:
        F, N, correct = term["F"], term["N"], term["score"]["correct"]
    check(F > 0 and N >= 0 and type(correct) is bool, "invalid complete-request bill")
    result = dict(F=F, N=N, correct=int(correct))
    if observer:
        result.update(retention=observer.finish(term), coverage=observer.stats)
    return task, ("w2" if w2 else "native"), result


def group(pairs):
    by_source, coverage, req = defaultdict(Counter), Counter(), Counter()
    per_question = []
    for item in pairs:
        native, w2 = item["native"], item["w2"]
        coverage.update(w2["coverage"])
        for source, counts in w2["retention"].items():
            by_source[source].update(counts)
        a = w2["retention"].get("all", {})
        if a.get("positions", 0):
            per_question.append(a.get("same", 0)/a["positions"])
        for name, run in item.items():
            for k in ("F", "N", "correct"):
                req[name+"_"+k] += run[k]
            req[name+"_sum_tpf"] += run["N"]/run["F"]
        for k in ("F", "correct"):
            d = w2[k]-native[k]
            req["w2_"+k+("_more" if d > 0 else "_less" if d < 0 else "_equal")] += 1
    known = by_source["all"]["positions"]
    same = by_source["all"]["same"]
    possible = coverage["possible_unwitnessed_positions"]
    inside = coverage["possible_unwitnessed_before_stop"]
    # Extremes: every unknown was first accepted but none matched; or only in-range
    # unknowns were accepted and all matched. Do not assume missingness is random.
    retention_bounds = dict(lower=same/(known+possible) if known+possible else None,
                            upper=(same+inside)/(known+inside) if known+inside else None)
    return dict(questions=len(pairs), questions_with_witness=len(per_question), outcomes=by_source,
                pooled_same_fraction_bounds=retention_bounds,
                mean_question_same_per_witness=sum(per_question)/len(per_question) if per_question else None,
                coverage=coverage, request=req)


def census(model, root, manifest):
    blob = manifest.read_bytes()
    check(sha256(blob).hexdigest() == SEALED[model], "wrong manifest")
    panel, old, _, _ = summary.membership()
    cases = defaultdict(dict)
    for line in blob.decode().splitlines():
        digest, rel = line.split("  ", 1)
        if "uniform" in Path(rel).parts or rel.endswith("-uniform.jsonl"):
            continue
        task, policy, result = read_path(model, root/rel, digest, panel)
        check(policy not in cases[task], "duplicate registered trajectory")
        cases[task][policy] = result
    check(set(cases) == set(panel.values()) and all(set(v) == {"native","w2"} for v in cases.values()),
          "incomplete matched questions")
    return dict(schema="response90-w2-mother-retention-v1", model=model,
                full90=group(list(cases.values())), original30=group([v for t,v in cases.items() if t in old]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    print(json.dumps(census(a.model, a.root, a.manifest), sort_keys=True, indent=2, allow_nan=False))
