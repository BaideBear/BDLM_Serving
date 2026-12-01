"""On the receipt host, independently rescore fixed Q8/16-opening and audit first divergence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_bytes())


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def events(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def measure(row, tape, control, mask):
    """First extra projection is the only allowed divergence before the fork."""
    counts, tokens, debt = Counter(), {}, {}
    first = None
    for tick, t in enumerate(tape):
        e = t["event"]
        q, new = len(e["rows"]), set(e["admission_rows"])
        inputs = dict(zip(e["rows"], t["ids"], strict=True))
        wrote = {int(p): v for p, v in t["written"].items()}
        actual, paid = set(inputs), set(e["dirty"])
        require(e["offer"] == 8 and (q == e["physical_q"] == e["decoder_Q"] == e["history_Q"])
                and e["layer_physical_q"] == [q]*20 and (e["decoder_F"], e["encoder_F"]) == (1, 0)
                and e["tick"] == tick and len(actual) == q and e["rows"] == sorted(actual), "physical Q")
        require(set(debt) == set(e["dirty_before"]) and paid == actual & set(debt)
                and all(inputs[p] == debt[p] for p in paid) and set(wrote) == set(e["written_absolute"])
                and set(wrote) <= set(e["sampled"]) <= actual and not (set(debt)-paid and e["sampled"]),
                "debt/writes")
        if new:
            begin = e["admission_start"]
            end = row["prefill"]["decoder_q"]+2048
            require(len(new) == min(16, end-begin) and begin == t["before"] and begin % 32 == 0
                    and new == set(range(begin, begin+len(new))) and new <= set(e["sampled"])
                    and not new & paid and all(inputs[p] == mask for p in new)
                    and actual == new | set(e["parent_plan_rows"]), "opening")
        else:
            require(q <= 8, "ordinary Q overflow")
        if first is None:
            b = next(control)
            if new and set(b["event"]["admission_rows"]) != new:
                be = b["event"]
                bi = dict(zip(be["rows"], b["ids"], strict=True))
                require(b["head"] == t["head"] and b["before"] == t["before"] and
                        all(be[k] == e[k] for k in ("tick", "parent_plan_rows", "sample_clock", "dirty_before"))
                        and new < set(be["admission_rows"]) and all(bi[p] == v for p, v in inputs.items()),
                        "contaminated first divergence")
                first = tick
            else:
                require(b == t, "pre-opening divergence")
        for p in paid:
            del debt[p]
        debt.update(wrote)
        tokens.update(wrote)
        require(set(debt) == set(e["dirty_after"]), "terminal debt transition")
        other = actual-paid-new
        counts.update(F=1, Q=q, over=max(q-8, 0), builds=int(bool(new)), new_rows=len(new),
                      writeback=len(paid), other_mask=sum(inputs[p] == mask for p in other),
                      other_decoded=sum(inputs[p] != mask for p in other),
                      clean_edits=sum(p in other and inputs[p] != mask and v not in (mask, inputs[p])
                                      for p, v in wrote.items()))
        counts["peak"] = max(counts["peak"], q)
    require(not debt and all(counts[k] == row[k] for k in ("F","Q","over","builds","new_rows","peak"))
            and sum(counts[k] for k in ("writeback","other_mask","other_decoded","new_rows")) == row["Q"],
            "sealed counts")
    return tokens, first, counts


def run(root, full, ckpt):
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.evaluation import scoring
    from transformers import AutoTokenizer

    require(sha256(Path(scoring.__file__).read_bytes()).hexdigest()
            == "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692", "scorer")
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=True, local_files_only=True)
    tasks = load_tasks(full/"bundle/samples.json")
    mask = tok.convert_tokens_to_ids("<|mask|>")
    special = set(tok.all_special_ids) | {mask, tok.eos_token_id}
    cases = {}
    for lane, span in (("a0-030-059", range(30,60)), ("a2-000-029", range(30)),
                       ("a3-060-089", range(60,90))):
        d = root/lane
        require(read(d/"registration.json")["registered"] == list(span), "wrong shard")
        for i in span:
            task = tasks[i]
            row = read(d/f"case-{i:02}.json")
            f = read(full/"cases"/f"{i:02}.json")
            native = read(full/"bundle/reference"/f"{i:02}-native32.json")
            require((i, row["task_id"], row["seed"]) == (f["index"], f["task_id"], f["seed"])
                    == (task["index"], task["task_id"], task["seed"]) and row["index"] == i
                    and row["prompt"] == f["prompt_sha256"] == digest(native["prompt_ids"]), "input identity")
            hpath, fpath = d/"work"/f"q8-{i:02}-limit.ndjson", full/f"case-{i:02}.ndjson"
            require(sha256(hpath.read_bytes()).hexdigest() == row["raw_sha"] and
                    sha256(fpath.read_bytes()).hexdigest() == f["raw_sha256"], "tape seal")
            out, fork, counts = measure(row, events(hpath), events(fpath), mask)
            ids = row["verified_ids"]
            origin = row["prefill"]["decoder_q"]
            require(ids == [out[p] for p in range(origin, origin+len(ids))] and
                    digest(ids) == row["ids"] and mask not in ids and
                    tok.eos_token_id not in ids[:-1] and (ids[-1] == tok.eos_token_id or len(ids) == 2048)
                    and sum(x not in special for x in ids) == row["N"], "delivered IDs/N")
            require(scoring.score(tok.decode(ids, skip_special_tokens=True), task)["correct"] == row["correct"],
                    f"official score disagreement {i}")
            cases[i] = dict(**{k:row[k] for k in ("task_id","seed","N","F","Q","correct","peak","over",
                                                    "prompt","raw_sha")},
                            first_fork_with_full=fork, roles={k:counts[k] for k in
                            ("writeback","other_mask","other_decoded","new_rows","clean_edits")})
    return dict(cases=cases, checked=len(cases), full_input_and_score_verified=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("half", "full", "checkpoint"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    print(json.dumps(run(args.half, args.full, args.checkpoint), indent=2, allow_nan=False))
