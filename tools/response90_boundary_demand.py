"""Question-held-out demand for a physical successor on the observed mother trajectory."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from tools.response90_empirical import SEALED, stage, summary


def check(condition, message):
    if not condition:
        raise ValueError(message)


def physical_length(model, t, cap):
    if model == "gemma":
        ids = t["output_ids"]
        eos = set(t["eos_token_ids"])
        check(eos == {1, 50, 106} and summary.gemma_audit.digest(ids) == t["output_ids_sha256"],
              "wrong EOS set or final IDs")
        n, stopped = len(ids), t["reason"] == "eos"
        end = next((j for j, token in enumerate(ids) if token in eos), n)
        check(t["reason"] in ("eos", "cap") and (end != n) == stopped
              and all(x == 0 for x in ids[end+1:]), "inconsistent Gemma EOS/padding")
    else:
        n, stopped = t["tokens"], t["eos"]
        check(t["gen_len"] == n and type(stopped) is bool, "inconsistent LLaDA footer")
    check(0 < n <= cap and (stopped or n == cap), "unknown physical end")
    return end if model == "gemma" else n-int(stopped)


def geometry(model, h, state):
    head = state["head"]
    if model == "gemma":
        ordinal = head["ordinal"]
        edge = (ordinal+1)*256
        check(head["start"] >= ordinal*256, "negative prompt origin")
    else:
        start = head["start"] if isinstance(head, dict) else head
        ordinal = start//32-h["prompt_rows"]//32
        edge = start+32-h["prompt_rows"]
        check(start % 32 == 0, "misaligned head")
    check(ordinal >= 0 and 0 < edge < h["cap"], "no physical successor")
    return edge, ("first" if ordinal == 0 else "later")


def trajectory(model, filename, digest, panel, orig):
    g = model == "gemma"
    n, term, first = 0, None, {}
    hashed = sha256()
    with filename.open("rb") as f:
        raw = next(f)
        hashed.update(raw)
        h = json.loads(raw)
        task = summary.task_key(h.get("task", h))
        i = task[0]
        path = "flow_w2" if h["path"] == "flow2" else h["path"]
        check(h["kind"] == ("header" if g else "start") and h["cap"] == summary.CAPS[model]
              and task == panel[i] and path in summary.PATHS, "wrong run")
        for raw in f:
            hashed.update(raw)
            row = json.loads(raw)
            check(term is None, "row after footer")
            if row["kind"] == ("terminal" if g else "end"):
                term = row
            elif row["kind"] == "decision":
                check(row["index" if g else "decision"] == n, "decision sequence")
                n += 1
                if row.get("skip") or row.get("terminal"):
                    continue
                mode, phase = stage(model, row, h.get("prompt_rows"))
                if mode in ("can_open", "resident"):
                    edge, block = geometry(model, h, row["state"])
                    first.setdefault((mode, edge), (block, phase))
            else:
                check(not g and row["kind"] == "source", "unknown record")
    check(hashed.hexdigest() == digest and term and term["decisions"] == n, "incomplete receipt")
    length = physical_length(model, term, h["cap"])
    return (i, path), [
        dict(i=i, path=path, original=task in orig, mode=mode, block=block, phase=phase,
             y=int(length > edge), slots=min(summary.BASE[model][-1], max(0, length-edge)))
        for (mode, edge), (block, phase) in first.items()]


def counts(rows):
    return dict(boundaries=len(rows), questions=len({r["i"] for r in rows}),
                crossed=sum(r["y"] for r in rows), successor_positions=sum(r["slots"] for r in rows))


def key(r, features):
    return tuple(r[k] for k in features)


def estimate(train, test, features):
    # One vote per training question in a cell, irrespective of path length.
    numer = defaultdict(Counter)
    denom = defaultdict(Counter)
    for r in train:
        k = key(r, features)
        numer[k][r["i"]] += r["y"]
        denom[k][r["i"]] += 1
    k = key(test, features)
    if not denom[k]:
        return None
    return mean(numer[k][i]/n for i, n in denom[k].items())


def evaluate(rows):
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["i"]].append(r)
    acc = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    backed = defaultdict(Counter)
    for i, held in sorted(by_id.items()):
        train = [r for j, rr in by_id.items() if j != i for r in rr]
        if not train:
            continue
        for fields in ((), ("block",), ("phase",), ("block", "phase")):
            name = "+".join(fields) or "static"
            cache = {}
            for r in held:
                k = key(r, fields)
                if k not in cache:
                    p = estimate(train, r, fields)
                    cache[k] = (p if p is not None else estimate(train, r, ()), p is None)
                p, fallback = cache[k]
                for cohort in (("full90","original30") if r["original"] else ("full90",)):
                    acc[cohort][name][i].append((p-r["y"])**2)
                    backed[cohort][name] += fallback
    return {c: {name: dict(brier=mean(mean(v) for v in scores.values()), questions=len(scores),
                            scored=sum(map(len, scores.values())), static_fallback=backed[c][name])
                for name, scores in methods.items()} for c, methods in acc.items()}


def census(model, root, manifest):
    blob = manifest.read_bytes()
    check(sha256(blob).hexdigest() == SEALED[model], "wrong index")
    panel, orig, _, _ = summary.membership()
    seen, data = set(), []
    for line in blob.decode().splitlines():
        digest, rel = line.split("  ", 1)
        case, rows = trajectory(model, root/rel, digest, panel, orig)
        check(case not in seen, "duplicate mother")
        seen.add(case)
        data.extend(rows)
    check(seen == {(i, p) for i in panel for p in summary.PATHS}, "incomplete panel")
    result = {}
    for mode in ("can_open","resident"):
        pool = [r for r in data if r["mode"] == mode]
        result[mode] = dict(holdout=evaluate(pool), support={})
        for c, rows in (("full90", pool), ("original30", [r for r in pool if r["original"]])):
            groups = {k: {v: counts([r for r in rows if r[k] == v]) for v in vs}
                      for k, vs in (("block", ("first","later")), ("path", summary.PATHS))}
            result[mode]["support"][c] = dict(**counts(rows), **groups)
    return dict(schema="response90-successor-demand-v1", model=model, manifest=SEALED[model], **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SEALED)
    p.add_argument("root", type=Path)
    p.add_argument("manifest", type=Path)
    a = p.parse_args()
    print(json.dumps(census(a.model, a.root, a.manifest), sort_keys=True, indent=2, allow_nan=False))
