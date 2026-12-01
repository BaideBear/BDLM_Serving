"""Join the registered Q16 half-window experiment and same-cap historical IBS."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

try:
    from .frontier_llada_confirmation import capped_ibs, digest, read, require
except ImportError:  # Standalone on the receipt host.
    from frontier_llada_confirmation import capped_ibs, digest, read, require


ARMS = {"width_q": 16, "width_half": 8}
SCREEN = [7, 13, 25, 33, 55, 71]


def physical(row):
    ticks = row["physical_steps"]
    require(row["offer"] == 16 and row["width"] == ARMS[row["arm"]], "unregistered offer/arm")
    require(row["physical_layers"] == 20 and ticks, "missing physical proof")
    for t in ticks:
        n = t["q"]
        require(0 < n <= 16 and n == len(t["rows"]) == len(set(t["rows"]))
                and t["layer_q"] == [n] * 20, "bad physical Q")
    require(row["F"] == row["decoder_F"] == len(ticks) and row["encoder_F"] == 0
            and row["Q"] == row["decoder_Q"] == sum(t["q"] for t in ticks)
            and row["max_decoder_Q"] == max(t["q"] for t in ticks)
            and sum(row["roles"].values()) == row["Q"], "physical bill")
    valid = (row["status"] == "complete" and not row["failure"] and row["score"]["correct"] == row["correct"])
    no_progress = (row["status"] == "valid_algorithm_failure" and not row["correct"] and row["N"] == 0
                   and row["failure"] == "No head retirement within 258 paid calls; not a valid completion")
    require(valid or no_progress, "unsupported failure or inconsistent score")
    return {**{k: row[k] for k in ("N", "F", "Q", "correct")},
            "max_Q": row["max_decoder_Q"], "fork_calls": row["deviations"]["differing_calls"]}


def reduce(root, history, manifest, files):
    meta = read(manifest)
    tasks = {t["index"]: t for t in meta["samples"]}
    p = root / "llada-frontier-window-q16-half-plan84-v1"
    plan = read(p / "plan84.json")
    split = read(p / "plan84-v2-lane-split.json")
    require(plan["arms"] == ARMS and plan["q"] == 16 and plan["six"] == SCREEN and
            digest(p / "plan84-v2-lane-split.json") == read(p / "RELEASE-H0.json")["plan_sha256"]
            and digest(history / "samples.json") == meta["samples_sha256"], "protocol")
    assigned = dict(plan["split"], A3=SCREEN)
    require(assigned["A2"] == split["v1_a2_indices"] and
            split["released_to_h0_odd_positions"] == assigned["A2"][1::2] and
            split["a2_kept_even_positions"] == assigned["A2"][::2], "changed allocation")
    assigned.update(H0=assigned["A2"][1::2], A2=assigned["A2"][::2])
    ids = [i for part in assigned.values() for i in part]
    require(set(files) == set(assigned) and sorted(ids) == list(range(90)), "incomplete registered allocation")
    boards = {"H0": read(root/"llada-frontier-window-q16-half-h0-14-v2/registration.json")["gpu_uuid"],
              "H4": read(root/"llada-frontier-window-q16-half-h4-28-v1/registration.json"),
              **{s: read(p/f"registration-{s}.json")["uuid"] for s in ("A1", "A2")},
              "A3": read(p/"registration-six-a3.json")["uuid"]}
    # H4 orchestration registers a holder identity as well as the scientific plan.
    h4 = boards["H4"]
    boards["H4"] = h4.get("gpu_uuid") or h4.get("uuid") or h4.get("holder", {}).get("gpu_uuid")
    require(all(isinstance(u, str) and u.startswith("GPU-") for u in boards.values())
            and len(set(boards.values())) == len(boards), "board identity")
    cases, tape_hashes = {}, {}
    for board, tape in files.items():
        tape_hashes[board] = digest(tape)
        shard = set(assigned[board])
        seen = set()
        with tape.open("rb") as stream:
            for raw in stream:
                r = json.loads(raw)
                i, arm = r["index"], r["arm"]
                require(i in shard and arm in ARMS and (i, arm) not in seen and r["device"] == boards[board],
                        "duplicate, wrong board, or off-shard arm")
                seen.add((i, arm))
                require(all(tasks[i][k] == r[k] for k in ("task_id", "seed", "dataset", "prompt_sha256")),
                        f"frozen task mismatch {i}")
                c = cases.setdefault(i, dict(index=i, board=board, input_sha256=r["input_sha256"], pid=r["pid"]))
                require(c["input_sha256"] == r["input_sha256"] and c["pid"] == r["pid"], "unpaired arm")
                c[arm] = {**physical(r), "line_sha256": hashlib.sha256(raw).hexdigest()}
        require(seen == {(i, a) for i in shard for a in ARMS}, f"incomplete {board}")
    score_file = history/"llada21-q16-ibs-original-vs-capped-paired.csv"
    with score_file.open() as stream:
        scores = [r for r in csv.DictReader(stream) if r["window"] == "90"]
    require(len(scores) == len({int(r["index"]) for r in scores}) == 90, "missing historical scores")
    for r in scores:
        i = int(r["index"])
        cases[i]["ibs"], cases[i]["ibs_sha256"] = capped_ibs(history, 16, tasks[i], r)
    cohorts = {}
    for name, subset in [("full", range(90)), ("original30", range(30)), ("new60", range(30, 90)),
                         ("screen6", SCREEN), ("external84", sorted(set(cases)-set(SCREEN)))]:
        arms = {}
        for arm in (*ARMS, "ibs"):
            data = [cases[i][arm] for i in subset]
            total = {k: sum(x[k] for x in data) for k in ("N", "F", "Q", "correct")}
            arms[arm] = dict(**total, requests=len(data), macro_TPF=mean(x["N"]/x["F"] for x in data),
                             pooled_TE=total["N"]/total["Q"], max_Q=max(x["max_Q"] for x in data))
        cohorts[name] = arms
    return dict(offer=16, screen=SCREEN, cases=[cases[i] for i in range(90)], cohorts=cohorts,
                device_uuids=boards, tape_sha256=tape_hashes, ibs_scorer_csv_sha256=digest(score_file))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "history", "manifest"):
        p.add_argument(name, type=Path)
    for board in ("A1", "A2", "A3", "H0", "H4"):
        p.add_argument("--"+board, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(reduce(a.results, a.history, a.manifest,
                            {k: getattr(a, k) for k in ("A1", "A2", "A3", "H0", "H4")}),
                     sort_keys=True, separators=(",", ":")))
