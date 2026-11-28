"""Verify the compact EOS-open-veto release without a model or raw traces."""
from collections import Counter
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ARMS = ("stock", "treat")
FLOAT_METRICS = {"macro_TPF", "pooled_TE"}
FLOAT_ATOL = 1e-14
SEALED = {
    "verified90.json": "df809bd2aac6b6aa95a587a7e98862757bb3251a316df071e0af27cbaad083ca",
    "registration.json": "4ccc935bb3dd83f4961ff1ebc15ee1bb9abe0fc808efb21d1b4d3453594ac232",
    "source.sha256": "abb2699b5c092b2e61ee539b64a7bfcbbf2824aee4b144d196bf136d57a30798",
    "runtime.json": "ae57454ed8963540729008e4772ba0134f3b6f9203b7462e30ec5187559cfc0c",
}
IN_RUN = (
    "tools/llada_flow_active_w2_study.py",
    "tools/llada_flow_eos_confirm90.py",
    "tools/llada_flow_eos_open_veto_h0.py",
    "tools/llada_flow_prefix_open_h0.py",
    "tools/llada_flow_t2t_delay.py",
    "tools/llada_flow_t2t_delay_eval.py",
    "tools/llada_flow_t2t_delay_exposure.py",
    "tools/run_llada_flow_prefix_open_h0.sh",
    "bdlm_serving/methods/t2t/close_overlap.py",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def totals(rows):
    bills = {}
    for a in ARMS:
        arm = [r["arms"][a] for r in rows]
        sums = {k: sum(x[k] for x in arm) for k in ("N", "F", "Q", "correct")}
        bills[a] = dict(
            sums,
            macro_TPF=fsum(x["N"] / x["F"] if x["F"] else 0 for x in arm) / len(rows),
            pooled_TE=sums["N"] / sums["Q"] if sums["Q"] else None,
            failures=[r["index"] for r in rows if r["arms"][a]["failure"]],
        )
    return dict(
        n=len(rows),
        arms=bills,
        exact_ids=sum(r["ids_equal"] for r in rows),
        stock_archive_equal=sum(r["stock_matches_archive"] for r in rows),
        first_forks=sum(r["exposed"] for r in rows),
        correct_gains=[r["index"] for r in rows if r["arms"]["treat"]["correct"]
                       and not r["arms"]["stock"]["correct"]],
        correct_losses=[r["index"] for r in rows if r["arms"]["stock"]["correct"]
                        and not r["arms"]["treat"]["correct"]],
    )


def verify_cohorts(actual, sealed):
    check(actual.keys() == sealed.keys(), "Cohort names mismatch")
    for cohort, observed in actual.items():
        expected = sealed[cohort]
        check({k: v for k, v in observed.items() if k != "arms"} ==
              {k: v for k, v in expected.items() if k != "arms"}, f"{cohort}: coverage mismatch")
        check(observed["arms"].keys() == expected["arms"].keys(), f"{cohort}: arm names mismatch")
        for arm, bill in observed["arms"].items():
            archive = expected["arms"][arm]
            check(bill.keys() == archive.keys(), f"{cohort}/{arm}: metric names mismatch")
            for key, value in bill.items():
                old = archive[key]
                if key in FLOAT_METRICS and type(value) is float and type(old) is float:
                    match = isclose(value, old, rel_tol=0, abs_tol=FLOAT_ATOL)
                else:
                    match = type(value) is type(old) and value == old
                check(match, f"{cohort}/{arm}: {key} mismatch ({value!r} vs {old!r})")


def main():
    files = {f: (HERE / f).read_bytes() for f in SEALED}
    for f, blob in files.items():
        check(digest(blob) == SEALED[f], f"Bad seal: {f}")
    manifest = {p: h for h, p in (line.split(maxsplit=1)
                for line in files["source.sha256"].decode().splitlines())}
    for path in IN_RUN:
        check(digest((REPO / path).read_bytes()) == manifest[path], f"Source drift: {path}")
    auditor = REPO / "tools/audit_llada_flow_eos_confirm90.py"
    check(digest(auditor.read_bytes()) ==
          "f2f463533fab1b5c5d06ae4f8636e6988ccddcedf7fdc4a92ec303570e450c90",
          "Archived raw auditor drift")

    result, reg, rt = (json.loads(files[p]) for p in
                       ("verified90.json", "registration.json", "runtime.json"))
    check(result["registration"] == SEALED["registration.json"] and
          reg["source"] == SEALED["source.sha256"], "Unbound registration or source")
    rows = result["rows"]
    check([r["index"] for r in rows] == list(range(90)), "Wrong frozen population")
    ranks = [[r for r in rows if r["rank"] == j] for j in (0, 1)]
    pilot = [r for r in rows if r["rank"] == "pilot"]
    check([r["index"] for r in pilot] == reg["plan"]["reserved_six"], "Pilot coverage drift")
    check([r["rank"] for r in rt["ranks"]] == [0, 1], "Wrong runtime ranks")
    for j, rank in enumerate(ranks):
        run = rt["ranks"][j]
        receipts = result["ranks"][str(j)]
        check(len(rank) == run["cases"] == 42 and [r["index"] for r in rank] ==
              sorted(reg["plan"]["complement_indices"][j]), f"Rank {j}: wrong assignments")
        check(run["gpu"] == reg["boards"][j] and
              run["rank_registration_sha256"] == receipts["registration.json"] and
              run["returned_identity_sha256"] == receipts["returned.identity"] and
              run["worker_pid"] != run["returned_holder_pid"], f"Rank {j}: runtime drift")
    check(all(rt["ranks"][0][k] == rt["ranks"][1][k]
              for k in ("torch", "fingerprint", "scorer")), "Runtime mismatch between ranks")

    forks = rt["first_forks"]
    check([x["index"] for x in forks] == [r["index"] for r in rows if r["exposed"]],
          "First-fork coverage drift")
    for x in forks:
        check(x["physical_Q"] == [64, 32] and x["prior_F"] == x["tick"] and
              x["frontier"] >= .8 and 0 < x["valid"] <= 32 and x["held"] > 0 and
              bool(x["eos_positions"]) and
              all(x["head"] <= p < x["head"] + 32 for p in x["eos_positions"]),
              f"Invalid first fork: {x['index']}")
    for r in rows:
        s, t = (r["arms"][a] for a in ARMS)
        check(r["ids_equal"] and r["stock_matches_archive"] and
              all(s[k] == t[k] for k in ("ids_sha256", "N", "F", "correct", "eos",
                                        "failure", "prefill_Q")) and
              not s["failure"] and t["Q"] <= s["Q"] and
              (r["exposed"] or s == t), f"Unmatched compact pair: {r['index']}")
        for b in (s, t):
            check(b["F"] == b["one"] + b["two"] and b["Q"] == 32 * b["one"] + 64 * b["two"],
                  f"Inconsistent physical bill: {r['index']}")
    cohorts = {name: totals(group) for name, group in dict(
        all90=rows, original30=rows[:30], new60=rows[30:],
        fresh84=[r for r in rows if r["rank"] != "pilot"], reused6=pilot,
    ).items()}
    verify_cohorts(cohorts, result["cohorts"])
    delta_q = Counter(r["arms"]["treat"]["Q"] - r["arms"]["stock"]["Q"] for r in rows)
    print(json.dumps(dict(cohorts=cohorts, q_delta_counts=delta_q,
                          h0=totals(ranks[0]), h4=totals(ranks[1])), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
