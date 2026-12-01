"""Reconcile A2 operator and expert-split witnesses. This is not a formal90 gate."""
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import gemma_stock_open_parent_a2_verify as parent
else:
    import gemma_stock_open_parent_a2_verify as parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(folder):
    root = folder.parent
    archived = json.loads((root/"l-verify-r1.json").read_text())
    for filename in ("s-qualification.stream", "s-verify.json", "l-qualification-r1.stream"):
        parent.require(digest(root/filename) == archived["sha256"][filename], "parent hash: "+filename)
    stock = parent.stream(root/"s-qualification.stream", "s")
    baseline = parent.stream(root/"l-qualification-r1.stream", "l")
    reference = json.loads((root/"s-verify.json").read_text())["cases"]
    events = [json.loads(s) for s in (folder/"op14.stream").read_text().splitlines() if s.startswith("{")]
    parent.require([r["kind"] for r in events] == ["loaded", "case", "complete"] and
                   all(r["mode"] == "op14" for r in events) and events[0]["uuid"] == parent.UUID and
                   events[1]["index"] == 14 and events[-1]["indices"] == [14], "incomplete operator witness")
    same = events[1]["receipt"]
    m = same["mixed"]
    c = m["causal"]
    comparisons = c["operators"]["comparisons"]
    op = comparisons["C"]
    prior = baseline[14]["mixed"]["causal"]
    parent.require(all(c[k] == v for k, v in prior.items()) and c["operators"]["layer"] == 3
                   and same["prefix_trace_sha256"] == baseline[14]["prefix_trace_sha256"]
                   and m["geometry"] == baseline[14]["mixed"]["geometry"] and all(
                       v["head_max"] == v["tail_max"] == 0 for v in comparisons["repeat"]["observations"].values()),
                   "instrumented run differs from recorded control")
    first = op["first_head"]
    witness = op["changed_expert_slots"]
    parent.require(first == "up.out" and
                   witness == [dict(abs_row=317, slot=6, expert=118, head_routes=1,
                                    tail_routes_before=0, tail_routes_after=1)] and
                   all(op["observations"][k]["head_max"] == 0 for k in ("self_attn.in", "self_attn.out",
                       "router.in", "router.probs", "router.topk", "router.weights", "experts.in",
                       "experts.topk", "experts.weights", "up.in")), "wrong first operator/row evidence")
    fixed = parent.stream(folder/"expert-fix.stream", "expert-fix")
    cases = {}
    for i, receipt in fixed.items():
        m = receipt["mixed"]
        row = parent.audit(stock[i], receipt, reference[str(i)], i)
        obs = m["causal"]["operators"]["comparisons"]
        row["same_geometry_as_unfixed"] = m["geometry"] == baseline[i]["mixed"]["geometry"]
        row["same_policy_before_mix"] = (
            baseline[i]["open_event"] == receipt["open_event"] and
            baseline[i]["policy_post_open"][:-1] == receipt["policy_post_open"][:-1])
        row["same_shape_repeat_all_ops"] = all(v["head_max"] == v["tail_max"] == 0
                                              for v in obs["repeat"]["observations"].values())
        row["no_C_to_head_at_all_probed_ops"] = all(v["head_max"] == 0 for v in obs["C"]["observations"].values())
        row["expert_calls"] = m["repair"]
        calls = m["repair"]
        row["valid"] &= (row["same_geometry_as_unfixed"] and row["same_policy_before_mix"] and
                         row["same_shape_repeat_all_ops"] and row["no_C_to_head_at_all_probed_ops"] and
                         calls["mixed_layer_calls"] == 30*(1+row["diagnostic_F"]) and
                         calls["expert_group_calls"] == 2*calls["mixed_layer_calls"])
        cases[i] = row
    return dict(scope="first natural mixed Q32 call only", valid=all(row["valid"] for row in cases.values()),
                formal_authorized=False, full_L_trajectory_verified=False,
                first_op=first, first_head_delta=op["observations"][first]["head_max"],
                first_rows=witness, repair_cases=cases, sha256={f:digest(folder/f) for f in
                    ("op14.stream", "expert-fix.stream", "diag-src/stage.sha256", "fix-src/stage.sha256")})


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = verify(parser.parse_args().folder.resolve())
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["valid"] else 2)
