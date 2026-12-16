"""Seal complete SDAR sampling shards into an estimator-only numeric export.

Trajectories written by FrozenAtlasRequest-v1 must say so on the record. The
legacy AtlasRequest (native/legacy W2) remains the default and keeps the
strict 32-row physical-window checks; the v1 marker only relaxes the
ragged, dirty and paid-EOS rows that the frozen request can actually emit.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


MENU = [4, 8, 16, 32]
PATHS = ("native", "uniform", "flow2")
LEGACY = "legacy"
FROZEN_V1 = "FrozenAtlasRequest-v1"
INPUT_SHA = "78eb5cb4bb009f2fc188ed5386aa4bc6abe75d4aba1c0a769e60b1f06ee0a493"
CONFIG_SHA = "41cd57f096e860c654353d7aa6f4e19285159879e30d0bb984c3434d803e2f74"
ENTRIES_SHA = "6fb0521ee2417ab3f09ec406dc3e839311ae9a33cd92fb13ab66762d7804a210"
ATTRIBUTION_SHA = "d2a43c5566692227e48c89a3415df134fe1422c3fa50419fb6557e935632ad8f"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def _policy(name, version, field):
    if name is None or name in ("AtlasRequest", LEGACY):
        return LEGACY
    if name in ("FrozenAtlasRequest", FROZEN_V1):
        require(version in (None, 1), f"{field} policy version must be 1")
        return FROZEN_V1
    raise ValueError(f"unknown {field} policy: {name}")


def request_policy(record, default=LEGACY):
    """Read the optional trajectory-wide request-policy marker."""
    if "request_policy" not in record:
        return default
    return _policy(record["request_policy"], record.get("request_policy_version"),
                   "request")


def event_policy(record, which, default=LEGACY):
    """Read the per-event probe/mother policy, falling back to the record marker."""
    key = which + "_policy"
    if key not in record:
        return request_policy(record, default)
    version = record.get(which + "_policy_version", record.get("request_policy_version"))
    return _policy(record[key], version, which)


def file_policy(file, default=LEGACY):
    """Return one trajectory policy, rejecting mixed markers in one file."""
    seen = set()
    with file.open() as src:
        for line in src:
            record = json.loads(line)
            if "request_policy" in record or "probe_policy" in record:
                seen.add(event_policy(record, "probe", default))
    require(len(seen) <= 1, "mixed request-policy markers in one trajectory")
    return seen.pop() if seen else default


def compact(file, entry, path, eos, *, policy=LEGACY, sglang_bootstrap=False):
    counts = Counter()
    hashed = sha256()
    states = []
    state_slots, repeats = {}, {}
    last = None
    ended = False
    default_policy = policy
    with file.open("rb") as src:
        for raw in src:
            hashed.update(raw)
            r = json.loads(raw)
            kind = r["kind"]
            if last is None and sglang_bootstrap and kind == "bootstrap_mother":
                require(path in ("native", "uniform") and r["path"] == path
                        and r["mother"]["model_runner"] == "SGLang"
                        and r["mother"]["request_id"] == f"sdar-atlas-{entry['index']:03d}"
                        and r["state"]["origin"] == entry["length"],
                        "SGLang bootstrap does not match registered request")
                last = "start"
            require(not ended and (last is not None or kind == "start"), "unexpected record")
            if kind == "start":
                default_policy = request_policy(r, default_policy)
                require(last is None and r["path"] == path and all(
                    r[k] == entry[k] for k in ("index", "cohort", "task_id", "seed", "input_sha256")
                ), "wrong trajectory or prompt")
            elif kind == "source":
                require(path == "flow2" and last == "start", "unexpected W2 provenance")
            elif kind in ("decision", "bootstrap_mother",
                          "native_mother_after_frozen_free_retire"):
                m, s, scan = r["mother"], r["state"], r["scan"]
                source = r.get("normalized_probe_state")
                probe_state = source if source is not None else s
                probe = (LEGACY if path == "flow2"
                         else event_policy(r, "probe", default_policy))
                _ = event_policy(r, "mother", default_policy)
                require(r["path"] == path and not counts["terminal"], "trajectory continued after stop")
                if path == "flow2":
                    require(source is None, "stock W2 cannot claim a normalized probe state")
                    require(kind == "decision" and r["variant"] == "stock_w2_sdar"
                            and m["Q"] == 64 and last in ("source", "decision")
                            and (s is None) == r["terminal"] == m["done"],
                            "not a stock W2 mother")
                else:
                    require(s is not None and (last == "start") == (kind == "bootstrap_mother"),
                            "invalid bootstrap boundary")
                if s is not None:
                    require(s["head"] == m["head_after" if path == "flow2" else "head_before"],
                            "state belongs to the wrong physical block")
                if source is not None:
                    require(isinstance(source, dict) and "head" in source
                            and source["head"] >= s["head"]
                            and (source["head"] - s["head"]) % 32 == 0
                            and source["head"] <= s["physical_end"],
                            "normalized probe state does not follow the mother head")
                    if "ids_sha256" in source and "ids_sha256" in s:
                        require(source["ids_sha256"] == s["ids_sha256"],
                                "normalized probe state changed the token canvas")
                for k in ("F", "Q", "M2T", "M2T_in_cap", "padding_M2T"):
                    counts[k] += m[k]
                counts["terminal"] += int(m["done"])
                if kind == "bootstrap_mother" or s is None:
                    require(not scan and (s is not None or path == "flow2" and m["done"]),
                            "invalid unscanned state")
                elif r.get("scan_policy") == "mother_only":
                    require(path == "flow2" and not scan
                            and r.get("estimator_eligible") is False,
                            "mother-only W2 must be a scanless flow2 control")
                elif kind == "native_mother_after_frozen_free_retire":
                    require(not scan and probe_state is not None,
                            "free-retire record cannot carry probe arms")
                else:
                    require(probe_state is not None, "missing probe state")
                    if source is None and path == "native" and not any(
                            s[k] for k in ("M", "U", "D")):
                        raise ValueError(
                            "old clean native head needs normalized_probe_state")
                    menu = probe_state["menu"]
                    require(menu in (MENU, MENU + [64]) and [a["offer"] for a in scan] == menu,
                            "missing, illegal or out-of-order probe")
                    h = [probe_state[k] for k in ("valid", "M", "U", "D")]
                    v, masks, cold, dirty = h
                    require(0 < v <= 32 and 0 <= masks <= v and min(cold, dirty) >= 0
                            and cold + dirty <= v, "invalid head state")
                    arms = []
                    for a in scan:
                        f, q, y = (a[k] for k in ("F", "Q", "M2T"))
                        require(f == 1 and 0 < q <= a["offer"] and 0 <= y <= q
                                and y == a["M2T_in_cap"] + a["padding_M2T"] == len(a["updates"])
                                and a["T2T"] == 0
                                and (a["offer"] != 64 or q == 64 or probe == FROZEN_V1),
                                "probe counters disagree")
                        require(a["head_before"] == probe_state["head"]
                                and a.get("probe_target_head", probe_state["head"])
                                == probe_state["head"],
                                "probe belongs to a different head block")
                        upper = probe_state["head"] + (64 if a["offer"] == 64 else 32)
                        require(all(probe_state["head"] <= row < upper for row in a["rows"]),
                                "probe rows outside the normalized head/tail")
                        if "m2t_by_block" in a:
                            by_block = {
                                str(block): sum(row // 32 == block
                                                for row, _, _ in a["updates"])
                                for block in sorted({row // 32
                                                     for row, _, _ in a["updates"]})
                            }
                            require(a["m2t_by_block"] == by_block,
                                    "probe M2T block attribution changed")
                        arms.append([y, f, 0, q, a["dN"]])
                        counts["probe_F"] += f
                        counts["probe_Q"] += q
                    # Positions 2 and 7 are the estimator contract. Do not invent
                    # tail or mother metadata; raw traces remain the audit source.
                    key = (probe_state["head"], tuple(h),
                           probe_state.get("ids_sha256"))
                    if key in state_slots:
                        slot = states[state_slots[key]]
                        require([arm[3] for arm in slot[7]]
                                == [arm[3] for arm in arms],
                                "repeated state changed the probe menu")
                        for old, new in zip(slot[7], arms):
                            old[:] = [a + b for a, b in zip(old, new)]
                        repeats[key] += 1
                    else:
                        state_slots[key] = len(states)
                        repeats[key] = 1
                        states.append([len(states), probe_state["head"], h,
                                       None, None, None, None, arms])
                fork = (r.get("frozen_preflight") or {}).get("fork_prefill") or {}
                counts["probe_F"] += int(fork.get("F", 0))
                counts["probe_Q"] += int(fork.get("Q", 0))
            elif kind == "summary":
                require(counts["terminal"] == 1 and r["status"] == "complete" and r["path"] == path
                        and all(r[k] == counts[k] for k in (
                            "F", "Q", "M2T", "M2T_in_cap", "padding_M2T", "probe_F", "probe_Q")),
                        "incomplete trajectory or receipt mismatch")
                ids = r["output_ids"]
                require(0 < len(ids) <= 512 and not any(t in eos for t in ids[:-1])
                        and (ids[-1] in eos or len(ids) == 512), "missing EOS or output cap")
                reason = "eos" if ids[-1] in eos else "cap"
                ended = True
            else:
                raise ValueError("unexpected trajectory record: " + kind)
            last = kind
    require(ended, "missing final summary")
    for key, slot in state_slots.items():
        count = repeats[key]
        if count > 1:
            states[slot][7] = [[value / count for value in arm]
                               for arm in states[slot][7]]
    return ([entry["index"], "flow_w2" if path == "flow2" else path,
             entry["dataset"], entry["cohort"], reason, states], hashed.hexdigest())


def registered_sglang_shards(receipt, expected_sha=ATTRIBUTION_SHA):
    raw = receipt.read_bytes()
    require(sha256(raw).hexdigest() == expected_sha, "unknown attribution receipt")
    data = json.loads(raw)
    selected = {}
    seen = set()
    for e in data["entries"]:
        pair = e["index"], e["path"]
        trace = (receipt.parent / e["file"]).resolve()
        require(trace.name == f"{pair[0]:03d}-{pair[1]}.jsonl" and pair not in seen,
                "invalid attributed trajectory")
        seen.add(pair)
        selected.setdefault(trace.parent, {})[pair] = e["code_sha256"]
    require(seen == set(product(range(180), ("native", "uniform"))), "incomplete attribution")
    return selected


def export(shards, out, *, attribution=None, config_sha=CONFIG_SHA, entries_sha=ENTRIES_SHA,
           attribution_sha=ATTRIBUTION_SHA, paths_required=PATHS):
    """``config_sha``/``entries_sha``/``attribution_sha`` default to the SDAR-8B revision.

    ``paths_required`` defaults to the three SDAR-8B paths; a model without the stock W2
    (FlowBlock) adapter exports the native and uniform paths only.
    """
    paths, index = {}, {}
    fingerprint = None
    policies = set()
    selected = (registered_sglang_shards(attribution, attribution_sha)
                if attribution is not None else {})
    for shard in [*selected, *shards]:
        raw = (shard / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        inputs = manifest["inputs"]
        registered = shard in selected
        if registered:
            require(manifest["schema"] == "sdar-sglang-atlas-qualification-v1"
                    and manifest["backend"] == "SGLang ModelRunner"
                    and manifest["status"] in ("complete", "failed")
                    and all(v == manifest["code_sha256"] for v in selected[shard].values()),
                    "unregistered SGLang source")
        else:
            require(manifest["schema"] == "sdar-atlas-sampler-v1" and manifest["status"] == "complete"
                    and manifest["cap"] == 512 and manifest["menu"] == MENU
                    and manifest["conditional_budget"] == 64, "wrong or unfinished shard")
        require(manifest["gpu_executed"] is True
                and inputs["ordered_ids_sha256"] == INPUT_SHA and inputs["config_sha256"] == config_sha,
                "wrong or unfinished shard")
        # Path implementations may differ (native/uniform probes vs the
        # mother-only W2 control); frozen inputs and protocol must still match.
        current = [inputs, manifest["protocol"]]
        require(fingerprint is None or fingerprint == current, "incompatible shard provenance")
        fingerprint = current
        entries = inputs["entries"]
        canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        require(sha256(canonical).hexdigest() == entries_sha
                and [e["index"] for e in entries] == list(range(180)), "wrong input registry")
        matrix_paths = (manifest["paths"] if "paths" in manifest
                        else manifest["requested_paths"])
        pairs = [tuple(p) for p in manifest["completed_trajectories"]]
        requested = set(product(manifest["requested_indices"], matrix_paths))
        require(len(pairs) == len(set(pairs)) and set(pairs) <= requested, "inconsistent shard matrix")
        if registered:
            require(set(pairs) == set(selected[shard]), "completed and attributed paths disagree")
        if manifest["status"] == "complete":
            require(set(pairs) == requested, "incomplete shard matrix")
        if manifest.get("full_atlas_coverage") is True:
            require(set(pairs) == set(product(range(180), PATHS)),
                    "full flag on a partial shard")
        for i, path in pairs:
            require(path in PATHS and 0 <= i < 180 and (i, path) not in paths, "duplicate or invalid path")
            require(path != "flow2" or (manifest["flow2_variant"] == "stock"
                    and manifest["stock_w2_source_verified"] is True), "unverified W2 source")
            trace = shard / f"{i:03d}-{path}.jsonl"
            default_policy = (FROZEN_V1 if manifest.get("backend") == "SGLang ModelRunner"
                              and path == "uniform" else LEGACY)
            row, digest = compact(trace, entries[i], path, manifest["protocol"]["eos_ids"],
                                  policy=default_policy,
                                  sglang_bootstrap=manifest.get("backend") == "SGLang ModelRunner")
            paths[i, path] = row
            index[i, path] = [i, path, digest, sha256(raw).hexdigest(),
                              manifest.get("code_sha256")]
            policies.add(file_policy(trace, default=default_policy))
    require(set(paths) == set(product(range(180), paths_required)),
            f"need {180 * len(paths_required)} distinct trajectories")
    order = sorted(paths)
    sources = [index[k] for k in order]
    index_sha = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
    with out.open("x") as dst:
        json.dump(dict(schema="sdar-b32-estimator-export-v1", model="sdar", B=32,
                       index_sha256=index_sha,
                       request_policy=next(iter(policies)) if len(policies) == 1 else "mixed",
                       sources=sources, paths=[paths[k] for k in order]),
                  dst, separators=(",", ":"), allow_nan=False)
    return index_sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--attribution", type=Path, help="frozen SDAR native/uniform trajectory receipt")
    p.add_argument("--config-sha256", default=CONFIG_SHA, help="checkpoint config.json SHA-256 (default: SDAR-8B)")
    p.add_argument("--entries-sha256", default=ENTRIES_SHA, help="input registry SHA-256 (default: SDAR-8B)")
    p.add_argument("--attribution-sha256", default=ATTRIBUTION_SHA,
                   help="attribution receipt SHA-256 (default: SDAR-8B)")
    p.add_argument("--paths", nargs="+", choices=PATHS, default=list(PATHS),
                   help="paths that must be present (default: native, uniform, flow2)")
    p.add_argument("shards", type=Path, nargs="*")
    args = p.parse_args()
    print(export(args.shards, args.out, attribution=args.attribution, config_sha=args.config_sha256,
                 entries_sha=args.entries_sha256, attribution_sha=args.attribution_sha256,
                 paths_required=tuple(args.paths)))
