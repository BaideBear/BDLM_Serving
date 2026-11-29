"""Audit official frozen Gemma S p=1/4 against capped IBS without a model run."""

import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean, median


Q = (32, 64, 128)
SOURCE = {
    "host": "n164",
    "ordered_root": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1",
    "frozen_p_sha256": "bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9",
    "S_evidence_sha256": "e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad",
    "q32_reuse_sha256": "8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d",
    "route_replay_sha256": "591a516d0c6eaaf0caac0383be434678634f0b3d6c950fd14e88ac88b93585e7",
    "ibs_ledger_sha256": "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce",
}
SOURCE_INPUTS = [
    {"role": "frozen_policy", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-frozen-p.json", "sha256": "bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9", "bytes": 332},
    {"role": "S_evidence", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-S-evidence.json", "sha256": "e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad", "bytes": 95391},
    {"role": "q32_S_reuse", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-q32-S-reused.json", "sha256": "8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d", "bytes": 40230},
    {"role": "q64_q128_progress", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma/A1/progress.jsonl", "sha256": "dd1bfbb163d7fd8234d13ed9be92e2738d9f7cf66b491c488825bc395416a6ac", "bytes": 23760},
    {"role": "q64_q128_progress", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma/A3/progress.jsonl", "sha256": "d0eb06af09e847d51c364a6c18732fe1e3188693a7ed31edc5f581d2cf19f203", "bytes": 66450},
    {"role": "q64_q128_progress", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-r2/A1/progress.jsonl", "sha256": "2b2f22c51ed9a87701bbfea5d251e7549779a0e9ab17d9996fbf1e6ae5dcbdda", "bytes": 5905425},
    {"role": "q64_q128_progress", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/gemma-r2/A3/progress.jsonl", "sha256": "3bc8817346dbf872c7f3158a5422d34d596d2bc0ffe137446048a57c191fbffd", "bytes": 5819293},
    {"role": "q32_route_raw_manifest", "path": "/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/verified90-grid.json", "sha256": "fd62a2421093ff8aca3a7d95e3b0ccf2153c1457262d9c5346eb1bdcb2c72f5e", "bytes": 243769},
    {"role": "q32_route_raw_log", "path": "/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/A0/raw.log", "sha256": "c345dd4c5e3259374a12c6babacbafdca558835ef60165d2926e9980b4bf059c", "bytes": 2757326},
    {"role": "q32_route_raw_log", "path": "/data1/project_data/gx-erqw-20261123/results/gemma-live-q32-close-off-prefix-dose-grid90-v1/A2/raw.log", "sha256": "68f6a56542e48171e9962d4ef97767a7d0d13db696e179bb63286ec83594335b", "bytes": 2933794},
    {"role": "q128_route_raw_manifest", "path": "/data1/project_data/gx-erqw-20261123/results/gemma-live-q128-close-prefix-confirm84-v1/verified90.json", "sha256": "4ade4ef8e01c4942ef4c27488589d6618a012742750cb7fba1437e7771990ef2", "bytes": 1443731},
    {"role": "IBS_case_ledger", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/fixed-family-reference-case-ledger-v1.json", "sha256": "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce", "bytes": 207640},
    {"role": "IBS_32_run", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/run.json", "sha256": "c390d5e7c02ecc608592448e19cb9ab8d2125241be38d1ee59cd728716277855", "bytes": 1096},
    {"role": "IBS_32_complete", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/complete-ibs_cap_32.json", "sha256": "ff2dd78ab7faa4eae54b81aa260032a1862a660883ad975e648a736fb3ae3b0d", "bytes": 40},
    {"role": "IBS_64_complete", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/gemma-fixed-caps-q32q64-v1/complete-ibs_cap_64.json", "sha256": "ef82053b6cf2eb5d606fcce4b6b052082053947ce5b53902f7039fc827b03825", "bytes": 40},
    {"role": "IBS_128_run", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1/run.json", "sha256": "8675ed5de76a4b24e70dac0213a1e275840f4fa3bee7a8e2fa16d5845b187b9a", "bytes": 1338},
    {"role": "IBS_128_complete", "path": "/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/private-optimus-cap90-v1/gemma-optimus-cap90-v1/complete-ibs_cap_128.json", "sha256": "a09e2c6331e88da8ce5bc00b0c3d6fc9cf154f01f986665d0a11bca10eb562ca", "bytes": 41},
    {"role": "route_replay_code", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/gemma_s_headroom.py", "sha256": "72e51831b6ece696e818214ad02e0ed0528c36d548c0094b6f3d83c61fdbef20", "bytes": 6713},
    {"role": "route_replay_dependency", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/gemma_q32_mother.py", "sha256": "2e22d57617008c77cdf86698bfc70cd2a9091c0bc7b0a429f013c8eb67e6700c", "bytes": 15463},
    {"role": "route_replay_dependency", "path": "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/report-src/experiments/t2t/serving_slots/ordered_p/freeze_s.py", "sha256": "beb4811c7e8ef1f1c0981439111114ae1ac4cec22276e3feb4ff7e6618f80f88", "bytes": 9775},
]
ROUTE_INTERMEDIATE = {
    "schema": "gemma-S-headroom-v1",
    "path": "experiments/t2t/serving_slots/ordered_p/gemma-s-headroom.json",
    "sha256": "591a516d0c6eaaf0caac0383be434678634f0b3d6c950fd14e88ac88b93585e7",
    "bytes": 6356,
    "available_tiers": ["32", "128"],
}
PANEL = {
    "samples_sha256": "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed",
    "cases_per_q": 90, "q": list(Q), "p": "1/4", "selection_arms": ["S"],
}
EXPECTED_S = {
    "32": {"correct": 83, "N": 32269, "F": 6792, "decoder_Q": 207728,
           "macro_TPF": 4.8459057337058775, "pooled_TE": 0.1553425633520758},
    "64": {"correct": 85, "N": 33344, "F": 4228, "decoder_Q": 247314,
           "macro_TPF": 8.068424571627737, "pooled_TE": 0.1348245550191255},
    "128": {"correct": 88, "N": 30351, "F": 2384, "decoder_Q": 253634,
            "macro_TPF": 13.047157730912744, "pooled_TE": 0.11966455601378365},
}
EXPECTED_IBS = {
    "32": {"correct": 79, "N": 36118, "F": 6287, "decoder_Q": 186829,
           "macro_TPF": 6.839990867567846, "pooled_TE": 0.19332116534371002},
    "64": {"correct": 81, "N": 34605, "F": 3498, "decoder_Q": 196051,
           "macro_TPF": 11.0503476415242, "pooled_TE": 0.17651019377610927},
    "128": {"correct": 79, "N": 30814, "F": 2055, "decoder_Q": 209763,
            "macro_TPF": 16.408232486993242, "pooled_TE": 0.14689911948246354},
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest_hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def matches_expected(got, expected):
    return all(k in got and (
        isclose(got[k], expected[k], rel_tol=1e-14) if isinstance(expected[k], float) else got[k] == expected[k]
    ) for k in expected)


def metrics(rows):
    n = sum(r["N"] for r in rows)
    f = sum(r["F"] for r in rows)
    dq = sum(r["decoder_Q"] for r in rows)
    return {
        "cases": len(rows), "correct": sum(r["correct"] for r in rows),
        "N": n, "F": f, "decoder_Q": dq,
        "macro_TPF": mean(r["N"] / r["F"] for r in rows),
        "pooled_TE": n / dq,
    }


def paired(rows):
    pairs = [(r["S"], r["IBS"]) for r in rows]
    deltas_n = [s["N"] - i["N"] for s, i in pairs]
    deltas_f = [s["F"] - i["F"] for s, i in pairs]
    tpf = [(s["N"] / s["F"] > i["N"] / i["F"]) - (s["N"] / s["F"] < i["N"] / i["F"])
           for s, i in pairs]
    more_f = [(s, i) for s, i in pairs if s["F"] > i["F"]]
    return {
        "correct_wins": sum(s["correct"] and not i["correct"] for s, i in pairs),
        "correct_losses": sum(i["correct"] and not s["correct"] for s, i in pairs),
        "TPF_wins": tpf.count(1), "TPF_losses": tpf.count(-1), "TPF_ties": tpf.count(0),
        "delta_macro_TPF": metrics([r["S"] for r in rows])["macro_TPF"]
                          - metrics([r["IBS"] for r in rows])["macro_TPF"],
        "final_N": {
            "S_N": sum(r["S"]["N"] for r in rows), "IBS_N": sum(r["IBS"]["N"] for r in rows),
            "delta_N": sum(deltas_n), "S_longer": sum(d > 0 for d in deltas_n),
            "S_equal": sum(d == 0 for d in deltas_n), "S_shorter": sum(d < 0 for d in deltas_n),
            "S_longer_N": sum(d for d in deltas_n if d > 0),
            "S_shorter_N": sum(d for d in deltas_n if d < 0),
            "median_delta_N": median(deltas_n),
        },
        "extra_F": {
            "S_more_F": len(more_f), "S_equal_F": sum(d == 0 for d in deltas_f),
            "S_fewer_F": sum(d < 0 for d in deltas_f), "median_delta_F": median(deltas_f),
            "more_F_without_more_N": sum(s["N"] <= i["N"] for s, i in more_f),
            "extra_F_when_without_more_N": sum(s["F"] - i["F"] for s, i in more_f if s["N"] <= i["N"]),
        },
    }


def route_table(route, s_metrics):
    if route.get("available") is not True:
        need(route.get("available") is False and isinstance(route.get("reason"), str), "bad unavailable route")
        return {"available": False, "reason": route["reason"]}
    counts = route.get("forward_counts", {})
    qs = route.get("decoder_Q", {})
    need(counts.keys() == {"ordinary_sparse", "mandatory_drain", "verify_only",
                           "joint_verify_writeback", "generation_encoder_inferred", "total_F"},
         "bad route fields")
    need(qs.keys() == {"ordinary_sparse", "mandatory_drain", "verify_only",
                       "joint_verify_writeback", "total_decoder_Q"}, "bad route Q fields")
    need(all(type(counts[k]) is int and counts[k] >= 0 for k in counts), "bad route F")
    need(all(type(qs[k]) is int and qs[k] >= 0 for k in qs), "bad route Q")
    route_f = sum(counts[k] for k in ("ordinary_sparse", "mandatory_drain", "verify_only", "joint_verify_writeback"))
    need(counts["total_F"] == s_metrics["F"], "route total F")
    need(counts["generation_encoder_inferred"] == s_metrics["F"] - route_f, "route encoder F")
    need(qs["total_decoder_Q"] == s_metrics["decoder_Q"], "route total Q")
    need(route.get("strict_replay") == "gemma-S-headroom-v1; raw trajectory/output/bill matching", "route replay seal")
    return {"available": True, "strict_replay": route["strict_replay"],
            "forward_counts": counts, "decoder_Q": qs}


def audit_bundle(data, *, strict=True):
    panel, source, routes = data.get("panel", {}), data.get("source", {}), data.get("routes", {})
    matrix = data.get("matrix_binding", {})
    repro = data.get("reproducibility", {})
    route_intermediate = repro.get("route_intermediate", {})
    attribution = repro.get("attribution", {})
    if strict:
        need(data.get("schema") == "gemma-ibs-gap-squarter-input-v2", "wrong input schema")
        need(panel == PANEL, "not official frozen S p=1/4 panel")
        need(source.get("host") == SOURCE["host"], "wrong source host")
        need(source.get("ordered_root") == SOURCE["ordered_root"], "wrong ordered root")
        for key in ("frozen_p_sha256", "S_evidence_sha256", "q32_reuse_sha256",
                    "route_replay_sha256", "ibs_ledger_sha256"):
            need(source.get(key) == SOURCE[key], f"source pin changed: {key}")
        need(repro.get("read_only") is True, "input manifest is not read-only")
        need(repro.get("gpu_or_generation_used") is False, "GPU/generation flag is set")
        need(repro.get("source_archive_host") == SOURCE["host"], "wrong manifest host")
        inputs = repro.get("inputs")
        need(isinstance(inputs, list), "missing source-input manifest")
        actual_inputs = {}
        for item in inputs:
            need(isinstance(item, dict) and isinstance(item.get("role"), str), "bad manifest input")
            key = item.get("role"), item.get("path")
            need(key not in actual_inputs, f"duplicate manifest input {key}")
            actual_inputs[key] = item
        for expected in SOURCE_INPUTS:
            key = expected["role"], expected["path"]
            got = actual_inputs.get(key)
            need(got is not None, f"missing manifest input {key}")
            need(got.get("sha256") == expected["sha256"], f"source hash changed: {key}")
            need(got.get("bytes") == expected["bytes"], f"source size changed: {key}")
        need(all(route_intermediate.get(k) == v for k, v in ROUTE_INTERMEDIATE.items()), "route intermediate pin")
        need(attribution.get("fixed_p", {}).get("available_tiers") == ["32", "64", "128"], "fixed-p scope")
        need(attribution.get("fixed_p", {}).get("route_dependent") is False, "fixed-p must not claim route attribution")
        need(attribution.get("matched_route", {}).get("available_tiers") == ["32", "128"], "matched-route scope")
        need(attribution.get("matched_route", {}).get("route_dependent") is True, "matched-route scope flag")
    else:
        need(data.get("schema") == "gemma-ibs-gap-squarter-input-v2", "wrong input schema")
        need(digest_hex(panel.get("samples_sha256")), "invalid fixture panel digest")
        for key in ("frozen_p_sha256", "S_evidence_sha256", "q32_reuse_sha256",
                    "route_replay_sha256", "ibs_ledger_sha256"):
            need(digest_hex(source.get(key)), f"invalid {key}")
    need(panel.get("p") == "1/4" and panel.get("selection_arms") == ["S"], "not S p=1/4")
    need(panel.get("q") == list(Q) and panel.get("cases_per_q") == 90, "not 3x90")
    need(all(matches_expected(matrix.get(str(q), {}), EXPECTED_S[str(q)]) for q in Q), "matrix binding")

    cases = data.get("cases")
    if strict:
        need(isinstance(cases, list) and len(cases) == 270, "need exactly 270 cases")
    else:
        need(isinstance(cases, list) and len(cases) == 3, "fixture needs 3 cases")
    by_q = {q: [] for q in Q}
    seen = set()
    for row in cases:
        need(isinstance(row, dict), "bad case")
        i, q = row.get("index"), row.get("q")
        need(type(i) is int and 0 <= i < 90 and q in by_q, "bad index or q")
        key = i, q
        need(key not in seen, f"duplicate case {key}")
        seen.add(key)
        s, ibs = row.get("S"), row.get("IBS")
        need(isinstance(s, dict) and isinstance(ibs, dict), f"missing arm {key}")
        need(all(type(s[k]) is int and s[k] > 0 for k in ("N", "F", "decoder_Q")), f"bad S bill {key}")
        need(type(s["correct"]) is bool, f"S score is not boolean {key}")
        need(all(type(ibs[k]) is int and ibs[k] > 0 for k in ("N", "F", "decoder_Q", "Q")), f"bad IBS bill {key}")
        need(type(ibs["correct"]) is bool and ibs["decoder_Q"] <= ibs["Q"], f"bad IBS arm {key}")
        need(digest_hex(row.get("S_record_sha256")), f"invalid S record digest {key}")
        need(digest_hex(row.get("ibs_receipt_sha256")), f"invalid IBS receipt digest {key}")
        by_q[q].append(row)
    if strict:
        need(seen == {(i, q) for q in Q for i in range(90)}, "incomplete 3x90")
    else:
        need(len(seen) == len(cases) and {q for _, q in seen} == set(Q), "incomplete fixture")

    tiers = {}
    for q in Q:
        rows = sorted(by_q[q], key=lambda r: r["index"])
        s, ibs = metrics([r["S"] for r in rows]), metrics([r["IBS"] for r in rows])
        if strict:
            need(matches_expected(s, EXPECTED_S[str(q)]), f"official S aggregate mismatch q{q}")
            need(matches_expected(ibs, EXPECTED_IBS[str(q)]), f"IBS aggregate mismatch q{q}")
        tiers[str(q)] = {
            "S": s, "IBS": ibs, "paired": paired(rows),
            "routes": route_table(routes.get(str(q)), s),
            "tpf_supports_acceptance": s["macro_TPF"] >= ibs["macro_TPF"],
        }
    gaps = {str(q): tiers[str(q)]["paired"]["delta_macro_TPF"] for q in Q}
    return {
        "schema": "gemma-ibs-gap-squarter-audit-v2",
        "status": "accounting_and_paired_replay_only; not acceptance",
        "scope": ("Official frozen Gemma S p=1/4. No GPU, generation, public-matrix edit, commit, "
                  "or permission change; source logs and trajectories remain on n164."),
        "source": source, "panel": panel, "score_field": "correct",
        "reproducibility": {
            "input_schema": data.get("schema"),
            "read_only": repro.get("read_only"),
            "gpu_or_generation_used": repro.get("gpu_or_generation_used"),
            "source_archive_host": repro.get("source_archive_host"),
            "inputs": repro.get("inputs"),
            "ibs_raw_receipt_roots": repro.get("ibs_raw_receipt_roots"),
            "route_intermediate": route_intermediate,
            "attribution": attribution,
        },
        "attribution_scope": {
            "fixed_p_tpf_gap": ["32", "64", "128"],
            "matched_route_description": ["32", "128"],
            "matched_route_unavailable": ["64"],
        },
        "route_semantics": {
            "ordinary_sparse": "ordinary sparse call that samples",
            "mandatory_drain": "writeback/drain call without token delivery",
            "verify_only": "terminal verification without token delivery",
            "joint_verify_writeback": "recorded paid verify/writeback event",
            "generation_encoder_inferred": "S F minus all route decoder forwards",
        },
        "route_attribution": {
            "available_tiers": [str(q) for q in Q if tiers[str(q)]["routes"]["available"]],
            "unavailable_tiers": [str(q) for q in Q if not tiers[str(q)]["routes"]["available"]],
            "causal_note": ("Route counts are exact S replay roles, not a causal decomposition of the "
                            "IBS trajectory. No arithmetic de-expensing is included as an algorithm result."),
        },
        "excluded_sources": [{
            "source": "coverage-profile-search/gemma-forward-bill.json",
            "status": "historical shared-ordinary stack; not incorporated",
        }, {
            "source": "prior gemma_ibs_gap_ordinary90.json",
            "status": "superseded wrong-S stack; not incorporated",
        }],
        "tiers": tiers,
        "acceptance_evidence": {
            "quality_higher_all_tiers": all(tiers[str(q)]["S"]["correct"] > tiers[str(q)]["IBS"]["correct"] for q in Q),
            "tpf_higher_any_tier": any(v > 0 for v in gaps.values()),
            "tpf_higher_all_tiers": all(v > 0 for v in gaps.values()),
            "macro_TPF_gap_S_minus_IBS": gaps,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--test-input", action="store_true", help="skip n164/official pins")
    args = parser.parse_args()
    result = audit_bundle(json.loads(args.input.read_text()), strict=not args.test_input)
    if not args.test_input:
        result["source"]["compact_input_path"] = str(args.input)
        result["source"]["compact_input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    rendered = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
