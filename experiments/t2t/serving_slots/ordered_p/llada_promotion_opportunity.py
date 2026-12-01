"""Read-only C/S promotion-exposure audit for sealed LLaDA Q8 receipts."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


B = 32
MASK = 156895
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lane_for(index):
    return "H0" if index % 2 == 0 else "H4"


def final_writer(trace, absolute):
    """Return final accepted writer and enforce the token-update chain."""
    state = {}
    final = None
    for event in trace:
        for update in event.get("updates") or []:
            need(isinstance(update, list) and len(update) == 3, "bad update")
            position, old, new = map(int, update)
            if position in state:
                need(state[position] == old, f"broken token chain at {position}")
            else:
                need(old == MASK, f"non-mask first write at {position}")
            state[position] = new
            if position == absolute:
                role = "successor" if position in event.get("tail_rows", []) else "head"
                need((role == "successor") != (position in event.get("head_rows", [])), "ambiguous writer row")
                final = {
                    "token": new, "role": role, "phase": event["phase"],
                    "F_index": event["F_index"], "event_class": event["phase"],
                }
    return final


def promotion_after(trace, absolute, after_F):
    block_start = (absolute // B) * B
    for event in trace:
        if event["F_index"] <= after_F:
            continue
        if block_start in (event.get("promoted") or []):
            return {"block_start": block_start, "F_index": event["F_index"]}
    return None


def exposure_class(event, absolute):
    if absolute not in (event.get("rows") or []):
        return None
    target_sampled = absolute in (event.get("sampled") or [])
    target_update = any(int(u[0]) == absolute for u in event.get("updates") or [])
    other_sampled = any(p != absolute for p in (event.get("sampled") or []))
    if event["phase"] == "prepay":
        return "prepay_pure_dirty_writeback"
    if event["phase"] == "open32":
        return "open32_target_sampled" if target_sampled else "open32_unsampled"
    if target_sampled:
        kind = "ordinary_target_sampled"
        return kind + "_with_other_sampling" if other_sampled else kind + "_only"
    if other_sampled:
        return "ordinary_other_sampling_projection"
    if absolute in (event.get("dirty_paid") or []):
        return "ordinary_pure_dirty_writeback"
    return "ordinary_unsampled_projection"


def exposure_summary(trace, absolute, after_F):
    events, classes, lm_head_unsampled = [], Counter(), 0
    projected = sampled = updated = False
    ordinary_other = pure_writeback = False
    for event in trace:
        if event["F_index"] <= after_F:
            continue
        kind = exposure_class(event, absolute)
        if kind is None:
            continue
        events.append(event["F_index"])
        classes[kind] += 1
        projected = True
        sampled |= absolute in (event.get("sampled") or [])
        updated |= any(int(u[0]) == absolute for u in event.get("updates") or [])
        ordinary_other |= kind == "ordinary_other_sampling_projection"
        pure_writeback |= kind in ("ordinary_pure_dirty_writeback", "prepay_pure_dirty_writeback")
        if absolute not in (event.get("sampled") or []):
            lm_head_unsampled += int(event.get("lm_head_q") == len(event.get("rows") or []))
    if not projected:
        classification = "not_projected_after_promotion"
    elif sampled:
        classification = "target_sampled_after_promotion"
    elif ordinary_other and pure_writeback:
        classification = "ordinary_other_sampling_and_pure_dirty_writeback"
    elif ordinary_other:
        classification = "ordinary_other_sampling_projection_only"
    elif pure_writeback:
        classification = "pure_dirty_writeback_only"
    else:
        classification = "unsampled_projection_other"
    return {
        "projected_after_promotion": projected,
        "sampled_after_promotion": sampled,
        "updated_after_promotion": updated,
        "exposure_F": events,
        "exposure_class_counts": dict(sorted(classes.items())),
        "classification": classification,
        "ordinary_with_other_sampling_projection": ordinary_other,
        "pure_dirty_writeback_exposure": pure_writeback,
        "unsampled_paid_lm_head_events": lm_head_unsampled,
        "recorded_top_token_logits": False,
    }


def delivered_tokens(report, absolute):
    output = report["output_ids"]
    writer = final_writer(report["trace"], absolute)
    need(writer is not None and 0 <= absolute - report["prefill_Q"] < len(output), "unwritten delivered ID")
    token = output[absolute - report["prefill_Q"]]
    need(writer["token"] == token, "delivered ID does not match final update")
    return token, writer


def token_position_witness(report, offset):
    absolute = report["prefill_Q"] + offset
    token, writer = delivered_tokens(report, absolute)
    promotion = None
    if writer["role"] == "successor":
        promotion = promotion_after(report["trace"], absolute, writer["F_index"])
    after_F = promotion["F_index"] if promotion else writer["F_index"]
    return {
        "offset": offset, "absolute": absolute, "delivered_token": token,
        "writer": writer, "promotion": promotion,
        "exposure": exposure_summary(report["trace"], absolute, after_F),
    }


def first_diff(offset, candidate, reference):
    a, b = candidate["output_ids"], reference["output_ids"]
    pos = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    need(pos == offset, f"compact offset {offset} differs from raw {pos}")
    if pos >= len(a):
        return {
            "offset": pos, "kind": "candidate_ended",
            "C_token": None, "S_token": None, "absolute": None,
            "writer": None, "promotion": None,
            "exposure": None, "recorded_top_token_logits": False,
        }
    c_token, writer = delivered_tokens(candidate, candidate["prefill_Q"] + pos)
    s_token, _ = delivered_tokens(reference, reference["prefill_Q"] + pos)
    need(c_token != s_token, "raw IDs do not reproduce first difference")
    promotion = promotion_after(candidate["trace"], candidate["prefill_Q"] + pos, writer["F_index"]) \
        if writer["role"] == "successor" else None
    after_F = promotion["F_index"] if promotion else writer["F_index"]
    return {
        "offset": pos, "kind": "token_difference", "C_token": c_token, "S_token": s_token,
        "absolute": candidate["prefill_Q"] + pos, "writer": writer,
        "promotion": promotion,
        "exposure": exposure_summary(candidate["trace"], candidate["prefill_Q"] + pos, after_F),
        "recorded_top_token_logits": False,
    }


def aggregate_positions(witnesses):
    counts = Counter()
    classes = Counter()
    projected = sampled = updated = other = pure = unsampled_lm = early_delivered = 0
    structural = 0
    for witness in witnesses:
        counts[witness.get("exposure", {}).get("classification", "not_successor_writer")] += 1
        exposure = witness.get("exposure") or {}
        if not exposure:
            continue
        classes.update(exposure.get("exposure_class_counts", {}))
        projected += exposure["projected_after_promotion"]
        sampled += exposure["sampled_after_promotion"]
        updated += exposure["updated_after_promotion"]
        other += exposure["ordinary_with_other_sampling_projection"]
        pure += exposure["pure_dirty_writeback_exposure"]
        unsampled_lm += exposure["unsampled_paid_lm_head_events"]
        structural += int(exposure["projected_after_promotion"] and not exposure["sampled_after_promotion"])
    return {
        "tokens": len(witnesses),
        "classification_counts": dict(sorted(counts.items())),
        "exposure_event_class_counts": dict(sorted(classes.items())),
        "projected_after_promotion": projected,
        "sampled_after_promotion": sampled,
        "updated_after_promotion": updated,
        "ordinary_with_other_sampling_projection": other,
        "pure_dirty_writeback_exposure": pure,
        "unsampled_paid_lm_head_events": unsampled_lm,
        "structural_same_round_projection_unsampled": structural,
    }


def run(pairs_path, clean_root, stock_root, output=None):
    pairs_raw = Path(pairs_path).read_bytes()
    pairs = json.loads(pairs_raw)
    need(pairs["schema"] == "llada-clean-open-q8-pairs-v1", "wrong compact-pairs schema")
    need(pairs["model"] == "llada21" and pairs["q"] == 8 and pairs["p"] == [1, 8], "not Q8 p=1/8")
    need(pairs["samples_sha256"] == SAMPLES_SHA, "different frozen panel")
    need(len(pairs["rows"]) == 90, "not 90 requests")
    clean_root, stock_root = Path(clean_root), Path(stock_root)
    audit_path = clean_root / "AUDIT-Q8-PANEL.json"
    run_manifest_path = clean_root / "RUN-MANIFEST.json"
    need(sha256_file(audit_path) == pairs["audit_sha256"], "clean audit drift")
    run_manifest = json.loads(run_manifest_path.read_bytes())
    need(run_manifest["schema"] == "ordered-open32-clean-open-run-v1" and run_manifest["q"] == 8,
         "wrong clean run manifest")

    first_rows, all_successor = [], []
    verified_ids = {"C": 0, "S": 0, "D": 0}
    chain_writes = {"C": 0, "S": 0, "D": 0}
    receipt_manifest = []
    s_only_ids, s_only_successor_unsampled_ids, successor_unsampled_ids = [], [], []
    for row in pairs["rows"]:
        index = row["index"]
        lane = lane_for(index)
        clean_complete_path = clean_root / lane / "complete.json"
        stock_complete_path = stock_root / lane / "q8" / "complete.json"
        need(sha256_file(clean_complete_path) == pairs["sources"][lane]["candidate"], "clean seal drift")
        need(sha256_file(stock_complete_path) == pairs["sources"][lane]["stock"], "stock seal drift")
        clean_complete = json.loads(clean_complete_path.read_bytes())
        stock_complete = json.loads(stock_complete_path.read_bytes())
        receipt_name = f"{index:02d}.json"
        receipt_path = clean_root / lane / receipt_name
        need(sha256_file(receipt_path) == row["receipt"] == clean_complete["cases"][receipt_name], "C receipt drift")
        receipt = json.loads(receipt_path.read_bytes())
        candidate = receipt["candidate"]
        for arm in ("S", "D"):
            name = f"{index:02d}-{arm}.json"
            path = stock_root / lane / "q8" / name
            need(sha256_file(path) == stock_complete["cases"][name], f"stock {arm} receipt drift")

        # D is read and identity/bill checked, but is not used to classify C-vs-S exposure.
        d_path = stock_root / lane / "q8" / f"{index:02d}-D.json"
        d_raw = json.loads(d_path.read_bytes())
        need(d_raw["arm"] == "D" and d_raw["input_sha256"] == candidate["input_sha256"], "D identity drift")
        need(d_raw["correct"] == row["D"]["correct"] and d_raw["N"] == row["D"]["N"]
             and d_raw["F"] == row["D"]["F"] and d_raw["decoder_Q"] == row["D"]["decoder_Q"], "D bill drift")

        need(receipt["schema"] == "llada-clean-open-q8-v1", "wrong C receipt schema")
        need(receipt["q"] == 8 and candidate["arm"] == "C", "wrong C arm")
        for key in ("index", "seed", "dataset", "task_id", "input_sha256"):
            need(candidate[key] == row[key], f"identity drift {key}")
        need(candidate["correct"] == row["C"]["correct"] and candidate["N"] == row["C"]["N"]
             and candidate["F"] == row["C"]["F"] and candidate["decoder_Q"] == row["C"]["decoder_Q"], "C bill drift")
        s_path = stock_root / lane / "q8" / f"{index:02d}-S.json"
        s_raw = json.loads(s_path.read_bytes())
        need(s_raw["arm"] == "S" and s_raw["input_sha256"] == candidate["input_sha256"], "S identity drift")
        need(s_raw["correct"] == row["S"]["correct"] and s_raw["N"] == row["S"]["N"]
             and s_raw["F"] == row["S"]["F"] and s_raw["decoder_Q"] == row["S"]["decoder_Q"], "S bill drift")

        # Full delivered-ID reconstruction catches C/S/D receipt drift before classification.
        for arm, report in (("C", candidate), ("S", s_raw), ("D", d_raw)):
            for offset in range(len(report["output_ids"])):
                absolute = report["prefill_Q"] + offset
                writer = final_writer(report["trace"], absolute)
                need(writer is not None and writer["token"] == report["output_ids"][offset], "delivered ID mismatch")
                verified_ids[arm] += 1
            chain = {}
            for event in report["trace"]:
                for position, old, new in event.get("updates") or []:
                    need((chain[position] if position in chain else MASK) == old, "update chain mismatch")
                    chain[position] = new
                    chain_writes[arm] += 1
        receipt_manifest.extend([
            {"arm": "C", "index": index, "path": str(receipt_path), "sha256": row["receipt"]},
            {"arm": "S", "index": index, "path": str(s_path), "sha256": stock_complete["cases"][s_path.name]},
            {"arm": "D", "index": index, "path": str(d_path), "sha256": stock_complete["cases"][d_path.name]},
        ])

        first = first_diff(row["first_difference"]["S"]["offset"], candidate, s_raw)
        compact_first = row["first_difference"]["S"]
        if first["kind"] == "token_difference":
            need(first["writer"]["role"] == compact_first["role"], "first-writer role drift")
            need(first["exposure"]["sampled_after_promotion"] == compact_first["later_head_sampled"],
                 "later-head-sample drift")
        else:
            need(compact_first.get("role") in ("identical", "candidate_ended"), "unexpected compact endpoint")
        first_rows.append({"index": index, "dataset": row["dataset"], "task_id": row["task_id"],
                           "C_correct": candidate["correct"], "S_correct": s_raw["correct"],
                           "C_vs_S": "C_only" if candidate["correct"] and not s_raw["correct"]
                                     else "S_only" if s_raw["correct"] and not candidate["correct"]
                                     else "same", **first})
        if s_raw["correct"] and not candidate["correct"]:
            s_only_ids.append(index)
            if first["kind"] == "token_difference" and first["writer"]["role"] == "successor" \
                    and not first["exposure"]["sampled_after_promotion"]:
                s_only_successor_unsampled_ids.append(index)
        if first["kind"] == "token_difference" and first["writer"]["role"] == "successor" \
                and not first["exposure"]["sampled_after_promotion"]:
            successor_unsampled_ids.append(index)

        # All delivered positions with an OPEN32 write that survives as the final ID.
        open_writes = {}
        for event in candidate["trace"]:
            if event["phase"] != "open32":
                continue
            for position, _, token in event.get("updates") or []:
                open_writes.setdefault(position, set()).add(token)
        for offset, token in enumerate(candidate["output_ids"]):
            absolute = candidate["prefill_Q"] + offset
            writer = final_writer(candidate["trace"], absolute)
            is_early_delivered = token in open_writes.get(absolute, set())
            if writer["role"] != "successor" or not is_early_delivered:
                continue
            witness = token_position_witness(candidate, offset)
            witness.update({"index": index, "C_correct": candidate["correct"], "S_correct": s_raw["correct"]})
            all_successor.append(witness)

    subsets = {
        "all90": list(range(90)),
        "C_vs_S_S_only_26": s_only_ids,
        "first_diff_successor_unsampled": successor_unsampled_ids,
    }
    first_stats = {}
    for name, ids in subsets.items():
        rows = [r for r in first_rows if r["index"] in ids]
        classifications = Counter(r["exposure"]["classification"] for r in rows if r["kind"] == "token_difference")
        projected = sum(r["exposure"]["projected_after_promotion"] for r in rows if r["kind"] == "token_difference")
        unsampled = sum(r["kind"] == "token_difference" and r["writer"]["role"] == "successor"
                        and not r["exposure"]["sampled_after_promotion"] for r in rows)
        structural = sum(r["kind"] == "token_difference" and r["writer"]["role"] == "successor"
                         and r["exposure"]["projected_after_promotion"]
                         and not r["exposure"]["sampled_after_promotion"] for r in rows)
        ordinary = sum(r["kind"] == "token_difference"
                       and r["exposure"]["ordinary_with_other_sampling_projection"] for r in rows)
        pure = sum(r["kind"] == "token_difference"
                   and r["exposure"]["classification"] == "pure_dirty_writeback_only" for r in rows)
        mixed = sum(r["kind"] == "token_difference"
                    and r["exposure"]["classification"] == "ordinary_other_sampling_and_pure_dirty_writeback"
                    for r in rows)
        lm = sum(r["exposure"]["unsampled_paid_lm_head_events"] for r in rows if r["kind"] == "token_difference")
        first_stats[name] = {
            "requests": len(ids), "token_differences": len(rows),
            "classification_counts": dict(sorted(classifications.items())),
            "successor_writer_unsampled_after_promotion": unsampled,
            "projected_after_promotion": projected,
            "structural_same_round_projection_unsampled": structural,
            "ordinary_with_other_sampling_projection": ordinary,
            "pure_dirty_writeback_only": pure,
            "ordinary_other_sampling_and_pure_dirty_writeback": mixed,
            "unsampled_paid_lm_head_position_events": lm,
            "recorded_top_token_logits": False,
        }

    all_stats = aggregate_positions(all_successor)
    result = {
        "schema": "llada-promotion-opportunity-q8-v1",
        "status": "read-only receipt accounting; not a causal or quality claim",
        "scope": ("Sealed Q8 C/S receipts only. The first differing delivered ID is a witness, "
                  "not an error cause. Projection/LM-head exposure is structural; no top-token "
                  "logits are archived in these receipts."),
        "inputs": {
            "pairs_path": str(pairs_path), "pairs_sha256": hashlib.sha256(pairs_raw).hexdigest(),
            "clean_root": str(clean_root), "stock_root": str(stock_root),
            "clean_seals": pairs["sources"],
            "clean_source_sha256": pairs["source_sha256"],
            "clean_audit_path": str(audit_path), "clean_audit_sha256": pairs["audit_sha256"],
            "run_manifest_path": str(run_manifest_path),
            "run_manifest_sha256": sha256_file(run_manifest_path),
            "run_manifest_schema": run_manifest["schema"],
            "receipt_manifest": receipt_manifest,
        },
        "panel": {"q": 8, "p": pairs["p"], "samples_sha256": SAMPLES_SHA, "requests": 90},
        "verification": {
            "delivered_ids_checked": verified_ids, "token_chain_writes_checked": chain_writes,
            "first_diff_raw_reproduced": sum(r["kind"] == "token_difference" for r in first_rows),
            "recorded_top_token_logits": False,
            "D_usage": "seal/identity/bill verification only; D trajectory is not an exposure comparator",
        },
        "counts": {
            "C_vs_S_S_only": len(s_only_ids),
            "C_vs_S_S_only_successor_writer_unsampled_after_promotion": len(s_only_successor_unsampled_ids),
            "C_vs_S_S_only_ids": s_only_ids,
            "C_vs_S_S_only_successor_writer_unsampled_ids": s_only_successor_unsampled_ids,
            "all90_first_diff_successor_writer_unsampled_after_promotion": len(successor_unsampled_ids),
            "all90_first_diff_successor_writer_unsampled_ids": successor_unsampled_ids,
            "all90_early_written_delivered_successor_tokens": len(all_successor),
        },
        "first_difference_stats": first_stats,
        "all_early_written_delivered_successor_stats": all_stats,
        "first_difference_rows": sorted(first_rows, key=lambda r: r["index"]),
    }
    rendered = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if output:
        Path(output).write_text(rendered)
    else:
        print(rendered, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--clean-root", required=True, type=Path)
    parser.add_argument("--stock-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run(args.pairs, args.clean_root, args.stock_root, args.output)


if __name__ == "__main__":
    main()
