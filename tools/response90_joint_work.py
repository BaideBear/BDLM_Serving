"""Decompose the matched B/2B first decisions by physical block, on the archive host."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tools.response90_empirical import REPORTS, decisions, summary


def require(ok, why):
    if not ok:
        raise ValueError(why)


def block_arm(model, width, head, row, arm, bill, mask):
    """Return two block-local event records; never export positions or token IDs."""
    blocks = [dict(q=set(), sample=set(), m2t={}, t2t={}, revoked=set()) for _ in range(2)]

    def locate(p):
        k, offset = divmod(p-head, width)
        require(k in (0, 1), "row outside measured block pair")
        return blocks[k], offset

    require(bill["decoder_f"] == 1, "not a single decoder call; physical rows could recur")
    if model == "llada21":
        for name, key in (("q", "actual_rows"), ("sample", "sampled_rows")):
            for p in arm[key]:
                b, j = locate(p)
                b[name].add(j)
        for p, old, new in arm["updates"]:
            b, j = locate(p)
            require(old != new and new != mask, "unexpected LLaDA update or re-mask")
            b["m2t" if old == mask else "t2t"][j] = new
    else:
        require(len(arm["events"]) == len(arm["details"]) == 1, "unexpected multi-event decision")
        event, detail = arm["events"][0], arm["details"][0]
        ordinal = row["state"]["head"]["ordinal"]
        require(event["ordinal"] == ordinal and detail["event"] == event, "detail event mismatch")
        require(len(event["parts"]) == len(detail["parts"]), "missing part details")
        for a, p in zip(event["parts"], detail["parts"]):
            require(all(p[k] == val for k, val in a.items()), "details changed block event")
            k = a["ordinal"]-ordinal
            require(k in (0, 1), "bad block ordinal")
            b = blocks[k]
            sampled, after = a["sampled"], p["sampled_ids_after"]
            require(after is None or len(sampled) == len(after), "unmatched sampled IDs")
            ids = {} if after is None else dict(zip(sampled, after))
            b["q"].update(a["rows"])
            b["sample"].update(sampled)
            for name, key in (("m2t", "admitted"), ("t2t", "edited")):
                b[name].update({j: ids.get(j) for j in a[key]})
            b["revoked"].update(a["revoked"])
        reconstructed = {head+k*width+j for k, b in enumerate(blocks) for j in b["q"]}
        require(reconstructed == set(event["positions"]), "local and absolute decoder geometry disagree")
    for b in blocks:
        require(all(0 <= j < width for j in b["q"]) and b["sample"] <= b["q"]
                and (b["m2t"].keys() | b["t2t"].keys() | b["revoked"]) <= b["sample"],
                "edit outside sampled rows")
    for key, expected in (("q", "decoder_q"), ("m2t", "m2t"), ("t2t", "t2t")):
        require(sum(len(b[key]) for b in blocks) == bill[expected], "per-block work mismatches "+expected)
    return blocks


def effects(model, header, row, arms, bills, tail_offsets=False):
    width = summary.BASE[model][-1]
    h = row["state"]["head"]
    head = h["start"] if isinstance(h, dict) else h
    lo, hi = [block_arm(model, width, head, row, arms[q], bills[q], header["mask_id"])
              for q in (width, 2*width)]
    require(not lo[1]["q"] and hi[1]["q"], "B/2B pair does not have the required geometry")
    out = Counter(anchors=1)
    for name, blocks, v in (("b", lo, bills[width]), ("two_b", hi, bills[2*width])):
        for role, block in zip(("head", "tail"), blocks):
            for metric, value in block.items():
                out[f"{name}_{role}_{metric}"] = len(value)
        for x in ("dN", "encoder_f", "encoder_q", "decoder_f"):
            if v.get(x) is not None:
                out[f"{name}_{x}"] = v[x]
    if tail_offsets:
        for metric, positions in hi[1].items():
            for j in positions:
                out[f"offset_{4*j//width}_{metric}"] += 1
            require(sum(out[f"offset_{k}_{metric}"] for k in range(4)) ==
                    out[f"two_b_tail_{metric}"], "tail offset partition lost rows")
    # Compare the identities of recorded admissions/edits on the *same* head, not just totals.
    for key in ("m2t", "t2t"):
        a, b = lo[0][key], hi[0][key]
        out[f"head_{key}_changed_set"] = int(a.keys() != b.keys())
        common = a.keys() & b.keys()
        paired = [j for j in common if a[j] is not None and b[j] is not None]
        out[f"head_{key}_common_positions"] = len(common)
        out[f"head_{key}_compared_ids"] = len(paired)
        out[f"head_{key}_different_ids"] = sum(a[j] != b[j] for j in paired)
    def net(b):
        return len(b["m2t"])-len(b["revoked"])
    d = net(hi[0])-net(lo[0])
    tail = net(hi[1])
    for tag, test in (("head_net_more", d > 0), ("head_net_equal", d == 0), ("head_net_less", d < 0),
                      ("tail_net_positive", tail > 0), ("tail_m2t_positive", bool(hi[1]["m2t"])),
                      ("tail_net_positive_head_net_less", tail > 0 and d < 0),
                      ("b_head_sample_2b_only_tail_sample", bool(lo[0]["sample"]) and
                       not hi[0]["sample"] and bool(hi[1]["sample"])),
                      ("tail_projected_no_sampling", not hi[1]["sample"])):
        out[tag] = int(test)
    return out


def census(model, root, manifest, tail_offsets=False):
    accumulated, items = defaultdict(Counter), defaultdict(set)
    by_mask, mask_items = defaultdict(Counter), defaultdict(set)
    for i, orig, path, mode, _, header, row, arms, bills in decisions(model, root, manifest):
        if mode not in ("can_open", "resident"):
            continue
        v = effects(model, header, row, arms, bills, tail_offsets)
        h = row["state"]["head"]
        mask = "M>0" if (h if isinstance(h, dict) else row["state"])["M"] else "M=0"
        for cohort in (("full90", "original30") if orig else ("full90",)):
            for mother in (path, "all"):
                k = cohort, mother, mode
                accumulated[k].update(v)
                items[k].add(i)
            k = cohort, mode, mask
            by_mask[k].update(v)
            mask_items[k].add(i)
    raw = manifest.with_suffix(".json").read_bytes()
    require(sha256(raw).hexdigest() == REPORTS[model], "unsealed reference report")
    ref = json.loads(raw)["models"][model]["paths"]
    for path, cohorts in ref.items():
        for cohort, reference in cohorts.items():
            refpair = reference["same_state_b_vs_2b"]
            totals = Counter()
            for mode in ("can_open", "resident"):
                totals.update(accumulated.get((cohort, path, mode), {}))
            require(totals["anchors"] == refpair["anchors"], "paired coverage mismatch")
            for qkey, arm in refpair["by_q"].items():
                tag = "b" if int(qkey) == summary.BASE[model][-1] else "two_b"
                for raw_key, key in (("decoder_q", "q"), ("m2t", "m2t"), ("t2t", "t2t")):
                    expect = arm["metrics"][raw_key]["total"] or 0
                    require(sum(totals[f"{tag}_{r}_{key}"] for r in ("head", "tail")) == expect,
                            f"{cohort}/{path}/{tag}/{key} budget mismatch")
                for key in ("dN", "decoder_f", "encoder_f", "encoder_q"):
                    require(totals.get(f"{tag}_{key}") == arm["metrics"][key]["total"],
                            f"{cohort}/{path}/{tag}/{key} bill or observability mismatch")
    for c, p, mode in accumulated:
        if p == "all":
            total = Counter()
            for m in ("M=0", "M>0"):
                total.update(by_mask.get((c, mode, m), {}))
            require(total == accumulated[c,p,mode], "predecision mask groups do not partition the observations")
    if tail_offsets:
        return dict(model=model, schema="response90-2b-probe-tail-offset-v1",
                    groups=[dict(cohort=c, path=p, mode=m, anchors=v["anchors"],
                                 questions=len(items[c,p,m]), bands=[
                                     {s:v[f"offset_{k}_{s}"] for s in ("q","sample","m2t","t2t","revoked")}
                                     for k in range(4)])
                            for (c,p,m), v in sorted(accumulated.items())])
    return dict(model=model, schema="response90-joint-work-v2",
                predecision_mask=[dict(cohort=c, mode=m, head_mask=s, questions=len(mask_items[c,m,s]), **v)
                                  for (c,m,s), v in sorted(by_mask.items())],
                groups=[dict(cohort=c, path=p, mode=m, questions=len(items[c,p,m]), **v)
                        for (c,p,m), v in sorted(accumulated.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=REPORTS)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tail-offsets", action="store_true", help="2B candidate's tail work by physical quarter")
    args = parser.parse_args()
    print(json.dumps(census(args.model, args.root, args.manifest, args.tail_offsets), ensure_ascii=True, sort_keys=True,
                     indent=2, allow_nan=False))
