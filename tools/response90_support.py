"""Coarse state occupancy, separate from prediction inputs or response labels."""
from collections import Counter


def band(x, width):
    if x == 0:
        return 0
    if 4*x <= width:
        return 1
    if 4*x <= 3*width:
        return 2
    return 3 if x < width else 4


def block_key(b, width, fallback_valid):
    valid = b.get("valid", b.get("size", fallback_valid))
    values = [b[k] for k in ("M", "U", "D")]
    if not (type(valid) is int and 0 < valid <= width
            and all(type(x) is int and 0 <= x <= valid for x in values)
            and values[1]+values[2] <= valid):
        raise ValueError("invalid state geometry")
    return (valid < width, *(band(x, width) for x in values))


def cell(model, row, prompt, cap):
    state = row["state"]
    width = 256 if model == "gemma" else 32
    head, tail = state["head"], state.get("tail") if model == "gemma" else state.get("successor")
    if not isinstance(head, dict):
        head = dict(state, start=head)
    start = head["start"]
    valid = min(start+width, prompt+cap) - max(start, prompt) if prompt is not None else width
    has_joint = width*2 in row["offers" if model == "gemma" else "menu"]
    mode = (("resident" if has_joint else "parked") if tail is not None else
            ("can_open" if has_joint else "head_only"))
    return mode, block_key(head, width, valid), block_key(tail, width, None) if tail is not None else ()


def fold(cases):
    totals, questions, longest = Counter(), Counter(), Counter()
    for counts in cases:
        totals.update(counts)
        questions.update(counts.keys())
        for key, n in counts.items():
            longest[key] = max(longest[key], n)
    return dict(anchors=sum(totals.values()), observed_cells=len(totals),
                cells_from_one_question=sum(n == 1 for n in questions.values()),
                block_key=["clipped", "M_band", "U_band", "D_band"],
                bands=["0", "(0,1/4]", "(1/4,3/4]", "(3/4,1)", "1"],
                denominator="physical block size B; empty tail means no resident successor",
                cells=[dict(mode=k[0], head=k[1], tail=k[2] or None, anchors=totals[k],
                            questions=questions[k], max_anchors_from_one_question=longest[k])
                       for k in sorted(totals)])


def paired(reference, target):
    """Compare only questions with two audited paths, counting target anchors once each."""
    common = sorted(reference.keys() & target.keys())
    report = {"matched_questions": len(common)}
    for view in ("full_state", "head_mask_only"):
        def key(cell):
            return cell if view == "full_state" else cell[1][:2]  # clipped flag and M band
        ref_sets = {i: {key(c) for c in reference[i]} for i in common}
        ref_pool = set().union(*ref_sets.values())
        target_pool = set()
        anchors = same_novel = pool_novel = questions_novel = 0
        for i in common:
            new_here = 0
            for c, n in target[i].items():
                k = key(c)
                target_pool.add(k)
                anchors += n
                if k not in ref_sets[i]:
                    new_here += n
                if k not in ref_pool:
                    pool_novel += n
            same_novel += new_here
            questions_novel += bool(new_here)
        report[view] = dict(reference_cells=len(ref_pool), target_cells=len(target_pool),
            shared_cells=len(ref_pool & target_pool), target_only_cells=len(target_pool - ref_pool),
            target_anchors=anchors, unseen_in_same_question_reference=same_novel,
            unseen_in_any_paired_reference=pool_novel, questions_with_same_question_novelty=questions_novel)
    return report


def joint(cases):
    """How much support remains if one of the three mother policies is omitted?"""
    paths = ("native", "flow_w2", "uniform")
    common = set.intersection(*(set(cases[p]) for p in paths))
    result = {"matched_questions": len(common)}
    for name, joint_only in (("all", False), ("eligible_2b", True)):
        pools = {p: set() for p in paths}
        per_question, anchors = {}, Counter()
        for i in common:
            counts = Counter()
            for p in paths:
                for cell, n in cases[p][i].items():
                    if joint_only and cell[0] not in ("can_open", "resident"):
                        continue
                    pools[p].add(cell)
                    counts[cell] += n
            per_question[i] = set(counts)
            anchors.update(counts)
        support = Counter(k for seen in per_question.values() for k in seen)
        excluded = {}
        for p in paths:
            others = set.union(*(pool for other, pool in pools.items() if other != p))
            unique = pools[p] - others
            excluded[p] = dict(cells_without_path=len(others), cells_unique_to_path=len(unique),
                unique_anchors=sum(anchors[k] for k in unique),
                unique_cells_from_one_question=sum(support[k] == 1 for k in unique),
                questions_hitting_unique=sum(bool(s & unique) for s in per_question.values()))
        result[name] = dict(observed_cells=len(support), anchors=sum(anchors.values()),
            cells_from_one_question=sum(n == 1 for n in support.values()),
            questions_with_anchors=sum(bool(s) for s in per_question.values()), leave_one_out=excluded)
    return result
