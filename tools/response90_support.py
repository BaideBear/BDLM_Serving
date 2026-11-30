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
