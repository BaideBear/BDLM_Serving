"""Check the actual two-block treatment independently of the LLaDA runner."""

B = 32


def head_mark(row):
    head = row["state"]["head"]
    if isinstance(head, dict):
        return head["start"], head["M"]
    return head, row["state"]["M"]


def issues(row, origin, cap, previous=None):
    head, _ = head_mark(row)
    gate = row.get("gate") or {}
    errors = []
    if (row["path"] == "native" and previous == (head, 0)
            and row["mother"]["F"] == 1 and gate.get("fired") is True):
        errors.append("llada_stale_native_gate_after_empty_mask")
    if 64 not in row["menu"]:
        if row["state"].get("succ_resident") and row["path"] == "flow2":
            errors.append("llada_missing_resident_q64")
        return errors
    if not row["state"].get("succ_resident"):
        den, num = gate.get("den"), gate.get("num")
        if not (type(den) is int and type(num) is int and 0 < num <= den
                and gate.get("seen") == den and gate.get("complete") is True
                and gate.get("fired") is True and gate.get("block_start") == head
                and 5*num >= 4*den):
            errors.append("llada_unwitnessed_cold_q64")
    # Prompt rows have already been paid. The last resident successor can be
    # clipped by cap. Neither fact permits a 2B treatment with just one block.
    hi = min(origin + cap, head + 2*B)
    expected = set(range(max(origin, head), hi))
    arms = [a for a in row["scan"] if a.get("offer") == 64]
    if len(arms) != 1:
        return errors + ["llada_q64_arm_count"]
    a = arms[0]
    for key in ("selected_rows", "actual_rows", "KV_written_rows"):
        values = a.get(key)
        if (hi <= head+B or max(origin, head) >= head+B or not isinstance(values, list)
                or len(values) != len(expected) or set(values) != expected):
            errors.append("llada_q64_not_two_physical_blocks")
            break
    if a.get("phase") not in ("dense_joint", "refresh_joint") or a.get("Q") != len(expected):
        errors.append("llada_q64_not_dense_joint")
    return errors
