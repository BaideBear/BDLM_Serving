"""Check the actual two-block treatment independently of the LLaDA runner."""

B = 32


def head_mark(row):
    head = row["state"]["head"]
    if isinstance(head, dict):
        return head["start"], head["M"]
    return head, row["state"]["M"]


def clipped_padding_signal(row, origin, cap, previous):
    """A physical-mask gate from padding is not a request-level 2B permission."""
    if row["path"] != "native":
        return False
    head, _ = head_mark(row)
    end = origin + cap
    g = row.get("gate") or {}
    den, num = g.get("den"), g.get("num")
    return (previous == (head, 0) and head < end < head + B
            and row["state"].get("valid") == end - max(head, origin)
            and row["mother"].get("phase") == "denoise" and row["mother"]["F"] == 1
            and 64 not in row["menu"] and g.get("source") == "mother"
            and g.get("block_start") == head and g.get("complete") is True
            and type(den) is int and type(num) is int and 0 < num <= den <= head + B - end
            and g.get("seen") == den and g.get("fired") is True and 5*num >= 4*den)


def uniform_gate_issues(row, origin, cap, previous):
    """Check both missing and extra offers, and the context/evidence of each gate."""
    state = row["state"]
    head, _ = head_mark(row)
    # Before the first tick the generated rows of the prompt's last/current
    # block are all MASK. A real promotion clears the prior block's signal.
    if previous is None:
        start = origin // B * B
        previous = (start, min(start + B, origin + cap) - origin)
    gate = row.get("gate")
    if previous[0] != head or not state["succ_openable"]:
        valid = gate is None and 64 not in row["menu"]
        return [] if valid else ["llada_uniform_gate_without_eligible_head"]
    if not isinstance(gate, dict):
        return ["llada_uniform_missing_pre_head_gate"]
    den, num, ctx = gate.get("den"), gate.get("num"), gate.get("context")
    if (type(den) is not int or den != previous[1] or type(num) is not int
            or not 0 <= num <= den or gate.get("seen") != den
            or gate.get("complete") is not True or gate.get("block_start") != head):
        return ["llada_uniform_invalid_pre_mask_counts"]
    fired = bool(den and 5*num >= 4*den)
    if gate.get("fired") is not fired or (64 in row["menu"]) != fired:
        return ["llada_uniform_gate_menu_disagrees"]
    full = list(range(max(head, origin), min(head+B, origin+cap)))
    if ctx in ("empty_pre_mask", "full_mother"):
        ok = (gate.get("source") == "mother" and gate.get("observation_F") == 0
              and gate.get("observation_Q") == 0 and ((ctx == "empty_pre_mask") == (den == 0))
              and (not den or row["mother"]["selected_rows"] == full))
    elif ctx == "full_reference":
        ok = (den > 0 and gate.get("source") == "shadow"
              and gate.get("F") == gate.get("observation_F") == 1
              and gate.get("Q") == gate.get("observation_Q") == len(full)
              and type(gate.get("wall_ms")) in (int, float) and gate["wall_ms"] >= 0
              and gate.get("mother_rows") == len(row["mother"]["selected_rows"]))
    else:
        ok = False
    return [] if ok else ["llada_uniform_unverified_attention_context"]


def issues(row, origin, cap, previous=None):
    head, _ = head_mark(row)
    gate = row.get("gate") or {}
    errors = []
    if (row["path"] == "native" and previous == (head, 0)
            and row["mother"]["F"] == 1 and gate.get("fired") is True
            and not clipped_padding_signal(row, origin, cap, previous)):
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
    if row["path"] == "native" and row.get("action") == "refresh":
        sampled = a.get("sampled_rows") or []
        if len(sampled) != len(expected) or set(sampled) != expected:
            errors.append("llada_native_q64_not_paid_post_edit")
        retired, promoted = a.get("retired") or [], a.get("promoted") or []
        if (head in retired) != (head + B in promoted):
            errors.append("llada_native_q64_missing_successor_settlement")
        if head in retired and any(head <= u[0] < head + B for u in a.get("updates", [])):
            errors.append("llada_native_q64_retired_dirty_head")
    return errors
