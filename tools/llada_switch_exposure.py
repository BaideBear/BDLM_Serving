"""Count measured action opportunities on *accepted* switch shards, without output IDs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tools.response90_llada_switch import ARMS, read_object, run


def exposure(roots):
    run(roots)  # Includes policy replay, terminal and bill checks before any counting.
    counts = {k: Counter() for k in ARMS}
    paired = Counter()
    for root in roots:
        for path in sorted(root.glob("pair-*.json")):
            arms = read_object(path)["arms"]
            for name, arm in arms.items():
                local = Counter()
                for m, d, eos_pending, q, actual, dn in arm["steps"]:
                    if m or eos_pending:
                        continue
                    if d == 0 or actual != min(d, q):
                        raise ValueError(f"head drain semantics mismatch: {path.name} {name}")
                    local["eligible"] += 1
                    local["lt16" if d < 16 else "eq16" if d == 16 else "gt16"] += 1
                    if q == 16:
                        local["q16"] += 1
                        if d > 16:
                            local["q16_clipped"] += 1
                            local["q16_clipped_immediate_Q"] += d - actual
                counts[name].update(local)
                counts[name]["requests"] += 1
                counts[name]["requests_gt16"] += bool(local["gt16"])
                counts[name]["requests_q16_clipped"] += bool(local["q16_clipped"])
            left, right = (arms[k]["steps"] for k in ("blind", "debt"))
            # Only compare the complete width sequences, never equate two states by step number.
            nominal_equal = [s[3] for s in left] == [s[3] for s in right]
            width_equal = [s[4] for s in left] == [s[4] for s in right]
            ids_equal = arms["blind"]["ids_sha"] == arms["debt"]["ids_sha"]
            paired["requests"] += 1
            paired["identical_nominal_sequence"] += nominal_equal
            paired["identical_actual_width_sequence"] += width_equal
            paired["nominal_differs_widths_equal"] += not nominal_equal and width_equal
            paired["identical_widths_different_output"] += width_equal and not ids_equal
    return dict(arms={k: dict(v) for k, v in counts.items()}, blind_debt=dict(paired))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs=2)
    print(json.dumps(exposure(p.parse_args().roots), indent=2, sort_keys=True))
