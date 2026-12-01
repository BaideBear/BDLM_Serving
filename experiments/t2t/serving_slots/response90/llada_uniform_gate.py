"""Certify a spawn observation against its full pre-update head context."""


def certify(observed, full_rows, mother_rows, reference):
    full = tuple(full_rows)
    rows = tuple(mother_rows)
    den = observed["den"]
    if den == 0 or (observed["complete"] and rows == full):
        return dict(observed, context="empty_pre_mask" if not den else "full_mother",
                    observation_F=0, observation_Q=0)
    ref = reference()
    if (not ref or ref.get("den") != den or ref.get("seen") != den
            or ref.get("block_start") != observed["block_start"]
            or ref.get("source") != "shadow" or not ref.get("complete")
            or ref.get("F") != 1 or ref.get("Q") != len(full)):
        raise RuntimeError("missing matching dense pre-update gate observation")
    return dict(ref, context="full_reference", observation_F=ref["F"], observation_Q=ref["Q"],
                mother_rows=len(rows), mother_seen=observed["seen"],
                mother_num=observed["num"], mother_fired=observed["fired"])
