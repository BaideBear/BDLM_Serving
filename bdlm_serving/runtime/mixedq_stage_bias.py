"""Stage preferences change reward, never the legal menu or its row bill."""

STAGE_ARMS = ("off", "open1", "open2", "open1-close", "close-only")
STAGE_FACTORIAL = ("off", "open1", "close-only", "open1-close")


def decoder_row_limit(physical, target, minimum, *, strict=False):
    if target is None:
        return physical
    if strict and minimum > target:
        raise RuntimeError(f"minimum legal decoder rows {minimum} exceed strict Q cap {target}")
    return min(physical, max(minimum, target))


def advance_block_rounds(head_rounds, tail_rounds, *, head_paid, tail_paid, promotion):
    """Credit a committed decoder wave, carrying an already-computed tail on promotion."""
    head_rounds += head_paid
    tail_rounds += tail_paid
    if promotion == 0:
        return head_rounds, tail_rounds
    if promotion == 1:
        return tail_rounds, 0
    if promotion != 2:
        raise ValueError("unexpected number of physical blocks advanced")
    return 0, 0


def stage_offer(mode, block, rounds, masks, successor, menu_width):
    if mode not in STAGE_ARMS:
        raise ValueError("unknown stage preference")
    if menu_width < 2:
        return "mandatory", 0
    if mode in ("open1-close", "close-only") and masks <= block // 4 and successor in ("spawn", "resident"):
        return "closing", 2 * block
    if rounds < (2 if mode == "open2" else 1) and masks:
        return "opening", block if mode not in ("off", "close-only") else 0
    return "middle", 0
