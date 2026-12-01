"""One-decision work known before projection. No logits or policy changes."""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Work:
    kind: str
    decoder_q: int
    decoder_f: int
    delivered: Optional[int]
    verify: Optional[Tuple[int, int]] = None


def llada_writeback(q, *, ordinary, resident_tail, pending_eos, ids, eligible,
                    initialized, dirty, mask_id, eos_ids, special_ids):
    """Masks are block-local bitmaps; IDs include prompt rows, which never deliver."""
    if ordinary is not True or resident_tail is not False or pending_eos is not False or q not in (4, 8, 16, 32):
        return None
    if dirty is None or initialized is None or eligible is None:
        return None
    if (not 0 < len(ids) <= 32 or not eos_ids or mask_id not in special_ids
            or not set(eos_ids) <= set(special_ids)
            or any(type(x) is not int or not 0 <= x < 1 << len(ids)
                   for x in (dirty, initialized, eligible))):
        raise ValueError("invalid tokenizer or LLaDA row geometry")
    if eligible & ~initialized or dirty & ~eligible or not dirty:
        return None
    active = [t for j, t in enumerate(ids) if eligible & (1 << j)]
    if any(t == mask_id or t in eos_ids for t in active):
        return None
    debt = bin(dirty).count("1")
    n = sum(t not in special_ids for t in active) if q >= debt else 0
    return Work("writeback", min(q, debt), 1, n)


def gemma_close(q, *, missing_masks, rebuild, cursor, dirty, parked_tail, joint):
    """One ResponseRequest close projection; dirty is the physical head bitmap,
    including cold debt. Caller supplies *legal* offers. No verification logits
    are available here, so most verification plans do not know delivery."""
    if q not in (32, 64, 128, 256, 512) or missing_masks != 0 or rebuild is not False:
        return None
    if cursor is None or dirty is None:
        return None
    if (type(cursor) is not int or not 0 <= cursor < 256 or type(dirty) is not int
            or not 0 <= dirty < (1 << 256) or (cursor and dirty)
            or type(parked_tail) is not bool or type(joint) is not bool
            or joint != (q == 512) or (joint and parked_tail)):
        raise ValueError("invalid Gemma close plan")
    if joint:
        return Work("full_verify", 512, 1, None, (cursor, 256))
    used = bin(dirty).count("1")
    if used > q:
        return Work("drain", q, 1, 0)
    end = cursor
    while end < 256:
        overlap = dirty & (1 << end)
        if not overlap and used == q:
            break
        used += int(not overlap)
        end += 1
    if end == cursor:
        return Work("drain", used, 1, 0)
    if end == 256:
        return Work("full_verify", used, 1, None, (cursor, end))
    # Both single-head and parked-tail partial closes check EOS only at this point.
    check_eos = end >= q
    return Work("partial_eos" if check_eos else "partial_no_stop", used, 1,
                None if check_eos else 0, (cursor, end))


def action_key(low, high):
    if high is None or (low is not None and low.kind == "writeback") or high.kind == "writeback":
        return None
    return (low.kind + ":" if low is not None else "") + high.kind


def exact_rate(low, high):
    """None means unavailable, never zero-imputed."""
    if high is None or high.delivered is None or (low is not None and low.delivered is None):
        return None
    # Positive delivery is only certified on LLaDA, which has no encoder here.
    return high.delivered / high.decoder_f - (low.delivered / low.decoder_f if low else 0)
