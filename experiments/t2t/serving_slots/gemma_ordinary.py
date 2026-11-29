"""Bind the common policy to a physical Gemma decoder call, before projection."""
from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.unified_rows import Block


def project_sparse_head(req, head, start, q, run):
    """Ordinary fixed-budget call; `run` projects the supplied addresses.

    The caller owns terminal verification, promotion and encoder epochs. Reject
    a parked successor here: discarding its unpaid writes on a downshift would
    make standalone fixed-budget qualification invalid for switching.
    """
    b = 256
    if (req.tail is not None or req.rebuild or req.ablation != "00" or req.head_first
            or req.reuse_paid_masks or req.prefix_order != "right" or not 0 < q < b
            or not head.can_sample or head.sampler.phase != "sample" or head.ordinal != req.ordinal
            or start != req.origin+b*req.ordinal):
        raise ValueError("Expected a single ordinary sparse Gemma head in its current epoch")
    rows = head.rows
    span = frozenset(range(start, start+b))
    accepted = {start+i for i in rows.accepted}
    resident = {start+i for i in rows.initialized}
    dirty = {start+i for i in rows.dirty}
    if not accepted <= resident or not dirty <= resident or not resident <= span:
        raise ValueError("Invalid accepted, writeback or resident row")
    block = Block(start, b, span-accepted, dirty, resident)
    call = ordinary_call(q, b, [block], sampling_open=True, law=req.law, frontier_width=0,
                         separate_first_visits=True, resample_paid=True)
    if not call.rows or call.full:
        raise RuntimeError("Invalid sparse decoder decision")
    cold = tuple(i for i in call.rows if i not in resident)
    return run("sparse" if call.sampled else "drain", call.rows, call.sampled, call.optional_prefix, cold)
