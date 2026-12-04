"""Selected-row LLaDA 2.1 edits for the pinned Optimus engine."""

import torch


def selected_edits(inputs, hidden_states, get_logits, output_starts, mask_id, edit_allowed=None):
    """Use the original packed query order to locate editable generated tokens."""
    lengths = inputs.processing_q_lens
    positions = inputs.processing_indices
    if lengths is None or positions is None:
        raise RuntimeError("T2T requires Optimus' delayed-cache processing plan")
    batch = lengths.numel()
    tokens = inputs.input_ids.reshape(batch, -1)
    seq = torch.repeat_interleave(torch.arange(batch, device=positions.device), lengths,
                                  output_size=positions.numel())
    old = tokens[seq, positions]
    generated = inputs.history_lengths[seq] + positions >= output_starts[seq]
    if edit_allowed is not None:
        generated &= edit_allowed[seq]
    packed_rows = torch.nonzero(generated & (old != mask_id), as_tuple=True)[0]
    destinations, replacements = [], []
    for part in packed_rows.split(256):
        if part.numel() == 0:
            continue
        logits = get_logits(hidden_states.index_select(1, part)).squeeze(0).float()
        proposal = logits.argmax(dim=-1)
        probability = logits.softmax(dim=-1).gather(-1, proposal.unsqueeze(-1)).squeeze(-1)
        changed = (probability > .5) & (proposal != old[part]) & (proposal != mask_id)
        dense = seq[part] * tokens.shape[1] + positions[part]
        destinations.append(dense[changed])
        replacements.append(proposal[changed])
    if not destinations:
        return positions.new_empty((0,)), old.new_empty((0,))
    return torch.cat(destinations), torch.cat(replacements)


def finish_step(before, tokens, after, edits, block_size, batch, mask_id, masked, unmasked, cached):
    """Treat a block as delivered only after its current token versions were encoded."""
    rows = after.view(batch, -1)
    old_head = before.view_as(rows)[:, :block_size]
    head = rows[:, :block_size]
    edited = torch.zeros_like(after, dtype=torch.bool)
    edited[edits] = True
    edited_head = edited.view_as(rows)[:, :block_size]
    tokens_head = tokens.view_as(rows)[:, :block_size]
    confirmed = ((old_head != masked).all(dim=1)
                 & (tokens_head != mask_id).all(dim=1)
                 & ~edited_head.any(dim=1))
    after.masked_fill_(tokens == mask_id, masked)
    after.masked_fill_(edited & (tokens != mask_id), unmasked)
    head.masked_fill_((head == cached) & ~confirmed[:, None], unmasked)
    head.masked_fill_(confirmed[:, None], cached)
    m2t = ((before == masked) & (after != masked) & (tokens != mask_id)).sum()
    return edited, confirmed, m2t
