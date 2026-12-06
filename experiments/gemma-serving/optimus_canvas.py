"""Gemma model-side input tokens for the native Optimus IBS controller."""
from __future__ import annotations

import torch


class GemmaCanvas:
    """One request's vocabulary noise. Positions are relative to prompt end."""

    def __init__(self, *, seed, vocab_size, block_size, output_cap, device):
        if min(vocab_size, block_size, output_cap) <= 0:
            raise ValueError("invalid Gemma canvas dimensions")
        self.device = torch.device(device)
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        # Same draw shapes and ordering as the archived Gemma IBS adapter.
        self._ids = torch.cat([self._noise((1, block_size)) for _ in
                               range((output_cap + block_size - 1) // block_size)], dim=1)[0]

    def _noise(self, shape):
        return torch.randint(0, self.vocab_size, shape, dtype=torch.long,
                             device=self.device, generator=self.generator)

    def cover_native_window(self, end):
        """A final native physical block can extend past the delivery cap."""
        while end > self._ids.numel():
            self._ids = torch.cat((self._ids, self._noise((1, self.block_size))[0]))

    def inputs(self, relative_positions):
        return self._ids.index_select(0, relative_positions)

    def settle_evaluated_masks(self, relative_positions, proposal_ids, accepted):
        """All three arrays come from native unmasking; no local selection."""
        if (relative_positions.ndim != 1 or proposal_ids.shape != relative_positions.shape or
                accepted.shape != relative_positions.shape or accepted.dtype != torch.bool or
                proposal_ids.dtype != torch.long or relative_positions.dtype != torch.long or
                any(x.device != self._ids.device for x in (relative_positions, proposal_ids, accepted))):
            raise ValueError("native canvas outputs do not align")
        if relative_positions.numel():
            # Draw for ALL evaluated unresolved rows, including successful ones.
            # Otherwise the next wave sees a different random stream.
            noise = self._noise(proposal_ids.shape)
            self._ids.index_copy_(0, relative_positions, torch.where(accepted, proposal_ids, noise))
