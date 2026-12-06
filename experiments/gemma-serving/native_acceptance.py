"""Read-only accounting at the archived native-response denoising boundary.

Reference: response90/gemma_formal.py NativeMother.work (lines 482..491).
M2T is accepted_now & ~accepted_before, with None meaning no prior acceptance.
All B256 physical positions count, including special IDs and positions after a
future EOS. Revocation followed by reacceptance counts again. This is a sampler
transition ledger, never final output length, a monotonic bitmap, or native TPF.
"""
from contextlib import contextmanager


M2T_BOUNDARY = {
    "source": "experiments/t2t/serving_slots/response90/gemma_formal.py:NativeMother.work",
    "rule": "sum(accepted_now & ~accepted_before); None -> all False",
    "scope": "entire B256 canvas per native denoising call; no EOS/special/pad filter",
    "revocation": "allowed; later reacceptance counts again",
    "observation": "cloned mask before, read mask after original _denoising_step; no sampler mutation",
}


def mask_transition_count(before, after):
    """Operate on the sampler's boolean tensors; consume no random numbers."""
    if tuple(after.shape) != (1, 256):
        raise ValueError("expected the real native batch-one B256 accept mask")
    if before is not None and tuple(before.shape) != tuple(after.shape):
        raise ValueError("accept mask geometry changed inside a denoising step")
    new = after if before is None else after & ~before
    return int(new.sum().item())


@contextmanager
def observe_acceptance(model, record):
    """Return the original result object and restore the exact attribute owner.

    ``record(kwargs, count)`` runs on the native request's thread, after native
    sampling/renoising/stopping have completed, while its RNG lock is held.
    """
    original = model._denoising_step
    owned = "_denoising_step" in vars(model)

    def step(*args, **kwargs):
        if args:
            raise ValueError("pinned native denoising uses keyword arguments")
        old = kwargs["sampler"].accepted_token_mask
        before = None if old is None else old.detach().clone()
        result = original(**kwargs)
        record(kwargs, mask_transition_count(before, kwargs["sampler"].accepted_token_mask))
        return result

    model._denoising_step = step
    try:
        yield
    finally:
        if owned:
            model._denoising_step = original
        else:
            del model._denoising_step
