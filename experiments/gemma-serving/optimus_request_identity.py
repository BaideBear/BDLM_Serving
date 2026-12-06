"""Carry native Optimus identities to Gemma through LMDeploy's model_metas."""
from contextlib import contextmanager
from functools import wraps


KEY = "bdlm_gemma_native_identity"


def read_identities(model_metas):
    """Return (session_id, seq_id) in packed request order; never guess IDs."""
    pairs = []
    for meta in model_metas:
        pair = meta.get(KEY) if isinstance(meta, dict) else None
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2 or
                any(type(x) is not int for x in pair)):
            raise ValueError("missing or invalid native Gemma request identity")
        pairs.append(tuple(pair))
    if len(set(pairs)) != len(pairs):
        raise ValueError("duplicate native Gemma request identity")
    return tuple(pairs)


def bind_identities(messages, inputs):
    metas = inputs.model_metas
    if metas is None or len(messages) != len(metas):
        raise ValueError("native messages and model metadata are not aligned")
    result = []
    for msg, existing in zip(messages, metas, strict=True):
        meta = {} if existing is None else dict(existing)
        ident = (msg.session_id, msg.seq_id)
        if KEY in meta and read_identities([meta])[0] != ident:
            raise ValueError("stale Gemma request identity in native metadata")
        meta[KEY] = ident
        result.append(meta)
    read_identities(result)
    # The source dicts belong to SchedulerSequence. Only mutate the returned
    # model inputs, never the controller or its pinned selection buffers.
    inputs.model_metas = result
    return inputs


@contextmanager
def identity_transport(maker):
    """Scope to one Gemma InputsMakerAsync instance, not the scheduler class."""
    name = "create_model_inputs"
    was_local = name in vars(maker)
    original = getattr(maker, name)

    @wraps(original)
    def create_model_inputs(messages, is_prefill):
        return bind_identities(messages, original(messages, is_prefill))

    setattr(maker, name, create_model_inputs)
    try:
        yield
    finally:
        if was_local:
            setattr(maker, name, original)
        else:
            delattr(maker, name)
