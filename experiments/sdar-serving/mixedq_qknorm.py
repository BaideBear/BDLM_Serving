"""SGLang SDAR eager TP1 Q/K normalization for the pre-fused-QK Mixed-Q checkout."""


def apply_qk_norm(q, k, q_norm, k_norm, head_dim, alt_stream=None):
    if alt_stream is not None:
        import torch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("SDAR Mixed-Q adapter supports eager execution only")
    return (q_norm(q.reshape(-1, head_dim)).view(q.shape),
            k_norm(k.reshape(-1, head_dim)).view(k.shape))
