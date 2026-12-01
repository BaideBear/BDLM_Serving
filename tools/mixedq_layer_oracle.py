"""Measure attention-only error on real native intermediate tensors, outside timing."""
from contextlib import contextmanager


@contextmanager
def observe_seed(runner, batch, results, candidates):
    import torch
    from sglang.srt.layers.radix_attention import RadixAttention
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    n, b = batch.batch_size, 32
    pos = tuple(range(0, b, 4))
    selected = [i*b+j for i in range(n) for j in pos]
    meta = GroupedAttention([len(pos)]*n, batch.out_cache_loc.reshape(n, b).tolist(), "cuda")
    ops = {}
    handles = []

    def capture(layer, inputs, output):
        q, _, _, fb = inputs[:4]
        if fb is not batch:
            raise RuntimeError("unexpected reference batch")
        keys, values = fb.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        q = q.view(n*b, 16, 128)[selected]
        q_ref = q.float().reshape(n, len(pos), 16, 128).transpose(1, 2)
        kv = [x[batch.out_cache_loc].reshape(n, b, 4, 128).float()
              .transpose(1, 2).repeat_interleave(4, dim=1) for x in (keys, values)]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            ref = torch.nn.functional.scaled_dot_product_attention(q_ref, *kv, scale=layer.scaling)
        ref = ref.transpose(1, 2).reshape(len(selected), -1)
        def error(x):
            return ((x.reshape_as(ref).float()-ref).norm(dim=1)/ref.norm(dim=1)).max().item()
        metrics = {"native": error(output[selected])}
        for name in candidates:
            try:
                if name not in ops:
                    ops[name] = meta.prepare(name, 16, 4, 128, torch.bfloat16, scale=layer.scaling)
                metrics[name] = error(ops[name](q, keys, values))
            except (RuntimeError, ImportError, AssertionError) as exc:
                metrics[name] = {"error": str(exc)}
        results[str(layer.layer_id)] = metrics

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for layer in runner.model.modules():
            if isinstance(layer, RadixAttention):
                handles.append(layer.register_forward_hook(capture))
        yield
    finally:
        for h in handles:
            h.remove()
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
