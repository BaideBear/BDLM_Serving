"""Retain SGLang slot allocation while Gemma owns the physical K/V storage."""

import logging

from sglang.srt.mem_cache.memory_pool import KVCache

from .gemma_entry import DiffusionGemmaForBlockDiffusion


class GemmaSlotIndexPool(KVCache):
    """Metadata for the SGLang allocator; tensor access is a contract violation."""

    def __init__(self, runner):
        super().__init__(
            size=runner.max_total_num_tokens,
            page_size=runner.page_size,
            dtype=runner.kv_cache_dtype,
            layer_num=runner.num_effective_layers,
            device=runner.device,
            enable_memory_saver=False,
            start_layer=runner.start_layer,
            end_layer=runner.end_layer,
        )

    def _tensor_access(self, *args, **kwargs):
        raise RuntimeError("Gemma slot indices must use the packed decoder's K/V slabs")

    get_key_buffer = get_value_buffer = get_kv_buffer = set_kv_buffer = _tensor_access
    get_cpu_copy = load_cpu_copy = get_contiguous_buf_infos = _tensor_access

    def get_kv_size_bytes(self):
        return 0


def make_slot_index_pool(runner):
    args = runner.server_args
    if (
        type(runner.model) is not DiffusionGemmaForBlockDiffusion
        or (args.tp_size, args.pp_size, args.dp_size, args.ep_size) != (1, 1, 1, 1)
        or args.device != "cuda" or args.attention_backend != "torch_native" or runner.page_size != 1
        or not args.disable_radix_cache or not args.disable_hybrid_swa_memory
        or not args.disable_cuda_graph or args.enable_piecewise_cuda_graph
        or not args.disable_overlap_schedule or args.enable_pdmux or args.enable_memory_saver
        or args.enable_hierarchical_cache or args.speculative_algorithm is not None
        or args.disaggregation_mode != "null"
    ):
        raise ValueError("Gemma slot index pool requires the private packed TP1 service")
    pool = GemmaSlotIndexPool(runner)
    logging.getLogger(__name__).info("Gemma packed decoder owns K/V; SGLang reserves %d slot IDs", pool.size)
    return pool
