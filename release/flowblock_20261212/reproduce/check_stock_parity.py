"""Compare stock packed outer loop and FIFO FlowBlock on matched model logits."""
from functools import partial
from types import MethodType, SimpleNamespace as NS

import torch

from bdlm_serving.methods.flowblock.control import extract
from bdlm_serving.methods.flowblock.profiles import profile_for
from bdlm_serving.methods.flowblock.w2 import B, Request, SlotUpdates
from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.upstream import control_directory

MASK, EOS, VOCAB = 63, 62, 64


def make_logits(ids, positions, wave, origin):
    token = torch.where(ids == MASK, positions.remainder(29) + 4, ids)
    if origin < 60:
        token = torch.where(positions == origin + 37, EOS, token)
    if wave == 3:
        token = torch.where(positions == origin + 1, 35, token)
    strong = (wave > 1) | (positions.remainder(B) < 22)
    strength = torch.where(strong, 27., 4.).unsqueeze(-1)
    return torch.full((*ids.shape, VOCAB), -1.).scatter_(-1, token.unsqueeze(-1), strength)


def stock(request, model):
    source = control_directory("FlowBlock")
    ns = {"torch": torch}
    util = extract(source / "utils.py", ["TokenArray", "BlockIterator", "BlockLoc"], ns)
    helpers = extract(source / "generate_uniform.py", ["_contiguous"], ns)
    raw = []
    trace = []
    origin = len(request.input_ids)

    class ObservedTokens(util.TokenArray):
        def __init__(self, *args):
            super().__init__(*args)
            raw.append(self)

    class FakeCache:
        def __init__(self):
            self.past_key_values = NS(_data=None)

        def extend_cache(self, length):
            self.past_key_values._data = torch.empty(1, 2, 1, 1, length, 1)

    class Model:
        device = torch.device("cpu")
        wave = 0

        def __call__(self, _, *, inputs_embeds, position_ids, **kwargs):
            self.wave += 1
            trace.append([int(position_ids[0, 0]), 0])
            logits = make_logits(inputs_embeds, position_ids, self.wave, origin)
            return NS(logits=logits, past_key_values=None)

    sampler = NS(generator=torch.Generator(device="cpu").manual_seed(request.seed))
    score = SlotUpdates.greedy if model == "llada" else partial(ModelFacade.sdar_sample, sampler)
    profile = profile_for(model)
    owner = NS(model=Model(), phase1_window_size=2, phase1_spawn_signal="acceptance_ratio",
               phase1_spawn_threshold=profile.spawn, early_stop=True, prefilling_limit=8192,
               cache_factory=NS(max_length=origin+request.max_new_tokens, create=FakeCache),
               block_runner=NS(prefill=lambda *args: None),
               iterator_factory=NS(create=lambda x, b: util.BlockIterator(x, b, start_block_align=True)),
               diff_iteration=NS(num_forwards=0, iter_no=0),
               decoder=NS(mask_id=MASK, eos_id=EOS, threshold=profile.confidence,
                          edit_threshold=profile.edit, max_post_edit_steps=profile.post_edit,
                          penalty_lambda=0., _top1_and_confidence=score),
               _get_embedding_layer=lambda: (lambda x: x),
               _get_bd_attn_mask=lambda _, blocks, b: torch.empty(1, blocks*b, blocks*b),
               _get_pos_ids=lambda _, n, dev: torch.arange(n, device=dev)[None],
               _make_block_locs=lambda first, total, b: [
                   util.BlockLoc(start, min(start+b, total)) for start in range(first, total, b)],
               _packed_kv_writeback=lambda *args: None)
    f = extract(source / "flowblock_packed.py",
                ["_joint_decode_slot_packed", "_spawn_signal_per_row_packed", "flowblock_joint_generate_packed"],
                {**ns, "TokenArray": ObservedTokens, "_contiguous": helpers._contiguous},
                ignore_prompt_eos=model == "sdar")

    def observed_slot(self, *args):
        trace[-1][1] += int(args[-1].sum().item())
        return f._joint_decode_slot_packed(self, *args)

    owner._joint_decode_slot_packed = MethodType(observed_slot, owner)
    owner._spawn_signal_per_row_packed = MethodType(f._spawn_signal_per_row_packed, owner)
    f.flowblock_joint_generate_packed(owner, torch.tensor([request.input_ids]),
                                      gen_length=request.max_new_tokens, block_length=B)
    return trace, raw[0].data[0].tolist()


def main():
    torch.set_num_threads(1)
    for model in ("llada", "sdar"):
        requests = [
            NS(rid=f"{model}-{i}", input_ids=tuple(prompt), max_new_tokens=95, seed=4+i)
            for i, prompt in enumerate(([5]*7, [5]*32, [5]*37, [5]*39+[EOS, 5], [5]*64, [5]*73))
        ]
        states = [Request(req, MASK, (EOS,), frozenset((MASK, EOS)), model, "cpu") for req in requests]
        traces = {req.rid: [] for req in requests}
        for state in states:
            if state.prefill_end:
                state.finish_prefill(state.prefill_end)
        selector = SlotUpdates(model, MASK)

        for _ in range(350):
            active = [s for s in states if not s.stop_reason]
            if not active:
                break
            calls = [s.select() for s in active]
            logits = []
            for state, call in zip(active, calls, strict=True):
                assert len(call.rows) == 2 * B
                traces[call.request_id].append([call.rows[0], len(call.sampled)//B])
                logits.append(make_logits(torch.tensor(call.inputs), torch.tensor(call.rows),
                                          state.forwards+1, state.origin))
            for state, call, updates in zip(active, calls, selector(active, calls, torch.cat(logits)), strict=True):
                state.settle(call, updates)
        for state, req in zip(states, requests, strict=True):
            expected_trace, expected_ids = stock(req, model)
            assert state.stop_reason and expected_trace == traces[req.rid], (req.rid, expected_trace, traces[req.rid])
            assert state.ids[:state.end] == expected_ids, (req.rid, state.ids, expected_ids)
            print(req.rid, "passed", len(expected_trace), "waves",
                  sum(x[1] == 2 for x in expected_trace), "two-block waves", state.stop_reason)


if __name__ == "__main__":
    main()
