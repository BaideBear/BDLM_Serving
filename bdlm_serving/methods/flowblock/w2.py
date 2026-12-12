"""Per-request W=2 wavefront with the pinned FlowBlock slot update."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from bdlm_serving.methods.flowblock.control import extract
from bdlm_serving.methods.flowblock.profiles import WINDOW, profile_for
from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.runtime.mixedq_llada_v1 import Projection
from bdlm_serving.runtime.mixedq_request import B, RequestSpec
from bdlm_serving.upstream import control_directory

@dataclass
class Block:
    finished: bool = False
    post_edit: int = 0
    steps: int = 0
    frontier: float = 0.


class Request:
    prefill_min_block = True

    def __init__(self, request, mask_id, eos_ids, special_ids, model, device, *, profile=None):
        self.profile = profile if profile is not None else profile_for(model)
        self.spec = RequestSpec(request.rid, request.input_ids, B, request.max_new_tokens)
        self.mask_id = mask_id
        self.eos_ids = frozenset(eos_ids)
        self.control_eos_id = eos_ids[0]
        self.special_ids = special_ids
        self.ignore_prompt_eos = model == "sdar"
        self.origin = len(request.input_ids)
        if mask_id in request.input_ids:
            raise ValueError("The FlowBlock prompt already contains the generation mask")
        self.stop_at = self.origin + request.max_new_tokens
        self.end = (self.stop_at + B - 1) // B * B
        # The final logical block still executes with a right-hand block.
        self.ids = list(request.input_ids) + [mask_id] * (self.end + (WINDOW - 1) * B - self.origin)
        self.head = self.origin // B * B
        self.prefill_end = max(B, self.head)
        self.cached_end = 0
        self.right = self.head
        self.blocks = {}
        self.ctrl = SimpleNamespace(initialized=set())
        self.dirty = frozenset()  # Every active block is physically refreshed.
        self.stop_reason = None
        self.forwards = self.decoder_q = self.m2t = self.t2t = 0
        self.sampler = None
        if model == "sdar":
            self.sampler = SimpleNamespace(
                generator=torch.Generator(device=device).manual_seed(request.seed))
        self._spawn()

    def _spawn(self):
        while self.right < min(self.end, self.head + WINDOW * B):
            if self.right > self.head and self.blocks[self.right - B].frontier < self.profile.spawn:
                break
            self.blocks[self.right] = Block()
            self.right += B

    def finish_prefill(self, end):
        if end != self.prefill_end or self.cached_end:
            raise RuntimeError("FlowBlock prefill must end at the last full prompt block")
        self.ctrl.initialized.update(range(end))
        self.cached_end = end

    def select(self):
        if self.stop_reason or self.cached_end != self.prefill_end:
            raise RuntimeError("Only prefilled, live FlowBlock requests can decode")
        end = self.head + WINDOW * B
        rows = tuple(range(self.head, end))
        sampled = tuple(range(self.head, self.right))
        return Projection(rows, sampled, "flowblock", tuple(self.ids[self.head:end]),
                          frozenset(range(end)), end, (),
                          self.spec.request_id, self.forwards, len(rows))

    def settle(self, call, updates):
        if (call.revision != self.forwards or call.rows[0] != self.head or
                len(call.rows) != WINDOW * B or len(updates) != len(call.sampled) // B):
            raise RuntimeError("FlowBlock settlement does not match the outstanding window")
        # An unopened or terminal padding block contributes no decoder state.
        self.ctrl.initialized.update(call.sampled)
        self.forwards += 1
        self.decoder_q += len(call.rows)
        m2t = 0
        max_steps = B + self.profile.post_edit + 1
        for offset, (new_ids, finished, post_edit, frontier) in enumerate(updates):
            start = self.head + offset * B
            stop = start + B
            old_ids = self.ids[start:stop]
            for old, new in zip(old_ids, new_ids, strict=True):
                if old != new:
                    if old == self.mask_id:
                        m2t += 1
                    else:
                        self.t2t += 1
            self.ids[start:stop] = new_ids
            block = self.blocks[start]
            block.steps += 1
            block.finished = finished or block.steps >= max_steps
            block.post_edit = post_edit
            block.frontier = frontier
        self.m2t += m2t
        while self.head < self.right and self.blocks[self.head].finished:
            lo = max(self.head, self.origin) if self.ignore_prompt_eos else self.head
            del self.blocks[self.head]
            self.head += B
            if self.control_eos_id in self.ids[lo:self.head]:
                self.stop_reason = "eos"
                self.ids[self.head:self.end] = [self.control_eos_id] * (self.end - self.head)
                break
            if self.head == self.end:
                self.stop_reason = "cap"
        if not self.stop_reason:
            self._spawn()
        return m2t

    def output(self):
        if not self.stop_reason:
            raise RuntimeError("FlowBlock request has not committed its output")
        tokens = self.ids[self.origin:self.stop_at]
        for index, token in enumerate(tokens):
            if token in self.eos_ids:
                return tuple(tokens[:index]), "eos"
        return tuple(tokens), self.stop_reason


class SlotUpdates:
    """Pay the upstream slot update on packed real blocks, with one readback."""

    def __init__(self, model, mask_id, *, profile=None, direct_slot_views=False):
        self.model = model
        self.direct_slot_views = direct_slot_views and model == "sdar"
        profile = profile if profile is not None else profile_for(model)
        source = control_directory("FlowBlock") / "flowblock_packed.py"
        functions = extract(source, ["_joint_decode_slot_packed", "_spawn_signal_per_row_packed"],
                            {"torch": torch})
        self.owner = SimpleNamespace(
            decoder=SimpleNamespace(
                mask_id=mask_id, threshold=profile.confidence, edit_threshold=profile.edit,
                max_post_edit_steps=profile.post_edit, penalty_lambda=0.,
                _top1_and_confidence=lambda scores: scores),
            phase1_spawn_signal="acceptance_ratio")
        self.owner._spawn_signal_per_row_packed = (
            lambda *args: functions._spawn_signal_per_row_packed(self.owner, *args))
        self.update = functions._joint_decode_slot_packed

    @staticmethod
    def greedy(logits):
        # dInfer JointThresholdDecoder uses FP32 exp(argmax - logsumexp).
        draft = logits.argmax(-1, keepdim=True)
        fp = logits.float()
        confidence = (fp.gather(-1, draft) - fp.logsumexp(-1, keepdim=True)).exp()
        return draft.squeeze(-1), confidence.squeeze(-1)

    def __call__(self, states, calls, logits):
        slots = [(state, start) for state, call in zip(states, calls, strict=True)
                 for start in call.sampled[::B]]
        physical_blocks = len(calls) * WINDOW
        if logits.shape[0] != physical_blocks * B:
            raise RuntimeError("FlowBlock must return two physical blocks per request")
        partial_window = len(slots) != physical_blocks
        if partial_window or self.direct_slot_views:
            active_indices = [i * WINDOW + slot for i, call in enumerate(calls)
                              for slot in range(len(call.sampled) // B)]
        if partial_window and not self.direct_slot_views:
            # Only logically open blocks step the upstream decoder or consume RNG.
            if len(calls) == 1:
                logits = logits[:len(slots) * B]
            else:
                indices = torch.tensor(active_indices, dtype=torch.long, device=logits.device)
                logits = logits.unflatten(0, (physical_blocks, B)).index_select(0, indices).flatten(0, 1)
        device = logits.device
        blocks = [state.blocks[start] for state, start in slots]
        tokens = torch.tensor([state.ids[start:start + B] for state, start in slots],
                              dtype=torch.long, device=device)
        positions = torch.arange(B, device=device)
        immutable = torch.tensor([state.origin - start for state, start in slots], device=device)
        prompt = positions[None] < immutable[:, None]
        post_edit = torch.tensor([block.post_edit for block in blocks], device=device)
        finished = torch.tensor([block.finished for block in blocks], device=device)
        active = torch.ones_like(finished)
        if self.model == "sdar":
            # The registered SDAR reference draws once per active slot with a
            # request-local RNG. Keep its draw granularity through repacking.
            if self.direct_slot_views:
                # Read active blocks from the full logits without a second
                # batch-sized vocabulary tensor at the largest batch.
                chunks = (logits.narrow(0, position * B, B) for position in active_indices)
            else:
                chunks = logits.split(B)
            scores = [ModelFacade.sdar_sample(state.sampler, chunk)
                      for (state, _), chunk in zip(slots, chunks, strict=True)]
        else:
            scores = [self.greedy(chunk) for chunk in logits.split(256)]
        draft, confidence = (torch.cat(parts).reshape(-1, B) for parts in zip(*scores))
        ids, done, post, frontier = self.update(
            self.owner, (draft, confidence), tokens, prompt, post_edit, finished, active)
        words = torch.cat((ids.to(torch.int32), done[:, None].to(torch.int32),
                           post[:, None].to(torch.int32), frontier[:, None].view(torch.int32)), dim=1).cpu()
        meta = words[:, B:B+2].tolist()
        frontiers = words[:, -1].contiguous().view(torch.float32).tolist()
        result = []
        start = 0
        ids = words[:, :B].tolist()
        for call in calls:
            stop = start + len(call.sampled) // B
            result.append([(ids[i], bool(meta[i][0]), meta[i][1], frontiers[i])
                           for i in range(start, stop)])
            start = stop
        return result
