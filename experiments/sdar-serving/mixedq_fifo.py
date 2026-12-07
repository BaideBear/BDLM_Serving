"""SDAR Mixed-Q FIFO admission. Allocate the request state only at admission."""
from dataclasses import dataclass
from importlib import import_module

from bdlm_serving.runtime.mixedq_request import RequestSpec


@dataclass(frozen=True)
class Admission:
    rid: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int

    def request_spec(self):
        return RequestSpec(self.rid, self.input_ids, 32, self.max_new_tokens)

    def admit(self, device, *, special_ids):
        wave = import_module("experiments.sdar-serving.srt_wave")
        return wave.ServingRequest(self.request_spec(), self.seed, device, special_ids=special_ids)


def phase_plan(frozen, phase):
    inputs = import_module("experiments.sdar-serving.qualify_inputs")
    if (frozen.mask_id, frozen.generation_eos_ids, frozen.output_cap) != (151669, (151645, 151643), 512):
        raise ValueError("unexpected SDAR model contract")
    return inputs.phase_requests(frozen.ordered_ids, phase, Admission)
