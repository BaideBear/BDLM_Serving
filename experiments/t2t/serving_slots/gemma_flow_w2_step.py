"""Suspend the pinned compact Flow W2 loop immediately before a physical call."""
import ast
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import current_thread

import torch

from bdlm_serving.runtime import diffusiongemma_wave as wave

B, Q = 256, 512
WAVE_SHA = "d4179d8566fba62cf8f2a0b9891a497f05e8327f1145afc5a75da30f29e293e6"


def accepted_eos_in_head(head, eos):
    accepted = head.previous
    if (head.done or head.age <= 0 or accepted is None or accepted.shape != (B,)
            or head.arg.shape != (1, B) or not torch.equal(accepted, head.sampler.accepted_token_mask[0])):
        raise ValueError("Optional open requires the current head draft and its measured acceptance")
    return bool((accepted & torch.isin(head.arg[0], eos)).any())


@lru_cache(maxsize=2)
def suspended(veto_eos_open=False):
    src = Path(wave.__file__)
    text = src.read_bytes()
    if sha256(text).hexdigest() != WAVE_SHA:
        raise ValueError("Compact W2 source drift")
    loop, = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "generate"]
    outer, = [n for n in loop.body if isinstance(n, ast.While)]
    commit, = [n for n in outer.body if isinstance(n, ast.While)]

    def pause_before(body, pattern, event):
        want = ast.dump(ast.parse(pattern).body[0])
        i, = [i for i,n in enumerate(body) if ast.dump(n) == want]
        body.insert(i, ast.parse(f"yield {event}").body[0])

    # Pause before installing the transient self-conditioning hook, not inside it.
    pause_before(outer.body, "projected=active[:width]",
                 "('decoder', width*b, active[0].ordinal)")
    pause_before(commit.body, "encode(False)", "('encoder', b, s.ordinal)")
    if veto_eos_open:
        # Do not intercept mandatory sequential spawn or change a resident successor.
        gate = ast.dump(ast.parse("if not active or (may_open and not external):\n    spawn()").body[0])
        i, = [i for i, n in enumerate(outer.body) if ast.dump(n) == gate]
        outer.body.insert(i, ast.parse(
            "if may_open and policy == 'active_w2' and not external and _eos_in_head(active[0], eos):\n"
            "    may_open = False").body[0])
    loop.name = "_wave_between_forwards"
    ns = dict(vars(wave), _eos_in_head=accepted_eos_in_head)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])), str(src), "exec"), ns)
    return ns[loop.name]


class FlowW2Request:
    """Fixed Q512 offer; one real D or E per step, prefill at construction."""

    def __init__(self, model, data, plan, *, seed, veto_eos_open=False):
        if (plan["block_size"], plan["cap"], plan["flowblock_spawn_threshold"]) != (B, 2048, .8):
            raise ValueError("Wrong frozen W2 plan")
        self._owner = current_thread()
        self.device = data["input_ids"].device
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("Use an explicitly indexed CUDA device")
        self._cpu_rng = torch.Generator(device="cpu").manual_seed(seed).get_state()
        self._cuda_rng = torch.Generator(device=self.device).manual_seed(seed).get_state()
        if type(veto_eos_open) is not bool:
            raise ValueError("Expected a boolean optional-open policy")
        self._body = suspended(veto_eos_open)(model, data, "active_w2", plan)
        self._final = None
        self._steps = 0
        self._next = self._advance()
        if self._next is None or self._next[0] != "decoder":
            raise RuntimeError("Prefill did not end at the first decoder boundary")
        self.status = "ready"

    @torch.inference_mode()
    def _advance(self):
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.set_rng_state(self._cpu_rng)
            torch.cuda.set_rng_state(self._cuda_rng, self.device)
            try:
                return next(self._body)
            except StopIteration as end:
                self._final = end.value
                return None
            finally:
                self._cpu_rng = torch.get_rng_state()
                self._cuda_rng = torch.cuda.get_rng_state(self.device)

    def step(self, q=Q):
        if current_thread() is not self._owner or self.status != "ready" or type(q) is not int or q != Q:
            raise ValueError("Expected a ready request, owner thread and fixed Q512 offer")
        phase, rows, ordinal = self._next
        if (phase, rows) not in (("decoder", B), ("decoder", Q), ("encoder", B)):
            raise RuntimeError("Invalid physical W2 forward boundary")
        try:
            self._next = self._advance()
        except BaseException:
            self.status = "failed"
            raise
        self._steps += 1
        self.status = "done" if self._next is None else "ready"
        return dict(phase=phase, q=rows, head=ordinal, step=self._steps-1,
                    next_phase=None if self._next is None else self._next[0])

    def result(self):
        if self.status != "done":
            raise ValueError("Request has not completed")
        return self._final
