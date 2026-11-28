"""Opt-in, once-per-head defer at the native compact W2 successor gate."""
import ast
from hashlib import sha256
from inspect import unwrap
from types import MethodType

from tools.llada_flow_t2t_delay_exposure import B, check, edits


class Gate:
    def __init__(self, apply):
        self.apply = apply
        self.seen = set()
        self.hits = []

    def __call__(self, ticks, head, successor, threshold):
        check(threshold == .8 and successor == head+1, "Unexpected native successor gate")
        if head in self.seen:
            return False
        self.seen.add(head)
        if not ticks:
            return False
        last = ticks[-1]
        slot = head - last["commit"]
        if not 0 <= slot < last["open"]:
            return False
        s = last["slots"][slot]
        lo = last["head"] + B*slot
        positions = [lo+i for i in edits(s)]
        if not positions:
            return False
        self.hits.append(dict(tick=len(ticks), head=lo, previous_slot=slot,
                              frontier=s["frontier"], t2t=positions))
        return self.apply


def transform(source, name):
    fn, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    spawn, = [n for n in fn.body if isinstance(n, ast.FunctionDef) and n.name == "spawn_all"]
    gates = [n for n in ast.walk(spawn) if isinstance(n, ast.If) and
             ast.unparse(n.test) == "rp[b] > cp[b] and spawn_signal != 'fixed'"]
    gate, = gates
    check(ast.unparse(gate.body[-1]) == "if float(blk_frontier[rightmost, b].item()) < spawn_threshold:\n    break",
          "Native .8 guard must remain first")
    gate.body += ast.parse("if self._observe_delay(cp[b], rp[b], spawn_threshold):\n    break").body
    loop, = [n for n in fn.body if isinstance(n, ast.While)]
    index, = [j for j, n in enumerate(loop.body) if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "output" and isinstance(n.value, ast.Call)
              and ast.unparse(n.value.func) == "self.model"]
    loop.body[index:index] = ast.parse("self._observe_geometry(o_start, commit_ptr, right_ptr, "
                                      "tail_start, kvpos, attn_mask, seq_idx, total_length)").body
    return ast.fix_missing_locations(ast.Module([fn], []))


def factory(base, path, expected, arm, record):
    class Experiment(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            check(self.compact, "Not Q64 compact W2")
            gate = Gate(arm == "treat")
            record.append(gate.hits)
            if arm == "stock":
                return
            source = path.read_bytes()
            check(sha256(source).hexdigest() == expected, "Upstream source drift")
            native = self.generate.__func__
            self.owner._observe_delay = lambda h, r, threshold: gate(self.ticks, h, r, threshold)
            ns = dict(unwrap(native).__globals__)
            check("torch" in ns, "Unwrapped generator is missing its native globals")
            exec(compile(transform(source, native.__name__), str(path), "exec"), ns)
            self.generate = MethodType(ns[native.__name__], self.owner)
    return Experiment
