"""Apply exact instrumentation anchors only to a new copy of the sealed FIFO runner."""
import hashlib
from pathlib import Path
import sys

p = Path(sys.argv[1]) / "tools/mixedq_scheduler32.py"
s = p.read_text()
assert hashlib.sha256(s.encode()).hexdigest() == "180d97e3caa9b319cf061805ef74aa993f87c082b8addc104a300777beeed100"

def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)

replace("class BudgetPolicy:", """from experiments.soft_headroom10 import overlay as hroom
from bdlm_serving.runtime.mixedq_native_planner import _DTYPE, _LANES
from bdlm_serving.runtime.mixedq_budget_solver import Action as HrAction
import numpy as hrnp

class BudgetPolicy:""")
replace('        return traces, dict(preview_ms=preview_ms, solver_ms=solver_ms, coverage=coverage, solver="price",',
        '''        if hroom.MODE != "control":
            nums = hrnp.frombuffer(batch.rows, dtype=_DTYPE).reshape(self.n, _LANES).tolist()
            offs = hrnp.frombuffer(batch.offers, dtype=hrnp.uint8).reshape(self.n, _LANES).tolist()
            self._hr_menus = [[HrAction(o, r, g, f) for o, (g, r, f) in zip(oset, nset) if o and r]
                              for oset, nset in zip(offs, nums)]
        return traces, dict(preview_ms=preview_ms, solver_ms=solver_ms, coverage=coverage, solver="price",''')
replace('        actions = fallback if best is None else best.actions',
        '''        self._hr_menus = menus if best is not None else None
        actions = fallback if best is None else best.actions''')
replace('            selection["planner_ms"] = elapsed(choose_start)',
        '''            if isinstance(chooser, BudgetPolicy):
                hroom.apply(chooser, chosen, selection, getattr(chooser, "_hr_menus", None))
            selection["planner_ms"] = elapsed(choose_start)''')
replace('            record_decoder_trace = not finite',
        '''            hr_wall_start = perf_counter_ns()
            record_decoder_trace = not finite''')
replace('            timing = timer.finish()', '''            timing = timer.finish()
            hr_decoder_ms = elapsed(hr_wall_start)''')
replace('completed=len(finished), fallback=selection["fallback_reason"]))',
        '''completed=len(finished), fallback=selection["fallback_reason"],
                                   planner_ms=selection["planner_ms"], decoder_ms=hr_decoder_ms,
                                   hr=selection.get("hr")))''')
p.write_text(s)
