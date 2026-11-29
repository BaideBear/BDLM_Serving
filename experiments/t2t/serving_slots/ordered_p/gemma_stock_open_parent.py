"""Fixed Q32, p=1/4 stock S and the identical live prefix for a future OPEN.

Caller supplies an already qualified Gemma stack, processed input and frozen task.
Use a single request on one thread, no interleaved RNG/model work. This module
does not load weights, select a device, schedule cases or authorize formal runs.
"""
from contextlib import contextmanager
from copy import deepcopy
import json

if __package__:
    from . import gemma_stock_open_parent_arm as native
else:
    import gemma_stock_open_parent_arm as native


def _wire(value):
    # Match archived JSON arrays, without reordering the legacy tape keys.
    return json.loads(json.dumps(value, separators=(",", ":"), allow_nan=False))


class _Prefix:
    def __init__(self, driver, boundary):
        self._driver = driver
        self._out_trace = None
        req, notes, steps, pos, tops, enc, physical, sites = boundary
        self.request = req
        # Live views are read-only to the caller. Prefill is already observed.
        self.trace = dict(notes=notes, steps=steps, positions=pos, physical_argmax=tops,
                          encoder=enc, physical=physical, n_projection_sites=len(sites))

    @property
    def complete(self):
        return self._out_trace is not None

    def step(self):
        """Pay exactly one native tick and return its already-validated event."""
        if self._driver is None:
            raise RuntimeError("stock prefix is no longer live")
        try:
            next(self._driver)
        except StopIteration as end:
            self._out_trace = end.value
            self._driver = None
        except BaseException:
            self.close()
            raise
        return self.trace["steps"][-1]

    def close(self):
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def handoff(self):
        """Stop before the next forward. Return the *same* request and prefix trace.

        Stock hooks and inference scope are removed. The L owner must install
        its own hooks/inference scope and L-only handler before adding a tail:
        the stock disabled factor intentionally asserts single-head execution.
        No scorer, EOS fabrication, receipt, reseed, prefill or cache rebuild.
        """
        if self._driver is None or self.request.status != "ready" or not self.trace["steps"]:
            raise RuntimeError("handoff requires a live boundary after a stock tick")
        self.close()
        return self.request, deepcopy(self.trace)

    def result(self):
        """Only a naturally completed arm has a mother-compatible out and trace."""
        if not self.complete:
            raise RuntimeError("incomplete stock prefix is not an S result")
        out, trace = self._out_trace
        return out, trace


@contextmanager
def stock_prefix(model, data, task, processor):
    """Observe after prefill, then step until native completion or explicit handoff."""
    if not __debug__:
        raise RuntimeError("stock arm requires the historical assertions (no python -O)")
    driver = native.arm(model, data, task, 32, 4, False, processor, num=1)
    try:
        prefix = _Prefix(driver, next(driver))
        try:
            yield prefix
        finally:
            prefix.close()
    finally:
        driver.close()


def run_stock_s(model, data, task, processor, *, gpu_uuid):
    """Run stock to its native end; return gemma_q32_mother --candidate JSON.

    gpu_uuid is the actual UUID attested by the enclosing worker. It is not a
    selector or a hardware check. Leave the historical prefill out of F/E_Q.
    """
    identity = {k: task[k] for k in ("index", "seed", "dataset", "task_id")}
    with stock_prefix(model, data, task, processor) as prefix:
        while not prefix.complete:
            prefix.step()
        out, trace = prefix.result()
    return dict(identity=identity, gpu=gpu_uuid, arm="S", q=32, p=[1, 4],
                out=_wire(out), trace=_wire(trace))
