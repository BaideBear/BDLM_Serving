from importlib import import_module
from types import SimpleNamespace

from release.sdar_gsm.runner_common import output_rows


def test_export_uses_real_fifo_timing_shape():
    fifo = import_module("experiments.gemma-serving.native_fifo")
    request = fifo.NativeRequest("m-0", (3, 4), 17, 512)

    class Backend:
        max_active = 1
        identity = {"backend": "test"}
        synchronize = lambda self: None
        open = lambda self, request: request
        release = lambda self, handle: None

        def advance(self, active):
            item, = active
            result = fifo.NativeResult(
                rid=item.rid, output_ids=(5,), committed_tokens=1, stop="eos",
                decoder_forwards=1, decoder_q=1, decoder_m2t=1,
                generation_encoder_forwards=0, generation_encoder_q=0, prefill_q=2)
            return fifo.NativeWave((result,), 1, (1,), 1)

    measured = fifo.run_fifo([request], Backend())
    item = SimpleNamespace(rid=request.rid, phase="measurement", ordinal=0,
                           queue_index=0, first_pass=True, task_id="example", seed=17)
    row, = output_rows(SimpleNamespace(measurement=[item]), measured)
    assert row["output_ids"] == [5]
    assert row["finished_ns"] >= row["admitted_ns"] >= 0
