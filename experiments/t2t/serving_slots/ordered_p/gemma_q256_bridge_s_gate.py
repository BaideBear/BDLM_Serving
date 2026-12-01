"""GPU-only paired qualification: literal native.generate vs bridge_step(S)."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch


def emit(kind, **data):
    print(json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False), flush=True)


def main(samples, checkpoint):
    import torch
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import gemma_native_argmax_eval as meter
    from experiments.t2t.serving_slots import gemma_native_argmax_request as mother
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from .gemma_open32 import P
    from .gemma_open32_cuda import load_stack, _data
    from . import gemma_bridge256_argmax_request as impl

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    meter.require(torch.cuda.device_count() == 1 and gpu.startswith("GPU-")
                  and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
                  == gpu[4:].lower(), "Wrong physical GPU")
    meter.require(meter.file_sha(samples) == meter.SAMPLES_SHA, "Unexpected frozen samples")
    tasks = load_tasks(samples)
    emit("start", gpu=gpu, pid=os.getpid(), horizon=meter.CAP, indices=meter.SIX,
         sources={Path(x).name:meter.file_sha(x) for x in
                  (mother.__file__, meter.__file__, impl.__file__, __file__)})
    ctx = load_stack(checkpoint)
    bridge = impl.request_class()

    # Reuse the certified native tap for *both* arms. Exercise the real S
    # entry, including its post-step handling, not just its base class.
    class MeteredS(bridge):
        def __init__(self, model, data, *, seed, max_new_tokens, paid_verify):
            meter.require(not paid_verify, "Not running the extra-verify control")
            super().__init__(model, data, arm="S", p=P(1,4), seed=seed, max_new_tokens=max_new_tokens)

        def step(self, q):
            meter.require(q == 256, "Expected dense native offer")
            event, = self.bridge_step()
            meter.require(event["route"] == "dense_single" and not self.bridge_pending
                          and self.bridge_tail is None, "S started a successor")
            return event

    multiblock = 0
    for i in meter.SIX:
        task = tasks[i]
        data = _data(ctx,task)
        key = input_digest(data)
        raw = meter.run(ctx, data, task, "native")
        meter.require(input_digest(data)==key, "Input changed after native")
        with patch.object(mother, "NativeArgmaxRequest", MeteredS):
            cand = meter.run(ctx, data, task, "step")
        checks = {k:raw[k]==cand[k] for k in ("ids","encoder","hits","sample_trace")}
        fields = ("N","prefill_Q","D","D_Q","E","E_Q","F","Q","sample_D",
                  "verify_D","blocks","hits","eos","correct")
        checks["ledger"] = all(raw["metrics"][k]==cand["metrics"][k] for k in fields)
        checks["input"] = input_digest(data)==key
        emit("case", index=i, input_sha=key, checks=checks, native=raw["metrics"],
             bridge=cand["metrics"], ids_sha=meter.digest(raw["ids"]),
             s_ids_sha=meter.digest(cand["ids"]))
        meter.require(all(checks.values()), f"Same-device native/S mismatch at {i}")
        multiblock += int(raw["metrics"]["blocks"]>1)
    meter.require(multiblock >= 2, "Missing encoder transitions")
    emit("complete", cases=len(meter.SIX), multiple_blocks=multiblock,
         qualifies="same-device Q256 S only; no L or D claim")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    a = ap.parse_args()
    main(a.samples, a.checkpoint)
