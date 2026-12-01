"""Original LLaDA 2.1 native generator (SerialKernel), for archive parity.

``native`` in the response study must mean the archived native32 policy, not
the fixed-request candidate at Q=32. This adapter runs
``bdlm_serving.runtime.serial`` exactly as the reference runner does (.5/.5
thresholds, 16 post-edit steps, block 32, full-block forwards) and compares the
output ids to the frozen ``NN-native32.json`` archive row.
"""
import time

import torch

from bdlm_serving.runtime.serial import SerialKernel
from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade


def run_native(handle, prompt, cap, seed, ref=None):
    model = handle["model"]
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, "native/ref", seed)
    engine = SerialKernel(facade, "llada21")
    cfg = dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16)
    t0 = time.perf_counter()
    state = engine.create(torch.tensor([prompt], device=model.device), cfg, cap, seed,
                          handle["mask_id"], [handle["eos_id"]], cached=True)
    # The batcher owns the queue; the reference loop must run inside it.
    batch.run([lambda: engine.run(state)])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    out = SerialKernel.output(state)[0].tolist()
    events = state.events
    gen = [e for e in events if e["phase"] != "prefill"]
    q = sum(e["q_tokens"] for e in gen)
    row = dict(path="native_ref", wall_s=wall, F=len(gen), Q=q,
               prefill_rows=next((e["q_tokens"] for e in events if e["phase"] == "prefill"), 0),
               widths=sorted({e["q_tokens"] for e in gen}), output_ids=out,
               eos=bool(out) and out[-1] == handle["eos_id"],
               tpf=(len(out) / len(gen)) if gen else None)
    if ref is not None:
        want = ref.get("output_ids")
        first = next((i for i, (a, b) in enumerate(zip(out, want)) if a != b), None) \
            if want is not None else None
        row["parity"] = dict(exact=out == want, first_divergence=first,
                             lengths=[len(out), None if want is None else len(want)],
                             ref_F=ref.get("generation_forwards"),
                             ref_Q=ref.get("generation_query_rows"),
                             ref_tpf=ref.get("tpf"),
                             ref_wall_ms=ref.get("e2e_shared_gpu_wall_ms"))
    return row
