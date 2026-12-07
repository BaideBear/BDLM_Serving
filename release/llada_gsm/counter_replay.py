"""Independent untimed counter replay for the pinned native JointThreshold."""
import hashlib
import json
import os
from pathlib import Path

PIN = "526d0e39405cde234fe35a99aea1b87bb8cb059363172ddd124cb8d31504fab3"


def stage(source, destination):
    """Instrument a private package copy; never edit the installed SGLang."""
    import shutil
    rel = Path("srt/dllm/algorithm/joint_threshold.py")
    src = Path(source)
    if hashlib.sha256((src / rel).read_bytes()).hexdigest() != PIN:
        raise ValueError("unexpected JointThreshold revision")
    dst = Path(destination)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
    with (dst / rel).open("a") as f:
        f.write("\nfrom release.llada_gsm.counter_replay import observe\n"
                "JointThreshold.run = observe(JointThreshold.run)\n")


def observe(original):
    import torch

    def run(algo, runner, forward_batch):
        root = Path(os.environ["LLADA_GSM_NATIVE_RUN_DIR"])
        if not (root / "measurement.enabled").exists():
            return original(algo, runner, forward_batch)
        ids = forward_batch.input_ids
        if not (ids == algo.mask_id).any().item():
            return original(algo, runner, forward_batch)  # Pure prompt prefill.
        if ids.numel() != forward_batch.batch_size * algo.block_size:
            raise ValueError("decoder row geometry differs from pinned B32")
        initial_masks = int((ids == algo.mask_id).sum().item())
        prev = None
        calls = 0
        counts = torch.zeros(3, device=ids.device, dtype=torch.long)

        def close_step():
            if prev is not None:
                old_mask, new_mask = prev == algo.mask_id, ids == algo.mask_id
                counts[0].add_((old_mask & ~new_mask).sum())
                counts[1].add_((~old_mask & ~new_mask & (ids != prev)).sum())
                counts[2].add_((~old_mask & new_mask).sum())

        class Counted:
            def forward(self, *a, **kw):
                nonlocal prev, calls
                close_step()
                prev = ids.clone()
                calls += 1
                return runner.forward(*a, **kw)

        result = original(algo, Counted(), forward_batch)
        close_step()
        m2t, t2t, to_mask = counts.tolist()
        final_masks = int((ids == algo.mask_id).sum().item())
        if initial_masks - final_masks != m2t - to_mask:
            raise RuntimeError("mask balance failed")
        with (root / "counter-blocks.jsonl").open("a") as out:
            print(json.dumps(dict(width=forward_batch.batch_size, f=calls, q=calls*ids.numel(),
                                  m2t=m2t, t2t=t2t, to_mask=to_mask, masks_in=initial_masks,
                                  masks_out=final_masks)), file=out)
        return result
    return run


if __name__ == "__main__":
    import sys
    stage(*sys.argv[1:])
