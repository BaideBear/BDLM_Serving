"""Run paired fixed-offer LLaDA screens, measuring mask displacement on each visited state."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from bdlm_serving.evaluation.frozen90 import load_tasks
from bdlm_serving.methods.t2t import frontier_window, unified_rows
from experiments.t2t.serving_slots import shared_llada_worker as worker
from experiments.t2t.serving_slots.shared_fixed_shard import DEVICES, check_board

PANEL = (7, 13, 25, 33, 55, 71)
ARMS = ("cold_first", "frontier_window")


def run(args):
    check_board(args.board)
    tasks = load_tasks(args.samples)
    params = unified_rows.Params(prefix_share=0, open_at=0)
    stock = unified_rows.plan_rows
    with redirect_stdout(sys.stderr):
        handle = worker.load(args.checkpoint)
    for j, i in enumerate(PANEL):
        task = tasks[i]
        for arm in ARMS[::1 if j % 2 == 0 else -1]:
            event = Counter()
            def select(q, b, head, next_block=None, *, opened=False, params):
                kw = dict(opened=opened, params=params)
                base = stock(q, b, head, next_block, **kw)
                alt = frontier_window.plan_rows(q, b, head, next_block, **kw)
                if (len(base.rows), base.dirty, base.prefix, base.open_next) != (
                        len(alt.rows), alt.dirty, alt.prefix, alt.open_next):
                    raise ValueError("frontier changed the common-state bill, debt, prefix or admission")
                moved = len(set(base.mask) - set(alt.mask))
                event.update(calls=1, differing_calls=int(moved > 0), displaced_mask=moved)
                return base if arm == ARMS[0] else alt
            with redirect_stdout(sys.stderr), patch.object(unified_rows, "plan_rows", select):
                result = worker.evaluate(handle, task, args.offer, params)
            print(json.dumps(dict(**result, arm=arm, index=i, seed=task["seed"],
                                  dataset=task["dataset"], task_id=task["task_id"],
                                  prompt_sha256=sha256(task["prompt"].encode()).hexdigest(),
                                  device=os.environ["CUDA_VISIBLE_DEVICES"], pid=os.getpid(),
                                  deviations=dict(event)), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--board", required=True, choices=DEVICES)
    p.add_argument("--offer", required=True, type=int, choices=(4, 8, 16))
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    run(p.parse_args())
