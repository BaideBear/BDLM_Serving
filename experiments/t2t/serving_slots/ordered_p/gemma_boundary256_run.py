"""A3-only runner for the Gemma Q256 v5 boundary-only D arm.

One process loads the model once, registers the exact stage against the frozen
S receipt, runs the fixed six-case qualification (including the S-prefix replay
and boundary geometry), then runs the full frozen 90 on the same card.  Every
case is emitted as one JSON line; the relay sends stdout directly to n164.

No threshold search, no tail open, no ordinary-seat borrow, no rebuild.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from .gemma_boundary256 import (
    A3_UUID, PROTOCOL, QUALIFY, OPEN, boundary_opportunities,
    audit_panel_d, emit, emit_case, load_s, register, reuse_row,
    treatment, verify_registration,
)
from .gemma_v5_b256 import B, Q, NUM, DEN, CLOSE, PROFILE, need, digest


def file_sha(path):
    h = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apps(gpu):
    return subprocess.check_output(
        ["nvidia-smi", "-i", gpu, "--query-compute-apps=pid,gpu_uuid",
         "--format=csv,noheader,nounits"], text=True).strip()


def require_a3(torch):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == A3_UUID,
         "must run on the dedicated A3 UUID")
    need(torch.cuda.device_count() == 1, "expected one visible A3 GPU")
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    need(uuid.lower().removeprefix("gpu-") == A3_UUID.lower().removeprefix("gpu-"),
         "visible GPU is not A3")
    current = apps(A3_UUID)
    need(current in ("", f"{os.getpid()}, {A3_UUID}"), "A3 is not free")


def load_model(checkpoint):
    import torch
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    proc = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B, "unexpected physical block")
    return proc, model


def set_scorer_tmp(reg):
    """Use a traversable temporary parent for the frozen bwrap scorer."""
    tmp = Path(reg["scorer_tmp"])
    tmp.mkdir(parents=True, exist_ok=True)
    os.chmod(tmp, 0o1777)
    os.environ["TMPDIR"] = str(tmp)
    mode = tmp.stat().st_mode & 0o777
    need(mode == 0o777, f"scorer temp parent is not traversable: {tmp} mode={oct(mode)}")
    return tmp


def scorer_smoke(tasks):
    """Fail before the model run if the frozen HumanEval bwrap sandbox cannot run."""
    from bdlm_serving.evaluation import scoring

    task = tasks[20]
    need(task["dataset"] == "humaneval", "scorer smoke index is not HumanEval")
    text = "```python\n" + task["source"]["prompt"] + "\n```"
    try:
        result = scoring.score(text, task)
    except Exception as exc:
        raise RuntimeError(f"scorer sandbox unavailable: {exc}") from exc
    need(result.get("metric") == "humaneval_base_pass1",
         "scorer smoke did not execute the frozen HumanEval sandbox")
    return dict(metric=result["metric"], exit_code=result.get("exit_code"),
                correct=bool(result.get("correct")))


def run_panel(model, proc, tasks, s, panel, *, kind):
    rows = []
    opened_cases = no_open_cases = 0
    for i in panel:
        task, s_row = tasks[i], s[i]
        need(s_row["index"] == i, "S row index mismatch")
        if boundary_opportunities(s_row["steps"]) == 0:
            row, no_open = reuse_row(s_row), True
        else:
            data = proc.apply_chat_template(
                [dict(role="user", content=task["prompt"])], tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt"
            ).to(model.device)
            row = treatment(model, proc, data, task, s_row)
            no_open = row is None
            if row is None:
                row = reuse_row(s_row)
        rows.append(row)
        if no_open:
            no_open_cases += 1
        else:
            opened_cases += 1
        emit_case(row, kind)
    return rows, opened_cases, no_open_cases


def paired_d(s, rows):
    out = []
    for i, r in enumerate(rows):
        a = s[i]
        out.append(dict(
            index=i, dataset=r["dataset"],
            S=dict(correct=a["correct"], N=a["N"], F=a["F"], decoder_Q=a["decoder_Q"]),
            D=dict(correct=r["correct"], N=r["N"], F=r["F"], decoder_Q=r["decoder_Q"]),
            ids_equal=r["ids_equal"], opened=r["opened"], prefix_F=r["prefix_F"],
        ))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("qualify", "run"))
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--s-log", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."))
    a = ap.parse_args(argv)

    reg = json.loads(a.registration.read_text())
    verify_registration(reg, a.root, a.s_log, a.samples)
    set_scorer_tmp(reg)
    from bdlm_serving.evaluation.frozen90 import load_tasks
    tasks = load_tasks(a.samples)
    need(len(tasks) == 90, "frozen manifest is not 90 tasks")
    smoke = scorer_smoke(tasks)
    import torch
    require_a3(torch)
    proc, model = load_model(a.checkpoint)
    s = load_s(a.s_log)
    reg_sha = digest(reg)

    if a.mode == "qualify":
        emit("qualify_start", mode="qualify", gpu=A3_UUID, pid=os.getpid(),
             q=Q, b=B, p=[NUM, DEN], close=CLOSE, profile=PROFILE,
             open_rows=OPEN, boundary_only=True, threshold_search=False,
             registration_sha=reg_sha, qualify=list(QUALIFY),
             scorer_tmp=reg["scorer_tmp"], scorer_smoke=smoke,
             s_log_sha=reg["s_log_sha256"], samples_sha=reg["samples_sha256"])
        rows, opened, no_open = run_panel(model, proc, tasks, s, QUALIFY, kind="qualify_case")
        need(opened > 0, "qualification saw no boundary OPEN")
        need(no_open > 0, "qualification saw no zero-boundary S reuse")
        need(all(r["open_F"] == 0 or r["open_Q"] == OPEN * r["open_F"] for r in rows),
             "qualification OPEN width mismatch")
        emit("qualified", cases=len(rows), opened_cases=opened, no_open_cases=no_open,
             open_F=sum(r["open_F"] for r in rows),
             open_Q=sum(r["open_Q"] for r in rows),
             prefix_F=sum(r["prefix_F"] for r in rows))
        return 0

    emit("start", mode="run", gpu=A3_UUID, pid=os.getpid(), q=Q, b=B,
         p=[NUM, DEN], close=CLOSE, profile=PROFILE, open_rows=OPEN,
         boundary_only=True, threshold_search=False, registration_sha=reg_sha,
         indices=list(range(90)), s_log_sha=reg["s_log_sha256"],
         scorer_tmp=reg["scorer_tmp"], scorer_smoke=smoke,
         recomputes_s=False,
         samples_sha=reg["samples_sha256"], cases_with_opportunity=sum(
             1 for i in range(90) if boundary_opportunities(s[i]["steps"]) > 0))
    qrows, qopened, qno = run_panel(model, proc, tasks, s, QUALIFY, kind="qualify_case")
    need(qopened > 0 and qno > 0, "qualification did not witness both branches")
    emit("qualified", cases=len(qrows), opened_cases=qopened, no_open_cases=qno,
         open_F=sum(r["open_F"] for r in qrows),
         open_Q=sum(r["open_Q"] for r in qrows),
         prefix_F=sum(r["prefix_F"] for r in qrows))

    rows, opened, no_open = run_panel(model, proc, tasks, s, range(90), kind="case")
    need(len(rows) == 90, "formal panel is not 90")
    panel = audit_panel_d(rows)
    need(panel["cohorts"]["all90"]["open_F"] > 0, "no boundary OPEN in the formal panel")
    need(no_open > 0, "no zero-boundary S reuse in the formal panel")
    emit("complete", cases=90, opened_cases=opened, no_open_cases=no_open,
         cohorts=panel["cohorts"], per_case=panel["per_case"],
         paired=paired_d(s, rows), registration_sha=reg_sha,
         boundary_only=True, threshold_search=False, recomputes_s=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
