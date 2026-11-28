"""Frozen-six strict parent arms for the shared rejected-noise factor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

STAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STAGE))
import numpy as np
import torch
from bdlm_serving.evaluation.frozen90 import load_tasks
from bdlm_serving.evaluation.scoring import score
from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
from experiments.t2t.serving_slots.gemma_unified_audit import projectors
import transformers
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

PROFILE = "dense_stop_joint_verified_eos"


class ParentTape:
    """Independent top-level decoder/encoder physical tape."""
    def __init__(self, model, stack):
        self.projected, self.events, self.encoders = [], [], []
        stack.enter_context(model.register_forward_pre_hook(self._decoder, with_kwargs=True))
        stack.enter_context(model.model.encoder.register_forward_pre_hook(self._encoder, with_kwargs=True))

    def _decoder(self, _, args, kw):
        pos, ids = kw["decoder_position_ids"], kw["decoder_input_ids"]
        require(ids.shape == pos.shape and pos.shape[0] == 1, "nonphysical decoder shape")
        self.projected.append(pos[0].tolist())

    def _encoder(self, _, args, kwargs):
        pos, ids = kwargs["position_ids"], kwargs["input_ids"]
        require(ids.shape == pos.shape and pos.shape[0] == 1, "nonphysical encoder shape")
        self.encoders.append(dict(positions=pos[0].tolist(), input_ids=ids[0].tolist()))

    @staticmethod
    def advance(handle, q):
        decoder_f, encoder_f = len(handle._tape.projected), len(handle._tape.encoders)
        receipt = handle.step(q)
        physical, = handle._tape.projected[decoder_f:]
        require(physical == receipt["positions"] == sorted(set(physical)) and
                0 < len(physical) == receipt["decoder_Q"] <= q,
                "decoder position/width mismatch")
        require(len(handle._tape.encoders) - encoder_f == receipt["encoder_F"] and
                sum(len(x["positions"]) for x in handle._tape.encoders[encoder_f:]) ==
                receipt["encoder_Q"], "encoder receipt mismatch")
        handle._tape.events.append(receipt)
        return receipt
CASES = (7, 13, 25, 33, 55, 71)
CAP = 2048
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
RUNTIME = {"torch": "2.6.0+cu124", "transformers": "5.12.0", "dtype": "bf16",
           "attention": "sdpa", "experts": "grouped_mm"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x") as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.rename(path)


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def run_case(model, proc, task, q):
    data = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                    tokenize=True, add_generation_prompt=True,
                                    return_dict=True, return_tensors="pt").to(model.device)
    prompt = digest(data["input_ids"][0].tolist())
    torch.manual_seed(task["seed"])
    random.seed(task["seed"])
    np.random.seed(task["seed"])
    eos = set(model.generation_config.eos_token_id)
    special = set(proc.tokenizer.all_special_ids) | eos | {model.generation_config.pad_token_id}
    ids = error = handle = close_error = result = None
    argmax = []
    events = []
    from contextlib import ExitStack
    with ExitStack() as stack:
        tape = ParentTape(model, stack)
        widths, positions = stack.enter_context(projectors(model))
        stack.enter_context(model.register_forward_hook(
            lambda _, args, output: argmax.append(output.logits[0].argmax(-1).tolist())))
        try:
            handle = open_strict_gemma(model, data, seed=task["seed"], initial_offer=q,
                                       max_new_tokens=CAP, profile=PROFILE)
            require(len(tape.encoders) == 1 and not tape.projected, "unexpected prefill")
            require(handle.opened_prefill_q == data["input_ids"].shape[1], "prefill drift")
            while handle.status == "ready":
                require(len(events) < 12000, "unbounded parent request")
                require(time.time() < DEADLINE, "deadline reached")
                handle._tape = tape
                events.append(ParentTape.advance(handle, q))
            require(handle.status == "done", "parent did not complete")
            ids = list(handle.result())
            result = score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)
        except Exception as exc:
            import traceback
            error = dict(type=type(exc).__name__, message=str(exc),
                         traceback=traceback.format_exc())
        finally:
            if handle is not None and getattr(handle, "status", "") == "ready":
                try:
                    handle.close()
                except Exception as exc:
                    close_error = dict(type=type(exc).__name__, message=str(exc))
    hook_issue = None
    if tape.projected != positions:
        hook_issue = "top-level and decoder positions disagree"
    if not all((i, role) in widths for i in range(len(model.model.decoder.layers))
               for role in ("q_proj", "k_proj")):
        hook_issue = "missing physical query/key hook"
    if error is None:
        require(not hook_issue and not close_error and len(events) == len(tape.projected) ==
                len(argmax) and all(len(x) == len(tape.projected[i]) for i, x in enumerate(argmax)),
                "physical receipt incomplete")
    return dict(identity={k: task[k] for k in ("index", "seed", "task_id", "dataset")},
                prompt_sha256=prompt, prompt_q=data["input_ids"].shape[1],
                decoder_positions=tape.projected, top_level_positions=tape.projected,
                hook_issue=hook_issue, close_error=close_error,
                projection_widths={f"{i}:{name}": width for (i, name), width in widths.items()},
                encoder=tape.encoders, events=events, argmax=argmax,
                eos_ids=sorted(eos), special_ids=sorted(special), output_ids=ids,
                score=result, error=error)


def main():
    global DEADLINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--uuid", required=True)
    ap.add_argument("--q", type=int, choices=(32, 64, 128, 256, 512), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=Path, default=Path("/gs/code/samples.json"))
    ap.add_argument("--checkpoint", type=Path, default=Path("/gs/models/diffusiongemma-cd40195"))
    ap.add_argument("--deadline", type=int, required=True)
    args = ap.parse_args()
    DEADLINE = args.deadline
    require(os.environ["CUDA_VISIBLE_DEVICES"] == args.uuid and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") ==
            args.uuid[4:], "wrong physical board")
    require(file_sha(args.samples) == SAMPLES_SHA, "frozen samples drift")
    require(str(torch.__version__) == RUNTIME["torch"] and
            transformers.__version__ == RUNTIME["transformers"], "wrong Gemma runtime")
    args.out.mkdir(parents=False, exist_ok=False)
    registration = dict(schema="gemma-cold-noise-parent-frozen-six-v1", lane=args.lane,
                        uuid=args.uuid, q=args.q, indices=list(CASES), parent_profile=PROFILE,
                        runtime=RUNTIME, samples_sha256=SAMPLES_SHA,
                        checkpoint=str(args.checkpoint), pid=os.getpid(),
                        source_manifest_sha256=file_sha(STAGE/"source.sha256"),
                        runner_sha256=file_sha(Path(__file__)))
    save(args.out/"registration.json", registration)
    print("REGISTRATION " + json.dumps(registration, sort_keys=True,
                                       separators=(",", ":"), allow_nan=False), flush=True)
    proc = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        args.checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    tasks = load_tasks(args.samples)
    rows = []
    with torch.inference_mode():
        for ix in CASES:
            task = next(t for t in tasks if t["index"] == ix)
            require(time.time() < DEADLINE, "deadline reached")
            raw = run_case(model, proc, task, args.q)
            path = args.out/f"case-{ix:02}.json"
            save(path, raw)
            ids = raw["output_ids"]
            special = set(raw["special_ids"])
            summary = dict(index=ix, q=args.q, lane=args.lane,
                           task_id=task["task_id"], dataset=task["dataset"],
                           seed=task["seed"], prompt_sha256=raw["prompt_sha256"],
                           F=len(raw["decoder_positions"]),
                           Q=sum(map(len, raw["decoder_positions"])),
                           peak=max(map(len, raw["decoder_positions"])),
                           N=None if ids is None else sum(x not in special for x in ids),
                           correct=None if raw["score"] is None else bool(raw["score"]["correct"]),
                           eos=None if ids is None else ids[-1] in raw["eos_ids"],
                           raw_sha256=file_sha(path), error=raw["error"])
            rows.append(summary)
            save(args.out/f"receipt-{ix:02}.json", summary)
            print("CASE " + json.dumps(summary, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False), flush=True)
    summary = dict(schema=registration["schema"], status="parent-screen-complete",
                   q=args.q, registered=list(CASES), cases=rows, gpu=args.uuid,
                   pid=os.getpid(), source_manifest_sha256=registration["source_manifest_sha256"])
    save(args.out/"summary.json", summary)
    print("SUMMARY " + json.dumps(summary, sort_keys=True, separators=(",", ":"),
                                  allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
