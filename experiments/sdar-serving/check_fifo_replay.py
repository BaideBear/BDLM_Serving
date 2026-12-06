"""Compare the actual SDAR client builders without importing a model engine."""
from argparse import ArgumentParser
from importlib import import_module
import json
from pathlib import Path


PHASE_SHA = {
    "warmup": "f1cb6c1944619dee01dc2d42f7836cb9f438069a5017117c3e677b44158a6057",
    "measurement": "034454903f0fcba6b140e0a27337ab8991c475ea1615058a485721f80c45b4e2",
}


def verify(corpus, checkpoint, reference):
    from transformers import AutoTokenizer
    native = import_module("experiments.sdar-serving.native_fifo")
    optimus = import_module("experiments.sdar-serving.optimus_sdar_fifo")
    inputs = import_module("experiments.sdar-serving.qualify_inputs")
    fifo = import_module("experiments.gemma-serving.fifo_contract")
    frozen, report = inputs._qualify(corpus, checkpoint, reference)
    tasks, _ = native.load_frozen_tasks(corpus)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
    native_plan = native.build_sdar_requests(tasks, tok)
    phases = {}
    for phase in ("warmup", "measurement"):
        clients = optimus.plan_from_frozen_inputs(frozen, phase)
        other = native_plan[f"{phase}_requests"]
        rows = []
        for a, b in zip(clients, other, strict=True):
            fields = ("rid", "input_ids", "seed", "max_new_tokens")
            row = [getattr(a, k) for k in fields]
            if row != [getattr(b, k) for k in fields]:
                raise ValueError(f"SDAR {phase} replay differs for {a.rid}")
            rows.append(row)
        phases[phase] = dict(count=len(rows), sha256=fifo.canonical_sha256(rows))
        if phases[phase]["sha256"] != PHASE_SHA[phase]:
            raise ValueError(f"both {phase} clients differ from the frozen SDAR reference")
    return dict(schema="sdar-fifo-replay-v1", phases=phases, inputs=report,
                clients=["native_sglang", "native_optimus"], gpu_executed=False)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("corpus", "checkpoint", "reference"):
        parser.add_argument(name, type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), sort_keys=True, indent=2))
