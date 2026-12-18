"""Apply the registered n164 holder transaction to one online panel bundle."""

import argparse
from functools import partial
from importlib import import_module
from pathlib import Path
from sys import argv, path as import_path


RUNNERS = {"run-online-engine.py", "run-online-flowblock.py", "run-online-llada.py", "run-online-sdar.py",
           "run-online-sdar-slo.py"}


def run():
    guard = import_module("experiments.sdar-serving.gpu_handoff")
    if "--" not in argv:
        raise ValueError("separate the runner arguments with --")
    split = argv.index("--")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--timeout", type=int, required=True)
    p.add_argument("--runner", choices=sorted(RUNNERS), required=True)
    args = p.parse_args(argv[1:split])
    root = Path(__file__).resolve().parent
    runner = (root / args.runner).resolve(strict=True)
    if runner.parent != root:
        raise ValueError("online runner is outside the staged benchmark directory")

    def children(kind, gpu, target, remaining):
        if any(a == "--" or a.startswith(("--gpu-uuid", "--output")) for a in remaining):
            raise ValueError("the holder transaction chooses the physical device and output")
        return ["-B", "-u", str(runner), *remaining, "--gpu-uuid", guard.UUID[gpu],
                "--output", str(target / "evaluation")]

    guard.ENTRIES["online"] = args.runner
    guard.child_args = children
    # The holder publishes its iteration counter every two seconds.
    import_path.insert(0, str(guard.HERE.parent / "gemma-serving"))
    holder_guard = import_module("optimus_gemma_smoke_handoff")
    holder_guard.Handoff = partial(holder_guard.Handoff, interval=3.0)
    guard.main(["online", "--execute", "--gpu", str(args.gpu), "--python", args.python, "--run-dir", str(args.run_dir),
                "--timeout", str(args.timeout), "--", *argv[split + 1:]])


if __name__ == "__main__":
    run()
