"""Exercise Gemma budget binding with the real native Optimus scheduler."""
import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys

units = import_module("experiments.gemma-serving.optimus_budget_units")


def qualify(source, calibration):
    upstream = import_module("scheduler.scheduler")
    h = units.from_original(source, calibration)
    fwd, unmask = (str(calibration / name) for name in units.ARTIFACTS)
    opts = dict(forward_time_artifact_path=fwd, unmask_artifact_path=unmask)
    engine_scheduler = upstream.build_chunked_decode_scheduler(**opts)
    mounted = units.from_live_scheduler(engine_scheduler, str(calibration))
    choices = {}
    for n in range(1, 65):
        choice = engine_scheduler.schedule(n)
        if mounted.schedule(n) != 8 * choice or mounted.schedule(n) != h.schedule(n):
            raise ValueError(f"native decision mismatch for batch {n}")
        choices[n] = choice
    fixed = upstream.build_chunked_decode_scheduler(use_fix_scheduling=True, **opts)
    for scheduler, path, error in ((object(), calibration, TypeError),
                                   (engine_scheduler, None, ValueError),
                                   (fixed, calibration, ValueError)):
        try:
            units.from_live_scheduler(scheduler, path)
        except error:
            continue
        raise AssertionError("invalid scheduler/calibration was accepted")
    return dict(qualification="native-live-factory-only", batch_sizes_checked=len(choices),
                native_chunks=choices, scale=8, rejected_invalid_configurations=3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("calibration", type=Path)
    a = p.parse_args()
    with redirect_stdout(sys.stderr):
        result = qualify(a.source, a.calibration)
    print(json.dumps(result))
