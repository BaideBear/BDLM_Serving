"""Use the frozen Optimus scheduler in B32 units; scale only its output."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path

SOURCE = {"scheduler/scheduler.py": "14eb02a2e548ba678f562335c0f3959ba872028468c549d710775ba5959c0716",
          "scheduler/estimators.py": "dd28a9bfb7350df9e51fd628b9f90bcc398e057526651549fa3289354f6aba26"}
ARTIFACTS = {"fwd_llada_mini_tp1.json": "1f8c2cd7eee5b06238d079d971909ab8c14637409f562ac9ec36ab54357ee4e5",
             "unmask_llada_mini_sharegpt.json": "cc9924ed93126e40be7e62bcde9cdba9b8935d6896bb4e1dd2ceaeaf6232e821"}


def checked(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"unexpected Optimus source/calibration: {path}")


@dataclass(frozen=True)
class GemmaChunkUnits:
    native: object

    def schedule(self, batch_size):
        original = self.native.schedule(batch_size)
        if type(original) is not int or not 1 <= original <= 32:
            raise ValueError(f"unexpected native chunk: {original!r}")
        return original * 8


def from_original(source, calibration):
    scheduler = import_module("scheduler.scheduler")
    estimators = import_module("scheduler.estimators")
    for module, (name, digest) in zip((scheduler, estimators), SOURCE.items(), strict=True):
        path = source / name
        if Path(module.__file__).resolve() != path.resolve():
            raise ValueError(f"wrong native import path for {name}")
        checked(path, digest)
    for name, digest in ARTIFACTS.items():
        checked(calibration / name, digest)
    fwd, unmask = (str(calibration / name) for name in ARTIFACTS)
    native = scheduler.build_chunked_decode_scheduler(
        forward_time_artifact_path=fwd, unmask_artifact_path=unmask)
    if type(native) is not scheduler.ChunkedDecodeScheduler:
        raise RuntimeError("native Optimus estimator initialization failed")
    return GemmaChunkUnits(native)


def from_live_scheduler(native, calibration):
    """Bind the real engine's scheduler class to the frozen B32 calibration.

    LMDeploy chooses its initial estimator files by scenario name. Gemma has
    no upstream scenario; explicitly load the measured LLaDA calibration with
    the same upstream factory rather than inheriting unknown default files.
    """
    module = import_module("scheduler.scheduler")
    if type(native) is not module.ChunkedDecodeScheduler:
        raise TypeError("Gemma scaling requires the live native Optimus scheduler")
    if native._use_fix_scheduling or (native._min_chunk_size, native._max_chunk_size) != (1, 32):
        raise ValueError("unexpected native Optimus scheduling mode or bounds")
    if not calibration:
        raise ValueError("Gemma needs the frozen native calibration directory")
    return from_original(Path(module.__file__).resolve().parents[1], Path(calibration))


def replay(wrapper, lane):
    """Read the existing LLaDA run on the cluster; return only aggregates."""
    hist = Counter()
    for line in (lane / "rounds.jsonl").read_text().splitlines():
        row = json.loads(line)
        chunk = wrapper.schedule(row["actual_n"])
        if chunk != 8 * row["chunk"]:
            raise ValueError(f"wrong native decision at {lane.name}, round {row['round']}")
        hist[row["chunk"]] += 1
    report = json.loads((lane / "summary.json").read_bytes())
    if (report["status"] != "complete" or report["physical_decoder_F"] != hist.total()
            or {int(k): v for k, v in report["chunks"].items()} != hist
            or report["artifacts_sha256"] != ARTIFACTS):
        raise ValueError("incomplete or differently calibrated reference run")
    return {"batch": report["n_target"], "verified_rounds": hist.total(),
            "native_chunks": dict(sorted(hist.items()))}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "calibration", "reference"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    wrapper = from_original(a.source, a.calibration)
    print(json.dumps(dict(kind="scheduler-replay-not-gemma-speed", scale=8,
        sources=SOURCE, calibration=ARTIFACTS,
        replay=[replay(wrapper, a.reference/f"b{b}"/"elastic") for b in (16, 32, 64, 128, 256)],
        gemma_full_batch_offers={b: wrapper.schedule(b) for b in (2, 4, 8, 16, 32, 64)})))
