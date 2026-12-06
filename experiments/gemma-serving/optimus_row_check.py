"""Qualification-only comparison at the Gemma decoder input boundary."""
from hashlib import sha256
from importlib import import_module
import json
from operator import index
from pathlib import Path


def verify_loaded_controller(source, controls=None):
    """Check the imported modules, not just the files in the requested tree."""
    source = Path(source).resolve(strict=True)
    if controls is None:
        controls = Path(__file__).resolve().parents[2] / "third_party/controls.json"
    manifest = json.loads(Path(controls).read_bytes())["Optimus"]
    result = {}
    for file in ("sequence.py", "unmasking.py"):
        name = "lmdeploy.pytorch.strategies.dllm." + Path(file).stem
        module = import_module(name)
        actual = Path(module.__file__).resolve(strict=True)
        expected = (source / manifest["directory"] / file).resolve(strict=True)
        if actual != expected:
            raise ValueError(f"{name} resolved outside the chosen Optimus checkout: {actual}")
        digest = sha256(actual.read_bytes()).hexdigest()
        if digest != manifest["files"][file]:
            raise ValueError(f"non-native Optimus {file}: {digest}")
        result[name] = {"path": str(actual), "sha256": digest}
    return result


def verify_decoder_positions(*, plan_buffer, n, position_base, observed_positions):
    """Compare one request's upstream block-local plan to its packed position IDs.

    Use the unmodified output buffer of fill_processing_buffers. The second
    input must come from the decoder batch after packing, not its plan.
    position_base includes any prompt/canvas offset in the decoder's IDs.
    This check never supplies rows to the model.
    """
    n = index(n)
    if not 0 < n <= len(plan_buffer):
        raise ValueError(f"invalid upstream plan length {n}")
    expected = tuple(index(position_base) + index(p) for p in plan_buffer[:n])
    observed = tuple(map(index, observed_positions))
    if observed != expected:
        raise ValueError(f"Optimus plan {expected} != decoder positions {observed}")
