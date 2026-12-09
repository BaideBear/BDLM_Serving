"""Prepare a separate edge-r2 GSM8K runner, leaving the reference tree intact."""
import argparse
import os
from hashlib import sha256
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns


def stage(source, dest):
    here = Path(__file__).resolve().parents[2]
    source, dest = Path(source).resolve(), Path(dest).resolve()
    driver = Path("bdlm_serving/runtime/mixedq_request_srt.py")
    matrix = Path("tools/mixedq_serving_speed_matrix.sh")
    def digest(p):
        return sha256(p.read_bytes()).hexdigest()
    if (digest(source / driver) != "523bd107a4dc8bd361668e168f3ecaf2d7000ed1898238f15f3838dd0ee02738"
            and os.environ.get("LLADA_STAGE_ALLOW_ANY") != "1"):
        raise ValueError("expected the original edge-r2 driver")
    if digest(source / matrix) != digest(here / matrix) or dest.is_relative_to(source):
        raise ValueError("unexpected matrix launcher or destination")
    copytree(source, dest, ignore=ignore_patterns(".git", "__pycache__", "*.pyc"))
    def edit(p, old, new):
        text = p.read_text()
        if text.count(old) != 1:
            raise ValueError(f"unexpected source: {p}: {old}")
        p.write_text(text.replace(old, new))
    copy2(here / driver.parent / "mixedq_sealed_slots.py", dest / driver.parent)
    edit(dest / driver, "def _slot_prefix(live):", """def _slot_prefix(live):
    from .mixedq_sealed_slots import sealed_slot_prefix
    return sealed_slot_prefix(live)


def _reference_slot_prefix(live):""")
    edit(dest / matrix, 'PYTHONPATH="$PWD:$SGLANG_CHECKOUT', 'PYTHONPATH="$LLADA_GSM_TARGET:$PWD:$LLADA_GSM_REPO:$SGLANG_CHECKOUT')
    edit(dest / matrix, 'export CHECKPOINT=/data0/ysy/models/LLaDA2.1-mini', 'export CHECKPOINT="${LLADA_GSM_CHECKPOINT:?}"')
    edit(dest / matrix, 'WORKLOAD_CORPUS="${root%/*}/response-extension-20261201/samples.json"', 'WORKLOAD_CORPUS="${LLADA_GSM_WORKLOAD:?}"')
    edit(dest / matrix, '&& "$run" != *smoke*', '&& ${LLADA_GSM_MIXEDQ_SHADOW:-0} != 1')
    edit(dest / matrix, 'lane="$root/$run-h$GPU"', 'lane="${LLADA_GSM_OUTPUT:?}"')
    (dest / ".gsm-sealed-v1").write_text(digest(dest / driver) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args()
    stage(args.source, args.dest)
