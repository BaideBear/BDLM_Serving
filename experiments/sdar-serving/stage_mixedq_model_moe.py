"""Stage the audited SGLang SDAR MoE model beside the dense one for the Mixed-Q checkout.

The Mixed-Q runtime is the patched SGLang 0.5.6.post2 checkout, which predates the SDAR
models. ``stage_mixedq_model.py`` stages the dense model; this adds the 0.5.9
``sdar_moe.py`` (SDAR-30B-A3B) to the same external package with the same four
compatibility edits, each of which must match exactly once.
"""
import argparse
from hashlib import sha256
from pathlib import Path

from .stage_mixedq_model import PACKAGE, stage

MOE_SOURCE_SHA = "3c92ae78feb6cbff66aa0daa3bedd04b58bb82ad1b66c700f0a84dbe88ba874c"
EDITS = (
    ("qk norm import",
     "from sglang.srt.models.utils import (\n    apply_qk_norm,\n",
     "from .qknorm import apply_qk_norm\nfrom sglang.srt.models.utils import (\n"),
    ("moe utils import",
     "from sglang.srt.layers.moe.utils import (\n    RoutingMethodType,\n"
     "    filter_moe_weight_param_global_expert,\n)\n",
     "from sglang.srt.layers.moe.utils import RoutingMethodType\n"),
    ("topk layer id",
     "            use_grouped_topk=False,\n            layer_id=layer_id,\n        )\n",
     "            use_grouped_topk=False,\n        )\n"),
    ("moe weight filter",
     "            if name not in [\"correction_bias\"]\n"
     "            and filter_moe_weight_param_global_expert(\n"
     "                name, p, self.experts.num_local_experts\n            )\n",
     "            if name not in [\"correction_bias\"]\n"),
    ("next-layer sparse mode",
     "            is_next_layer_sparse=True,\n", ""),
)


def adapt_moe(raw: bytes) -> str:
    if sha256(raw).hexdigest() != MOE_SOURCE_SHA:
        raise ValueError("not the audited SGLang SDAR MoE model source")
    code = raw.decode()
    for label, old, new in EDITS:
        if code.count(old) != 1:
            raise ValueError(f"unrecognized SDAR MoE layout: {label}")
        code = code.replace(old, new)
    compile(code, "sdar_moe.py", "exec")
    return code


def stage_with_moe(dense_source: Path, moe_source: Path, parent: Path) -> Path:
    package = stage(dense_source, parent)
    (package / "sdar_moe.py").write_text(adapt_moe(moe_source.read_bytes()))
    return package


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dense_source", type=Path, help="pinned SGLang 0.5.9 sdar.py")
    parser.add_argument("moe_source", type=Path, help="pinned SGLang 0.5.9 sdar_moe.py")
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    print(stage_with_moe(args.dense_source, args.moe_source, args.parent))
