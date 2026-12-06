"""Stage the audited SGLang SDAR model for the older Mixed-Q checkout only."""
import argparse
from hashlib import sha256
from pathlib import Path

SOURCE_SHA = "fd3362daf3230f3a8bb786ba223693fa8637eb95801d674d2ecb2872de97dfa8"
PACKAGE = "mixedq_sdar_models"
IMPORT = "from sglang.srt.models.utils import (\n    apply_qk_norm,\n"
COMPAT = """\
from .qknorm import apply_qk_norm
from sglang.srt.models.utils import (
"""


def stage(source, parent):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("not the audited SGLang SDAR model source")
    code = raw.decode()
    if code.count(IMPORT) != 1:
        raise ValueError("unrecognized SDAR import layout")
    code = code.replace(IMPORT, COMPAT)
    # The older TP1 communicator has no next-layer sparse mode. SDAR is dense throughout.
    next_layer = "            is_next_layer_sparse=False,\n"
    if code.count(next_layer) != 1:
        raise ValueError("unrecognized SDAR block layout")
    code = code.replace(next_layer, "")
    compile(code, str(source), "exec")
    package = parent / PACKAGE
    package.mkdir(parents=True, exist_ok=False)
    (package / "__init__.py").touch()
    (package / "sdar.py").write_text(code)
    (package / "qknorm.py").write_bytes(Path(__file__).with_name("mixedq_qknorm.py").read_bytes())
    return package


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("parent", type=Path)
    args = p.parse_args()
    print(stage(args.source, args.parent))
