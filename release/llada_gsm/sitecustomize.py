"""Put the GSM8K shadow before a CODE_ROOT that h800_screen prepends.

The guard is explicit: ordinary users of this checkout never reorder ``sys.path``.
Only the Mixed-Q GSM8K launcher sets ``LLADA_GSM_MIXEDQ_SHADOW=1``.  Python runs
this file before ``-m tools.mixedq_scheduler32`` resolves the module, so the
target shadow wins even though ``tools/mixedq_h800_screen.sh`` prepends
``$PWD`` (the sealed edge-r2 checkout) to ``PYTHONPATH``.
"""
from pathlib import Path
import os
import sys

if os.environ.get("LLADA_GSM_MIXEDQ_SHADOW") == "1":
    target = str(Path(__file__).resolve().parent)
    resolved = Path(target).resolve()
    sys.path[:] = [target] + [
        value for value in sys.path
        if value and Path(value).resolve() != resolved
    ]
