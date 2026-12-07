"""PYTHONPATH shadow used only by the GSM8K edge-r2 launcher."""
import os
from pathlib import Path

if __name__ == "tools" and os.environ.get("LLADA_GSM_MIXEDQ_SHADOW") == "1":
    __path__.append(str(Path(os.environ["LLADA_GSM_MIXEDQ_ROOT"]) / "tools"))
