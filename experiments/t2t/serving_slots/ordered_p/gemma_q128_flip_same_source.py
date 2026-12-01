"""Use the standard H0 holder handoff but import the archived A800 implementation."""
from pathlib import Path
import os
import subprocess
import sys


def main(mode, output):
    root = Path(__file__).resolve().parent
    branch = root/"old-a800"
    if mode == "preflight":
        import gemma_q32_closing_run as registered
        import json

        _, _, _, _, reg = registered.preflight("H0")
        subprocess.run(["sha256sum", "--quiet", "-c", "runner/live-runtime.sha256"], cwd=branch, check=True)
        print(json.dumps(reg, sort_keys=True))
        return
    assert mode == "run" and (output/"registration.json").is_file()
    # Put only the original implementation first, including for transitive imports.
    os.chdir(branch)
    os.environ["PYTHONPATH"] = str(branch)+":"+os.environ["PYTHONPATH"]
    os.execv(sys.executable, [sys.executable, "-Bu", str(branch/"gemma_q128_flip_a2.py"), "same-source-h0"])


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
