"""Start the local watcher in its own session so it outlives the launching shell."""
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
log = (here / "watch.log").open("ab")
process = subprocess.Popen([sys.executable, "-B", "watch.py"], cwd=here, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(here / "watch.pid").write_text(f"{process.pid}\n")
print("watcher pid", process.pid)
