"""Collect, validate and score complete first responses as the remote lanes finish."""
import json
import subprocess
import time

from monitor import STAGES, fetch
from protocol import HERE


def run(script, *args, python="python3"):
    subprocess.run([python, "-B", HERE / script, *args], check=True, cwd=HERE)


def watch():
    scorer = HERE.parent / "paper-quality-extra-20261215/scoring312/bin/python"
    expected = {row["case"] for row in json.loads((HERE / "matrix.json").read_text())}
    published = None
    while True:
        for host in STAGES:
            try:
                status = fetch(host, False)
                failures = set(status["failed"]).difference(status["accepted"])
                if failures:
                    print(host, "needs inspection", sorted(failures), flush=True)
                if missing := fetch(host, True)["collected"]:
                    print(host, "collected", missing, flush=True)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(host, error, flush=True)
        cases = {p.parent.name for p in (HERE / "ledgers").glob("*/*/quality-evidence.json")}
        scored = {p.stem for p in (HERE / "scores").glob("*.json")}
        current = (cases, scored)
        if current != published:
            complete = cases == expected
            run("check_runs.py", *( [] if complete else ["--incremental"]))
            run("score_pending.py", python=scorer)
            run("publish.py", *(["--final"] if complete else ["--partial"]))
            published = current
            if complete:
                return
        time.sleep(60)


if __name__ == "__main__":
    watch()
