"""Exercise the production shell queue with a stand-in launcher and no devices."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest


class MarginQueueTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("flock") and shutil.which("sha256sum"), "Linux queue tools")
    def test_two_workers_obey_barrier_and_never_repeat_oom(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = Path(__file__).with_name("margin_sweep.sh")
            queue = root / "queue.sh"
            queue.write_text(source.read_text().replace(
                "d=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201", 'd="$TEST_ROOT"'
            ).replace("sleep 10", "sleep 0.05"))
            runner = root / "experiments/gemma-serving/mixedq_run.sh"
            runner.parent.mkdir(parents=True)
            runner.write_text('''set -eu
bs=$2
dir="$TEST_ROOT/$4"
mkdir "$dir"
printf "%s %s %s\\n" "$GEMMA_HEADROOM_PERCENT" "$bs" "$1" >> "$TEST_ROOT/started"
sleep 0.06
p=$GEMMA_HEADROOM_PERCENT
if [[ $bs == 64 ]]; then
    printf '{"status":"oom_excluded"}' > "$dir/$bs.json"
    echo "restored holder fixture"
    exit 1
fi
python3 -c 'import json,sys; p=int(sys.argv[1]); print(json.dumps(dict(status="complete", completed_requests=2048, formal_finite_fifo=True, latency_margin=p/100, policy_arm="include_zero" if p else "control", planning=dict(upgraded_requests=0))))' "$p" > "$dir/$bs-measurement.json"
cp "$dir/$bs-measurement.json" "$dir/$bs.json"
echo "restored holder fixture"
''')
            (root / "gemma-matrix-code.sha256").write_bytes(
                subprocess.check_output(["sha256sum", str(runner)]))
            env = dict(os.environ, GEMMA_FROZEN_CODE=temp, TEST_ROOT=temp)
            with subprocess.Popen(["bash", str(queue), "4"], env=env, stdout=subprocess.DEVNULL) as worker:
                subprocess.run(["bash", str(queue), "0", "2"], env=env,
                               stdout=subprocess.DEVNULL, check=True, timeout=30)
                self.assertEqual(worker.wait(timeout=30), 0)
            lines = [line.split() for line in (root / "started").read_text().splitlines()]
            self.assertEqual([int(p) for p, _, _ in lines], [p for p in (10, 0, 20, 30) for _ in range(6)])
            self.assertEqual(len({(p, b) for p, b, _ in lines}), 24)
            self.assertEqual(sum(gpu == "0" for _, _, gpu in lines), 2)
            subprocess.run(["bash", str(queue), "4"], env=env, check=True, timeout=10)
            self.assertEqual(len((root / "started").read_text().splitlines()), 24)


if __name__ == "__main__":
    unittest.main()
