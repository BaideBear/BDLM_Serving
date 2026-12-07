"""Stdlib-only deployment and handoff regressions; no CUDA or holder process."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimus_gemma_smoke_deploy as deploy
import optimus_gemma_smoke_bootstrap as boot
import optimus_gemma_smoke_handoff as guard

UUID = "GPU-test-physical-device"


class FakeHolder:
    def __init__(self):
        self.pid, self.ticks, self.iterations = 123, 1, 0
        self.running = True
        self.foreign = []
        self.calls = []
        self.params = dict(memory_gib=16, duty=.5, matrix_size=4096)
        self.fail_start = False

    def snapshot(self, gpu):
        self.iterations += 1
        instance = dict(pid=self.pid, gpu_uuid=UUID, token=str(self.ticks),
                        start_ticks=self.ticks, **self.params)
        heartbeat = dict(pid=self.pid, gpu_uuid=UUID, token=str(self.ticks),
                         phase="running", updated_at=time.time(), iterations=self.iterations)
        return dict(gpu=gpu, running=self.running, phase="running" if self.running else "stopped",
                    pid=self.pid if self.running else None, instance=instance,
                    heartbeat=heartbeat, gpu_status=dict(uuid=UUID))

    def compute_pids(self, uuid):
        return ([self.pid] if self.running else []) + list(self.foreign)

    def query_gpu(self, gpu):
        return dict(uuid=UUID)

    def stop(self, gpu, args):
        self.calls.append(("stop", gpu))
        self.running = False

    def start(self, gpu, args):
        self.calls.append(("start", gpu, args.memory_gib, args.duty, args.matrix_size))
        if self.fail_start:
            raise RuntimeError("simulated holder failure")
        self.running = True
        self.pid += 1
        self.ticks += 1
        self.params = {k: getattr(args, k) for k in self.params}


class SmokeTests(unittest.TestCase):
    def test_driver_timeout_requires_a_fresh_successful_pid_list(self):
        holder = FakeHolder()
        timeout = subprocess.TimeoutExpired("nvidia-smi", 10)
        with patch.object(holder, "compute_pids", side_effect=[timeout, [321, 999]]), \
                patch.object(guard, "owned_children", return_value={321: {}}):
            foreign, _ = guard.foreign_compute(holder, UUID, None, 1, {})
        self.assertEqual(foreign, {999})
        with patch.object(holder, "compute_pids", side_effect=timeout) as query:
            with self.assertRaises(subprocess.TimeoutExpired):
                guard.foreign_compute(holder, UUID, None, 1, {})
        self.assertEqual(query.call_count, 2)

    def test_driver_can_report_a_just_retired_owned_checker(self):
        holder = FakeHolder()
        with patch.object(holder, "compute_pids", side_effect=[[321, 654], [321]]), \
                patch.object(guard, "owned_children", return_value={321: {}}), \
                patch.object(guard, "process_info", return_value=None):
            foreign, _ = guard.foreign_compute(holder, UUID, None, 1, {654: {}})
        self.assertEqual(foreign, set())

    def test_reused_live_unknown_and_persistent_driver_pids_still_block(self):
        holder = FakeHolder()
        with patch.object(holder, "compute_pids", side_effect=[[4, 5, 6], [5, 6]]), \
                patch.object(guard, "owned_children", return_value={}), \
                patch.object(guard, "process_info", side_effect=lambda p: {} if p == 4 else None):
            foreign, _ = guard.foreign_compute(holder, UUID, None, 1, {4: {}, 5: {}})
        self.assertEqual(foreign, {4, 5, 6})

    def test_no_execute_never_invokes_a_subprocess(self):
        with patch.object(guard.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                guard.main(["--release", "/not-read", "--run-dir", "/not-written",
                            "--gpu", "4", "--expected-uuid", UUID])
            run.assert_not_called()

    def test_success_preserves_holder_parameters(self):
        holder, journal = FakeHolder(), {}
        handoff = guard.Handoff(holder, 4, UUID, journal, interval=0)
        result = guard.atomic_run(handoff, lambda: "smoke passed", lambda: None)
        self.assertEqual(result, "smoke passed")
        self.assertTrue(journal["holder_restored"])
        self.assertFalse(journal["restoration_required"])
        self.assertEqual(holder.calls, [("stop", 4), ("start", 4, 16, .5, 4096)])

    def test_failure_timeout_and_signal_restore(self):
        for error in (RuntimeError("forward failed"),
                      subprocess.TimeoutExpired("smoke", 1),
                      InterruptedError("SIGTERM")):
            with self.subTest(error=type(error).__name__):
                holder, journal = FakeHolder(), {}
                handoff = guard.Handoff(holder, 0, UUID, journal, interval=0)
                cleaned = []

                def work():
                    raise error

                with self.assertRaises(type(error)):
                    guard.atomic_run(handoff, work, lambda: cleaned.append(True))
                self.assertEqual(cleaned, [True])
                self.assertTrue(journal["holder_restored"])
                self.assertTrue(holder.running)

    def test_cleanup_failure_still_restores(self):
        holder, journal = FakeHolder(), {}
        handoff = guard.Handoff(holder, 4, UUID, journal, interval=0)

        def cleanup():
            raise RuntimeError("cleanup failed")

        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            guard.atomic_run(handoff, lambda: None, cleanup)
        self.assertTrue(journal["holder_restored"])

    def test_surviving_cpu_descendant_blocks_holder_restart(self):
        holder, journal = FakeHolder(), {}
        handoff = guard.Handoff(holder, 4, UUID, journal, interval=0)
        # It is not yet in compute_pids, but can still initialize CUDA later.
        with patch.object(guard, "owned_children",
                          return_value={777: dict(pid=777, state="S")}):
            with self.assertRaisesRegex(RuntimeError, "descendants still alive"):
                guard.atomic_run(
                    handoff, lambda: None, lambda: None,
                    lambda: guard.assert_quiescent(None, 1, journal),
                )
        self.assertFalse(holder.running)
        self.assertTrue(journal["restoration_required"])
        self.assertEqual(journal["surviving_owned_pids"], [777])
        self.assertEqual(holder.calls, [("stop", 4)])

    def test_foreign_task_aborts_without_stopping_holder(self):
        holder, journal = FakeHolder(), {}
        holder.foreign = [999]
        handoff = guard.Handoff(holder, 4, UUID, journal, interval=0)
        with self.assertRaisesRegex(RuntimeError, "external compute"):
            guard.atomic_run(handoff, lambda: self.fail("must not run"), lambda: None)
        self.assertEqual(holder.calls, [])

    def test_wrong_uuid_aborts_without_stopping_holder(self):
        holder, journal = FakeHolder(), {}
        handoff = guard.Handoff(holder, 4, "GPU-wrong", journal, interval=0)
        with self.assertRaisesRegex(RuntimeError, "UUID/identity"):
            guard.atomic_run(handoff, lambda: None, lambda: None)
        self.assertEqual(holder.calls, [])

    def test_partial_stop_error_still_restores(self):
        holder, journal = FakeHolder(), {}
        original_stop = holder.stop

        def stop(*args):
            original_stop(*args)
            raise RuntimeError("stop command errored after release")

        holder.stop = stop
        with self.assertRaisesRegex(RuntimeError, "after release"):
            guard.atomic_run(guard.Handoff(holder, 0, UUID, journal, interval=0),
                             lambda: None, lambda: None)
        self.assertTrue(journal["holder_restored"])

    def test_restore_failure_cannot_be_reported_as_success(self):
        holder, journal = FakeHolder(), {}
        holder.fail_start = True
        with self.assertRaisesRegex(RuntimeError, "restoration failed"):
            guard.atomic_run(guard.Handoff(holder, 4, UUID, journal, interval=0),
                             lambda: "passed", lambda: None)
        self.assertTrue(journal["restoration_required"])
        self.assertNotIn("holder_restored", journal)
        self.assertEqual(len(journal["restore_attempt_errors"]), 2)

    def test_live_holder_requires_fresh_heartbeat(self):
        holder = FakeHolder()
        snapshot = holder.snapshot(4)
        snapshot["heartbeat"]["updated_at"] -= 30
        with self.assertRaisesRegex(RuntimeError, "heartbeat"):
            guard.holder_identity(snapshot, 4, UUID)
        snapshot = holder.snapshot(4)
        snapshot["heartbeat"]["pid"] += 1
        with self.assertRaisesRegex(RuntimeError, "identity"):
            guard.holder_identity(snapshot, 4, UUID)

    def test_slow_second_snapshot_does_not_expire_first_evidence(self):
        holder = FakeHolder()
        # Each snapshot and its validation happen together; elapsed time between
        # snapshots can exceed the heartbeat freshness limit on a busy host.
        with patch.object(guard.time, "time", side_effect=[100., 101., 120., 121.]):
            latest = guard.Handoff(holder, 0, UUID, {}, interval=0).verify_progress()
        self.assertEqual(latest["heartbeat"]["iterations"], 2)

    def test_remap_never_starts_holder_on_wrong_device(self):
        holder, journal = FakeHolder(), {}
        original_stop = holder.stop

        def stop(*args):
            original_stop(*args)
            holder.query_gpu = lambda gpu: dict(uuid="GPU-remapped")

        holder.stop = stop
        with self.assertRaisesRegex(RuntimeError, "remapped GPU index"):
            guard.atomic_run(guard.Handoff(holder, 4, UUID, journal, interval=0),
                             lambda: None, lambda: None)
        self.assertEqual(holder.calls, [("stop", 4)])
        self.assertTrue(journal["restoration_required"])

    def test_established_holder_retry_only_verifies(self):
        holder, journal = FakeHolder(), {}
        handoff = guard.Handoff(holder, 4, UUID, journal, interval=0)
        handoff.acquire()
        original_verify = handoff.verify_progress
        failures = [True]

        def verify(expected=None):
            if failures:
                failures.pop()
                raise RuntimeError("first progress sample failed")
            return original_verify(expected)

        handoff.verify_progress = verify
        handoff.restore()
        self.assertEqual([c[0] for c in holder.calls], ["stop", "start"])
        self.assertTrue(journal["holder_restored"])

    def test_journal_is_persisted_before_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "handoff.json"
            journal = guard.Journal(path, {})
            holder = FakeHolder()
            original_stop = holder.stop

            def stop(*args):
                self.assertTrue(json.loads(path.read_text())["restoration_required"])
                original_stop(*args)

            holder.stop = stop
            guard.atomic_run(guard.Handoff(holder, 4, UUID, journal, interval=0),
                             lambda: None, lambda: None)
            self.assertTrue(json.loads(path.read_text())["holder_restored"])

    def test_stage_checksums_controlled_path_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            release = Path(temp) / "release"
            runtime = dict(native_root="/native", calibration_root="/calibration",
                           hf_deps="/hf")
            source = HERE.parents[1]
            if not (source / "experiments/t2t/serving_slots/gemma_wave_kv.py").exists():
                # Installed releases relocate WaveKV into the overlay. Rebuild
                # a tiny input fixture without relying on a full repo on n164.
                source = Path(temp) / "input-repo"
                shutil.copytree(HERE.parents[1], source)
                wave = source / "experiments/t2t/serving_slots/gemma_wave_kv.py"
                wave.parent.mkdir(parents=True)
                shutil.copyfile(HERE / "gemma_wave_kv.py", wave)
            deploy.stage(source, release, runtime)
            data = boot.read_release(release)
            self.assertGreater(len(data["files"]), 20)
            with patch.dict(os.environ, {"PYTHONPATH": "/calibration/engine:/sglang",
                                         "LMDEPLOY_SKIP_WARMUP": "0"}):
                env = boot.controlled_env(release)
                self.assertEqual(boot.controlled_env(release, visible=UUID)["LMDEPLOY_SKIP_WARMUP"], "1")
            self.assertEqual(env["LMDEPLOY_SKIP_WARMUP"], "1")
            self.assertNotIn("/calibration", env["PYTHONPATH"])
            self.assertNotIn("/sglang", env["PYTHONPATH"])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            path = release / "repo/experiments/gemma-serving/optimus_canvas.py"
            path.write_text("# unexpected change")
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                boot.read_release(release)

    def test_observer_does_not_change_arguments_or_return(self):
        views = [type("View", (), {"q_len": 3})(), type("View", (), {"q_len": 5})()]
        marker = object()

        class Bridge:
            def _decoder_packed(self, got, *args, **kwargs):
                self.seen = got, args, kwargs
                self.last_packed_stats = dict(mode="packed_varlen", batch=2)
                return marker

        bridge, events = Bridge(), []
        original = Bridge._decoder_packed
        with boot.observe_packed(Bridge, events):
            self.assertIs(bridge._decoder_packed(views, marker, test=marker), marker)
        self.assertIs(Bridge._decoder_packed, original)
        self.assertEqual(bridge.seen, (views, (marker,), {"test": marker}))
        self.assertEqual(events[0]["q_lengths"], [3, 5])

    @unittest.skipUnless(sys.platform == "linux", "real orphan cleanup uses Linux /proc")
    def test_orphan_after_leader_exit_is_reaped_without_gpu(self):
        # A separate CPU-only process owns the subreaper setting and fork tree.
        driver = r'''
import os,subprocess,sys,time
from pathlib import Path
import optimus_gemma_smoke_handoff as g
g.enable_subreaper()
child = subprocess.Popen([sys.executable, "-c",
    "import os,time; p=os.fork(); "
    "os._exit(0) if p else None; os.setsid(); time.sleep(120)"],
    start_new_session=True)
start=g.process_info(os.getpid())["start"]
child.wait(timeout=5)
deadline=time.monotonic()+5
while not g.owned_children(child,start) and time.monotonic()<deadline:
    time.sleep(.01)
assert g.owned_children(child,start), "orphan was not adopted"
g.stop_child(child,start)
assert not [p for p in g.owned_children(child,start).values() if p["state"]!="Z"]
'''
        env = dict(os.environ, PYTHONPATH=str(HERE), CUDA_VISIBLE_DEVICES="")
        subprocess.run([sys.executable, "-B", "-c", driver], env=env, check=True, timeout=30)

    @unittest.skipUnless(sys.platform == "linux", "unpublished spawn cleanup uses Linux /proc")
    def test_signal_before_popen_result_assignment_cleans_real_cpu_child(self):
        driver = r'''
import os,signal,subprocess,sys
import optimus_gemma_smoke_handoff as g
g.enable_subreaper()
start=g.process_info(os.getpid())["start"]
def interrupted(*_):
    raise InterruptedError("signal before publication")
signal.signal(signal.SIGTERM,interrupted)
def spawn():
    # Popen has created the process but the caller has not received its handle.
    unpublished=subprocess.Popen([sys.executable,"-c","import time; time.sleep(120)"],
                                 start_new_session=True)
    os.kill(os.getpid(),signal.SIGTERM)
    return unpublished
child=None
try:
    child=spawn()
except InterruptedError:
    assert child is None
finally:
    g.stop_child(child,start)
assert not [p for p in g.owned_children(None,start).values() if p["state"]!="Z"]
'''
        env = dict(os.environ, PYTHONPATH=str(HERE), CUDA_VISIBLE_DEVICES="")
        subprocess.run([sys.executable, "-B", "-c", driver], env=env, check=True, timeout=30)

    def test_validator_demands_physical_packed_evidence(self):
        rids = [str(i) for i in range(guard.formal.REFILL_SMOKE_REQUESTS)]
        phase = dict(
            reconciliation=dict(ok=True), fifo_admission_ok=True, finished=rids,
            lifecycle_glue=dict(status="bound", prefill_events=len(rids), unmask_events=1),
            physical_forwards=1,
            waves=[dict(active=2, physical_forward=1, decoder_q=8, rows_agree=True)],
        )
        payload = dict(status="smoke", formal_result=False, batch_size=2, identity_ok=True,
                       smoke_requests=rids, phase=phase)
        observation = dict(calls=[dict(requests=2, q_lengths=[3, 5], stats=dict(
            mode="packed_varlen", batch=2, physical_compute_rows=8, padded_rows=0))])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            actual = root / "result.json.smoke/smoke.json"
            actual.parent.mkdir()
            actual.write_text(json.dumps(payload))
            (root / "smoke-entry.json").write_text(json.dumps(
                dict(output=str(actual), cli_exit_code=0)))
            (root / "packed-observation.json").write_text(json.dumps(observation))
            self.assertTrue(guard.validate_smoke(root)["packed_bs2_verified"])
            wrong = copy.deepcopy(observation)
            wrong["calls"][0]["stats"]["mode"] = "padded_ragged"
            (root / "packed-observation.json").write_text(json.dumps(wrong))
            with self.assertRaisesRegex(RuntimeError, "adapter packed"):
                guard.validate_smoke(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
