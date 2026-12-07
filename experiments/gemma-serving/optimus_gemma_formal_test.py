"""Synthetic stdlib-only formal-run regressions. No real CUDA/holder calls."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimus_gemma_formal as formal
import optimus_gemma_formal_matrix as matrix
import optimus_gemma_smoke_bootstrap as boot
import optimus_gemma_smoke_deploy as deploy
import optimus_gemma_smoke_handoff as guard

UUID = "GPU-synthetic-no-device"


class SyntheticOOM(Exception):
    pass


class SyntheticCLI:
    def __init__(self, run_dir, bs=2, failure=None, stage=None, exit_code=0):
        self.run_dir, self.bs = Path(run_dir), bs
        self.failure, self.stage, self.exit_code = failure, stage, exit_code
        self.calls = []

    def run_phase(self, engine, requests, *, phase, batch_size):
        self.calls.append(phase)
        if phase == self.stage:
            raise self.failure
        rids = [r.rid for r in requests]
        start = 100 if phase == "warmup" else 300
        return dict(
            phase=phase, planned=rids, admitted=rids, finished=rids,
            receipt=dict(status="complete", separate=True, rids=rids),
            reconciliation=dict(ok=True), fifo_admission_ok=True, runner_errors=[],
            hooks={}, window=dict(started_ns=start, ended_ns=start + 100),
        )

    def main(self, args):
        if self.stage == "setup":
            raise self.failure
        phases = {}
        for phase in ("warmup", "measurement"):
            requests = [SimpleNamespace(rid=f"{phase}-{i}") for i in range(2)]
            phases[phase] = self.run_phase(None, requests, phase=phase, batch_size=self.bs)
        formal.write(self.run_dir / "result.json", dict(
            status="complete", formal_result=True, batch_size=self.bs,
            summary=dict(status="accepted", accepted=True, batch_size=self.bs,
                         wall_seconds=1.e-7, synthetic_test_only=True),
            **phases,
        ))
        return self.exit_code


def smoke_fixture(release, run_dir):
    """Synthetic successful guard evidence; never used as a real qualification."""
    run_dir.mkdir()
    device = dict(expected_uuid=UUID, actual_uuid=UUID, physical_index=0)
    rids = [str(i) for i in range(formal.REFILL_SMOKE_REQUESTS)]
    phase = dict(
        reconciliation=dict(ok=True), fifo_admission_ok=True, finished=rids,
        runner_errors=[], hooks={},
        lifecycle_glue=dict(status="bound", prefill_events=len(rids), unmask_events=1),
        physical_forwards=1,
        waves=[dict(active=2, physical_forward=1, decoder_q=3, rows_agree=True)],
    )
    formal.write(run_dir / "result.json", dict(
        status="smoke", formal_result=False, batch_size=2, identity_ok=True,
        smoke_requests=rids, phase=phase,
    ))
    formal.write(run_dir / "smoke-entry.json",
                 dict(output=str(run_dir / "result.json"), cli_exit_code=0))
    formal.write(run_dir / "packed-observation.json", dict(
        calls=[dict(requests=2, q_lengths=[1, 2],
                    stats=dict(mode="packed_varlen", batch=2, physical_compute_rows=3,
                               padded_rows=0))]))
    formal.write(run_dir / "device.json", device)
    formal.write(run_dir / "deployment.json", dict(
        release_sha256=deploy.sha(release / "release.json"), deployment_ok=True,
        gpu_smoke_ready=True, cuda_initialized=False, blockers=[],
    ))
    formal.write(run_dir / "handoff.json", dict(
        **formal.binding(release, 2, "smoke"), gpu=0, uuid=UUID, ok=True,
        holder_restored=True, restoration_required=False, gpu_started=True,
        smoke_exit_code=0, packed_bs2_verified=True, actual_cuda_device=device,
        synthetic_test_only=True,
    ))
    return formal.seal_smoke(release, run_dir)


class FormalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def release(self):
        runtime = dict(native_root="/native", calibration_root="/calibration",
                       hf_deps="/hf", holder_python=sys.executable)
        source = HERE.parents[1]
        if not (source / "experiments/t2t/serving_slots/gemma_wave_kv.py").exists():
            import shutil
            source = self.root / "input-repo"
            shutil.copytree(HERE.parents[1], source)
            wave = source / "experiments/t2t/serving_slots/gemma_wave_kv.py"
            wave.parent.mkdir(parents=True)
            shutil.copyfile(HERE / "gemma_wave_kv.py", wave)
        release = self.root / "release"
        deploy.stage(source, release, runtime)
        return release

    def test_smoke_gate_exact_release_and_raw_tamper(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        self.assertEqual(formal.verify_smoke(release, receipt)["release_sha256"],
                         deploy.sha(release / "release.json"))
        result = receipt.parent / "result.json"
        result.write_text(result.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "seal changed"):
            formal.verify_smoke(release, receipt)

    def test_release_change_requires_new_smoke(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        manifest = formal.read(release / "release.json")
        manifest["runtime"]["checkpoint"] = "/different/checkpoint"
        formal.write(release / "release.json", manifest)
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            formal.verify_smoke(release, receipt)

    def test_release_source_mutation_and_launcher_mismatch(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        wrong = self.root / "optimus_gemma_smoke_handoff.py"
        wrong.write_text("# wrong executable\n")
        with self.assertRaisesRegex(ValueError, "launcher differs"):
            formal.matching_launcher(release, wrong)
        (release / "repo/experiments/gemma-serving/optimus_canvas.py").write_text("# changed")
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            formal.verify_smoke(release, receipt)

    def test_failed_or_unrestored_or_old_unbound_smoke_cannot_seal(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        original = formal.read(receipt.parent / "handoff.json")
        for updates in (dict(ok=False), dict(holder_restored=False),
                        dict(restoration_required=True), dict(gpu_started=False),
                        dict(release_sha256=None), dict(smoke_exit_code=1)):
            with self.subTest(updates=updates):
                formal.write(receipt.parent / "handoff.json", dict(original, **updates))
                with self.assertRaises(ValueError):
                    formal.verify_smoke(release, receipt)

    def test_forged_deployment_or_device_cannot_seal(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        device = formal.read(receipt.parent / "device.json")
        formal.write(receipt.parent / "device.json", dict(device, actual_uuid="GPU-other"))
        with self.assertRaisesRegex(ValueError, "device evidence"):
            formal.verify_smoke(release, receipt)
        formal.write(receipt.parent / "device.json", device)
        deployment = formal.read(receipt.parent / "deployment.json")
        formal.write(receipt.parent / "deployment.json", dict(deployment, cuda_initialized=True))
        with self.assertRaisesRegex(ValueError, "deployment receipt"):
            formal.verify_smoke(release, receipt)

    def test_guard_missing_gate_precedes_subprocess_holder_and_run_dir(self):
        release = self.release()
        with patch.object(guard.subprocess, "run") as run, \
                patch.object(guard.importlib.util, "spec_from_file_location") as holder:
            with self.assertRaises(SystemExit):
                guard.main(["--release", str(release), "--run-dir", str(self.root / "new"),
                            "--mode", "formal", "--gpu", "0", "--expected-uuid", UUID,
                            "--execute"])
            run.assert_not_called()
            holder.assert_not_called()
        self.assertFalse((self.root / "new").exists())

    def test_gate_before_bootstrap_cuda_or_lease(self):
        with patch.object(boot, "check") as check, patch.object(boot.os, "fstat") as stat:
            with self.assertRaisesRegex(ValueError, "verified smoke"):
                boot.smoke("/unused", self.root, UUID, 1, mode="formal")
            check.assert_not_called()
            stat.assert_not_called()

    def test_guard_formal_end_to_end_with_synthetic_backend_and_holder(self):
        from optimus_gemma_smoke_test import FakeHolder
        import signal
        release = self.release()
        api = self.root / "synthetic_holder_api.py"
        api.write_text("# never imported or executed\n")
        manifest = formal.read(release / "release.json")
        manifest["runtime"].update(holder_api=str(api), native_python=sys.executable)
        formal.write(release / "release.json", manifest)
        receipt = smoke_fixture(release, self.root / "smoke")
        holder = FakeHolder()
        holder.STATE = self.root / "holder_state"
        holder.STATE.mkdir()
        # Shared synthetic UUID across smoke_fixture and the existing FakeHolder.
        import optimus_gemma_smoke_test as smoke_tests
        rd = self.root / "formal"
        def preflight(command, **kwargs):
            self.assertEqual(command[command.index("--batch-size") + 1], "16")
            report = Path(command[command.index("--report") + 1])
            formal.write(report, dict(
                deployment_ok=True, gpu_smoke_ready=True, blockers=[], batch_size=16,
                holder_api_sha256=deploy.sha(api),
                release_sha256=deploy.sha(release / "release.json")))
            return SimpleNamespace(returncode=0)
        def launch(command, **kwargs):
            self.assertEqual(command[command.index("--mode") + 1], "formal")
            self.assertEqual(command[command.index("--smoke-receipt") + 1], str(receipt.resolve()))
            bound = formal.binding(release, 16, "formal")
            formal.execute_formal(SyntheticCLI(rd, 16), [], rd, bound, (SyntheticOOM,))
            formal.write(rd / "device.json", dict(
                expected_uuid=UUID, actual_uuid=UUID, physical_index=0))
            return SimpleNamespace(pid=999, poll=lambda: 0, returncode=0)
        previous = {sig: signal.getsignal(sig)
                    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        self.addCleanup(lambda: [signal.signal(sig, old) for sig, old in previous.items()])
        spec = SimpleNamespace(loader=SimpleNamespace(exec_module=lambda _: None))
        args = ["--release", str(release), "--run-dir", str(rd), "--mode", "formal",
                "--batch-size", "16", "--smoke-receipt", str(receipt),
                "--gpu", "0", "--expected-uuid", UUID, "--execute"]
        with patch.object(smoke_tests, "UUID", UUID), \
                patch.object(guard.subprocess, "run", side_effect=preflight), \
                patch.object(guard.subprocess, "Popen", side_effect=launch), \
                patch.object(guard.importlib.util, "spec_from_file_location", return_value=spec), \
                patch.object(guard.importlib.util, "module_from_spec", return_value=holder), \
                patch.object(guard, "enable_subreaper"), \
                patch.object(guard, "process_info", return_value=dict(start=1)), \
                patch.object(guard, "owned_children", return_value={}), \
                patch.object(guard, "stop_child"), \
                patch.object(guard.time, "sleep"), \
                patch.dict(os.environ):
            self.assertEqual(guard.main(args), 0)
            with self.assertRaises(FileExistsError):
                guard.main(args)
        self.assertEqual(formal.read(rd / "formal-guard-receipt.json")["status"], "complete")
        self.assertTrue(matrix.verify_guard(rd, release, 16, 0, UUID)["formal_result"])
        self.assertEqual(holder.calls, [("stop", 0), ("start", 0, 16, .5, 4096)])

    def test_success_six_sizes_real_phase_receipts_and_no_probe(self):
        for bs in formal.BATCH_SIZES:
            with self.subTest(bs=bs):
                rd = self.root / f"bs{bs}"
                rd.mkdir()
                cli = SyntheticCLI(rd, bs)
                original = cli.run_phase
                bound = dict(release_sha256="synthetic", mode="formal", batch_size=bs)
                result = formal.execute_formal(cli, [], rd, bound, (SyntheticOOM,))
                self.assertEqual(result["status"], "complete")
                self.assertEqual(cli.calls, ["warmup", "measurement"])
                self.assertEqual(cli.run_phase, original)
                self.assertTrue(formal.validate_outcome(rd, bound)["formal_result"])
                self.assertFalse((rd / "packed-observation.json").exists())
                with self.assertRaisesRegex(ValueError, "fresh run directory"):
                    formal.execute_formal(cli, [], rd, bound, (SyntheticOOM,))

    def test_typed_oom_only_in_actually_attempted_phase(self):
        for stage in ("setup", "warmup", "measurement"):
            for exception in (SyntheticOOM("actual typed exception"),
                              RuntimeError("CUDA out of memory (misleading text)")):
                with self.subTest(stage=stage, error=type(exception).__name__):
                    rd = self.root / f"{stage}-{type(exception).__name__}"
                    rd.mkdir()
                    cli = SyntheticCLI(rd, failure=exception, stage=stage)
                    bound = dict(release_sha256="synthetic", mode="formal", batch_size=2)
                    with self.assertRaises(type(exception)):
                        formal.execute_formal(cli, [], rd, bound, (SyntheticOOM,))
                    outcome = formal.read(rd / "formal-outcome.json")
                    self.assertEqual(outcome["stage"], stage)
                    self.assertEqual(outcome["oom_witnessed"], isinstance(exception, SyntheticOOM))
                    self.assertFalse(outcome["formal_result"])
                    warm = formal.read(rd / "warmup-receipt.json")["status"]
                    measure = formal.read(rd / "measurement-receipt.json")["status"]
                    status = "oom" if isinstance(exception, SyntheticOOM) else "error"
                    self.assertEqual((warm, measure), {
                        "setup": ("not_started", "not_started"),
                        "warmup": (status, "not_started"),
                        "measurement": ("returned", status),
                    }[stage])

    def test_nonzero_return_and_timeout_are_not_oom(self):
        import subprocess
        for exit_code, failure in ((3, None), (0, subprocess.TimeoutExpired("synthetic", 1))):
            rd = self.root / str(exit_code)
            rd.mkdir()
            cli = SyntheticCLI(rd, exit_code=exit_code, failure=failure,
                               stage="warmup" if failure else None)
            with self.assertRaises(Exception):
                formal.execute_formal(cli, [], rd, dict(
                    release_sha256="synthetic", mode="formal", batch_size=2), (SyntheticOOM,))
            self.assertEqual(formal.read(rd / "formal-outcome.json")["status"], "error")

    def test_device_initialization_oom_is_recorded_before_cli(self):
        cli = SyntheticCLI(self.root)
        def prepare():
            raise SyntheticOOM("synthetic device init")
        with self.assertRaises(SyntheticOOM):
            formal.execute_formal(cli, [], self.root, dict(
                release_sha256="synthetic", mode="formal", batch_size=2),
                (SyntheticOOM,), prepare=prepare)
        self.assertEqual(cli.calls, [])
        outcome = formal.read(self.root / "formal-outcome.json")
        self.assertEqual(outcome["stage"], "device_initialization")
        self.assertTrue(outcome["oom_witnessed"])
        self.assertEqual(formal.read(self.root / "warmup-receipt.json")["status"], "not_started")

    def test_guard_termination_keeps_raw_phase_and_never_infers_oom(self):
        bound = dict(release_sha256="synthetic", mode="formal", batch_size=2)
        original = dict(**bound, phase="warmup", status="started", observed_start_ns=100)
        formal.write(self.root / "warmup-receipt.json", original)
        formal.write(self.root / "formal-outcome.json", dict(**bound, status="started"))
        for error_type, restoration_required, expected in (
                ("TimeoutExpired", False, "timeout"),
                ("InterruptedError", False, "interrupted"),
                ("RuntimeError", True, "recovery_required")):
            journal = dict(error_type=error_type, ok=False,
                           restoration_required=restoration_required,
                           holder_restored=not restoration_required, gpu_started=True)
            terminal = formal.finalize_guard(self.root, bound, journal)
            self.assertEqual(terminal["status"], expected)
            self.assertFalse(terminal["formal_result"])
            self.assertEqual(terminal["phases"]["warmup"]["terminal_status"], "interrupted")
            self.assertEqual(terminal["phases"]["measurement"]["terminal_status"], "not_observed")
            self.assertNotIn("oom_witnessed", terminal)
            self.assertEqual(formal.read(self.root / "warmup-receipt.json"), original)
        self.assertNotIn("ended_ns", original)

    def test_incomplete_warmup_prevents_measurement(self):
        cli = SyntheticCLI(self.root)
        original = cli.run_phase
        def incomplete(*args, **kwargs):
            snap = original(*args, **kwargs)
            snap["finished"] = []
            return snap
        cli.run_phase = incomplete
        with self.assertRaisesRegex(ValueError, "completion"):
            formal.execute_formal(cli, [], self.root, dict(
                release_sha256="synthetic", mode="formal", batch_size=2), (SyntheticOOM,))
        self.assertEqual(cli.calls, ["warmup"])
        self.assertEqual(formal.read(self.root / "measurement-receipt.json")["status"], "not_started")

    def test_bootstrap_formal_calls_run_cli_without_observer(self):
        cli = SyntheticCLI(self.root, 16)
        args_seen = []
        original = cli.main
        def main(args):
            args_seen.extend(args)
            return original(args)
        cli.main = main
        props = SimpleNamespace(uuid=UUID, name="synthetic")
        torch = SimpleNamespace(cuda=SimpleNamespace(
            device_count=lambda: 1, get_device_properties=lambda _: props,
            OutOfMemoryError=SyntheticOOM))
        modules = dict(optimus_lmdeploy_cli=cli, optimus_gemma_model_bridge=SimpleNamespace(),
                       torch=torch)
        runtime = dict(checkpoint="/checkpoint", corpus="/corpus", native_root="/native")
        with tempfile.TemporaryFile() as lease, \
                patch.dict(sys.modules, modules), \
                patch.dict(os.environ, CUDA_VISIBLE_DEVICES=UUID, OPTIMUS_SMOKE_PHYSICAL_GPU="0"), \
                patch.object(boot, "check", return_value=dict(
                    gpu_smoke_ready=True, calibration_data_directory="/calibration")) as check, \
                patch.object(boot, "read_release", return_value=dict(runtime=runtime)), \
                patch.object(formal, "verify_smoke", return_value=dict(verified=True)), \
                patch.object(formal, "binding", return_value=dict(
                    release_sha256="synthetic", mode="formal", batch_size=16)), \
                patch.object(boot, "observe_packed", side_effect=AssertionError("probe forbidden")):
            boot.smoke("/release", self.root, UUID, lease.fileno(), mode="formal",
                       batch_size=16, smoke_receipt="/synthetic/smoke-receipt.json")
            check.assert_called_once_with("/release", 16)
        self.assertEqual(args_seen[args_seen.index("--mode") + 1], "run")
        self.assertEqual(args_seen[args_seen.index("--batch-size") + 1], "16")
        self.assertNotIn("--smoke-requests", args_seen)
        self.assertFalse((self.root / "packed-observation.json").exists())

    def test_matrix_plan_six_batches_is_read_only_and_failure_stops(self):
        release = self.release()
        receipt = smoke_fixture(release, self.root / "smoke")
        args = ["--release", str(release), "--smoke-receipt", str(receipt),
                "--run-root", str(self.root / "matrix"), "--gpu", "0", "--expected-uuid", UUID]
        with patch.object(matrix, "run_guard") as run:
            self.assertEqual(matrix.main(args), 0)
            run.assert_not_called()
        self.assertFalse((self.root / "matrix").exists())
        with patch.object(matrix, "run_guard", side_effect=[
                (0, False), (1, False)]) as run, \
                patch.object(matrix, "verify_guard", return_value=dict(synthetic_test_only=True)):
            self.assertEqual(matrix.main(args + ["--execute"]), 1)
            self.assertEqual(run.call_count, 2)
            for call, bs in zip(run.call_args_list, (2, 4)):
                command = call.args[0]
                self.assertEqual(command[command.index("--batch-size") + 1], str(bs))
                self.assertEqual(command[command.index("--mode") + 1], "formal")
                self.assertIn("--smoke-receipt", command)
        journal = formal.read(self.root / "matrix/matrix.json")
        self.assertEqual([v["batch_size"] for v in journal["attempts"]], [2, 4])
        self.assertFalse(any("oom" in v for v in journal["attempts"]))
        with self.assertRaises(SystemExit):
            matrix.main(args)

    def test_matrix_signal_waits_for_guard_recovery_and_restores_handlers(self):
        import signal
        handlers, sent = {}, []
        child = SimpleNamespace(poll=lambda: None, send_signal=sent.append)
        def wait():
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            handlers[signal.SIGINT](signal.SIGINT, None)
            sent.append("guard recovery completed")
            return 1
        child.wait = wait
        def install(sig, callback):
            handlers[sig] = callback
            return f"old-{sig}"
        with patch.object(matrix.signal, "signal", side_effect=install), \
                patch.object(matrix.subprocess, "Popen", return_value=child) as popen:
            self.assertEqual(matrix.run_guard(["synthetic"]), (1, True))
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
        self.assertEqual(sent, [signal.SIGTERM, "guard recovery completed"])
        self.assertEqual(handlers[signal.SIGTERM], f"old-{signal.SIGTERM}")

    def test_matrix_zero_exit_requires_guard_and_actual_phase_receipts(self):
        with self.assertRaises(FileNotFoundError):
            matrix.verify_guard(self.root, "/no-release", 2, 0, UUID)

    def test_matrix_real_cpu_sigint_waits_for_slow_guard_restoration(self):
        import signal
        import subprocess
        import time
        ready, restored = self.root / "ready", self.root / "restored"
        unprotected = self.root / "entering_recovery"
        fake_guard = self.root / "fake_guard.py"
        fake_guard.write_text(
            "import signal,time,sys\nfrom pathlib import Path\n"
            "def interrupted(*_): raise InterruptedError('CPU synthetic cancellation')\n"
            "signal.signal(signal.SIGINT,interrupted)\n"
            f"Path({str(ready)!r}).write_text('ready')\n"
            "try:\n"
            "    deadline=time.monotonic()+5\n"
            "    while time.monotonic()<deadline: time.sleep(.1)\n"
            "finally:\n"
            f"    Path({str(unprotected)!r}).write_text('before signal protection')\n"
            "    time.sleep(.4)\n"
            "    signal.signal(signal.SIGINT,signal.SIG_IGN)\n"
            "    time.sleep(.2)\n"
            f"    Path({str(restored)!r}).write_text('CPU synthetic recovery complete')\n")
        driver = (
            "import sys\nimport optimus_gemma_formal_matrix as m\n"
            f"rc,cancelled=m.run_guard([sys.executable,'-B',{str(fake_guard)!r}])\n"
            "assert rc==1 and cancelled\n")
        env = dict(os.environ, PYTHONPATH=str(HERE), CUDA_VISIBLE_DEVICES="")
        proc = subprocess.Popen([sys.executable, "-B", "-c", driver],
                                env=env, start_new_session=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            deadline = time.monotonic() + 10
            while not ready.exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    self.fail("synthetic guard did not become ready")
                time.sleep(.01)
            os.killpg(proc.pid, signal.SIGINT)
            while not unprotected.exists():
                if proc.poll() is not None or time.monotonic() > deadline:
                    self.fail("synthetic guard did not enter recovery")
                time.sleep(.01)
            # Repeated terminal cancellation during the vulnerable unwind
            # window must not deliver a second raising signal to the guard.
            os.killpg(proc.pid, signal.SIGINT)
            stdout, stderr = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 0, (stdout, stderr))
            self.assertTrue(restored.exists(), "matrix must wait for slow guard recovery")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)

    def test_changed_result_or_probe_rejected(self):
        bound = dict(release_sha256="synthetic", mode="formal", batch_size=2)
        formal.execute_formal(SyntheticCLI(self.root), [], self.root, bound, (SyntheticOOM,))
        payload = formal.read(self.root / "result.json")
        changed = copy.deepcopy(payload)
        changed["measurement"]["window"]["ended_ns"] += 1
        formal.write(self.root / "result.json", changed)
        with self.assertRaisesRegex(ValueError, "differs"):
            formal.validate_outcome(self.root, bound)
        formal.write(self.root / "result.json", payload)
        formal.write(self.root / "packed-observation.json", {})
        with self.assertRaisesRegex(ValueError, "probe evidence forbidden"):
            formal.validate_outcome(self.root, bound)


if __name__ == "__main__":
    unittest.main()
