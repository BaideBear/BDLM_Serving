"""Scope pinned, packed prompt metadata to standalone prefill in an online evaluation."""

from contextlib import contextmanager


POLICY = "slo-pd-pinned-prefill"


class PromptMetadataUpload:
    """Reuse the driver's packed ForwardBatch path without changing attention or logits."""

    def __init__(self, *, wrap_driver):
        from bdlm_serving.runtime import mixedq_request_srt as runtime

        self.runtime = runtime
        self.wrap_driver = wrap_driver
        self.jobs = None
        self.calls = self.changed = self.rows = 0

    @contextmanager
    def group(self, jobs):
        if self.jobs is not None:
            raise RuntimeError("standalone prefill groups must not nest")
        self.jobs = jobs
        try:
            yield
        finally:
            self.jobs = None

    @contextmanager
    def scope(self, enabled):
        self.calls = self.changed = self.rows = 0
        runtime = self.runtime
        driver = runtime._Driver
        original_batch = runtime._forward_batch
        original_pay = driver.pay_prompt_jobs

        def make_batch(runner, jobs, **options):
            if jobs is self.jobs:
                if options.get("layout") is not None:
                    raise RuntimeError("prompt metadata scope reached a decoder layout")
                self.calls += 1
                self.rows += sum(len(rows) for _, rows, _, _ in jobs)
                if enabled and not options.get("pinned_uploads"):
                    self.changed += 1
                    options.update(batch_uploads=True, async_uploads=True, pinned_uploads=True)
            return original_batch(runner, jobs, **options)

        def pay(owner, jobs, **options):
            with self.group(jobs):
                return original_pay(owner, jobs, **options)

        runtime._forward_batch = make_batch
        if self.wrap_driver:
            driver.pay_prompt_jobs = pay
        try:
            yield
        finally:
            runtime._forward_batch = original_batch
            if self.wrap_driver:
                driver.pay_prompt_jobs = original_pay

    def receipt(self, enabled, proof):
        if self.calls <= 0 or self.rows <= 0 or self.changed != (self.calls if enabled else 0):
            raise RuntimeError("packed prompt metadata did not match the selected serving path")
        return {**proof, "enabled": enabled, "prompt_batches": self.calls,
                "prompt_rows": self.rows, "pinned_uploads": self.changed}


def prove_llada(upload, replay):
    proofs, counts = [], []
    for enabled in (False, True):
        with upload.scope(enabled):
            rounds, result = replay()
        receipt = upload.receipt(enabled, {})
        counts.append((receipt["prompt_batches"], receipt["prompt_rows"]))
        output = result.get("output_per_request", result.get("gap_output_per_request"))
        if len(output or {}) != 8 or not result["allocator_restored"]:
            raise RuntimeError("LLaDA packed prompt static replay did not finish the same fixture")
        path = tuple(tuple(row[k] for k in ("actual_Q", "M2T", "prefill_F", "prefill_Q", "committed"))
                     for row in rounds)
        proofs.append((output, result["stop_reasons"], path))
    if proofs[0] != proofs[1] or counts[0] != counts[1] or not proofs[0][2]:
        raise RuntimeError("LLaDA packed prompt metadata changed output or per-wave work")
    return {"requests": 8, "same_output_and_work": True, "static_prompt_batches": counts[1][0],
            "static_prompt_rows": counts[1][1]}
