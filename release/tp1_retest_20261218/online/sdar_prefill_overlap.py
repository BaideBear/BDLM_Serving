"""Defer a prompt-only finite-logit check until the next GPU forward."""

from inspect import getsource
from textwrap import dedent
from types import MethodType


class DeferredPrefillCheck:
    """Keep the GPU stream and its checks, overlapping the final prompt with host planning."""

    def __init__(self, driver):
        self.driver = driver
        self.enabled = False
        self.deferred = 0
        original = driver.forward.__func__
        source = dedent(getsource(original))
        substitutions = [
            ("selected is not None or prompt_jobs or not self.prefill_kv_only",
             "selected is not None or prompt_jobs"),
            ('raise ValueError("deferred prompt validation requires unprofiled KV-only prefill")',
             'raise ValueError("deferred prompt validation requires unprofiled standalone prefill")'),
            ("        elif not finite_flag.item():",
             "        elif prompt_last_logits and defer_prompt_check:\n"
             "            self.pending_prompt_check = finite_flag\n"
             "        elif not finite_flag.item():"),
        ]
        for old, new in substitutions:
            if source.count(old) != 1:
                raise RuntimeError(f"unsupported prompt check in {original.__module__}: {old!r}")
            source = source.replace(old, new)
        namespace = {}
        exec(compile(source, "<online-sdar-prefill-overlap>", "exec"), original.__globals__, namespace)
        driver.forward = MethodType(namespace[original.__name__], driver)

    def pay(self, original, jobs, **kwargs):
        if self.enabled:
            kwargs["defer_prompt_check"] = True
        result = original(jobs, **kwargs)
        if self.enabled:
            if self.driver.pending_prompt_check is None:
                raise RuntimeError("prompt forward did not leave a check for the next launch")
            self.deferred += 1
        return result
