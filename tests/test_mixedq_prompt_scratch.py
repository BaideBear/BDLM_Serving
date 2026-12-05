import sys
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_prompt_scratch import PromptQKNormScratch


def test_scratch_scope_falls_back_and_restores_on_failure(monkeypatch):
    class Module:
        def forward(self):
            return "original"

    norm = Module()
    scratch = PromptQKNormScratch.__new__(PromptQKNormScratch)
    scratch.max_rows = 512
    scratch.stream = SimpleNamespace(device="cuda")
    scratch.eligible_groups = 0
    scratch.entries = [(norm, lambda: "scratch")]
    cuda = SimpleNamespace(current_stream=lambda _: scratch.stream, is_current_stream_capturing=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    good = SimpleNamespace(bdlm_prefill_kv_only=True, extend_num_tokens=169)
    assert scratch.run(lambda _: norm.forward(), good) == "scratch"
    assert norm.forward() == "original"
    assert scratch.run(lambda _: norm.forward(),
                       SimpleNamespace(bdlm_prefill_kv_only=True, extend_num_tokens=513)) == "original"
    assert scratch.run(lambda _: norm.forward(), SimpleNamespace(extend_num_tokens=169)) == "original"

    def fail(_):
        assert norm.forward() == "scratch"
        raise ValueError("injected failure")

    with pytest.raises(ValueError, match="injected failure"):
        scratch.run(fail, good)
    assert "forward" not in norm.__dict__
    assert scratch.eligible_groups == 2
    cuda.current_stream = lambda _: None
    with pytest.raises(RuntimeError, match="owning stream"):
        scratch.run(lambda _: None, good)
