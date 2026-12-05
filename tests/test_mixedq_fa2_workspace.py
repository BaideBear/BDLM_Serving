import sys
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_backends import DecoderFA2Workspace


def test_workspace_does_not_share_or_replay_a_stale_plan(monkeypatch):
    workspace = DecoderFA2Workspace.__new__(DecoderFA2Workspace)
    stream = SimpleNamespace(device="cuda:0")
    workspace.stream, workspace.wrapper = stream, object()
    workspace.generation, workspace.claimed = 0, False
    cuda = SimpleNamespace(current_stream=lambda _: stream, is_current_stream_capturing=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    with workspace.wave():
        wrapper, first = workspace.claim()
        assert wrapper is workspace.wrapper
        workspace.check(first)
        with pytest.raises(RuntimeError, match="one FA2 plan"):
            workspace.claim()
        with pytest.raises(RuntimeError, match="exclusive eager stream"), workspace.wave():
            pass
    with pytest.raises(RuntimeError, match="expired"):
        workspace.check(first)
    with workspace.wave():
        assert workspace.claim() == (wrapper, first + 1)
        with pytest.raises(RuntimeError, match="expired"):
            workspace.check(first)
    with pytest.raises(RuntimeError, match="did not receive"), workspace.wave():
        pass
    cuda.is_current_stream_capturing = lambda: True
    with pytest.raises(RuntimeError, match="exclusive eager stream"), workspace.wave():
        pass
