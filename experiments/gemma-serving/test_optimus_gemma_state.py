import pytest
import torch

from optimus_gemma_state import (
    BLOCK_LENGTH,
    EngineSpan,
    LifecycleContractError,
    OptimusGemmaLifecycle,
)


class NativeOutput:
    def __init__(self, *, logits=None, past_key_values=None, encoder_past_key_values=None):
        self.logits = logits
        self.past_key_values = past_key_values
        self.encoder_past_key_values = encoder_past_key_values



def engine_span(rid: str, positions: list[int]) -> EngineSpan:
    return EngineSpan(rid=rid, positions=positions, source="engine.test")


def test_prefill_uses_native_rid_positions_and_encoder_kv_without_inference():
    lifecycle = OptimusGemmaLifecycle()
    positions = [0, 1, 2, 3, 4]
    tokens = [11, 12, 13, 14, 15]
    encoder_kv = {"native": "prompt-kv"}
    output = NativeOutput(encoder_past_key_values=encoder_kv)

    receipt = lifecycle.prefill(
        "engine-rid-1",
        token_ids=tokens,
        engine_positions=EngineSpan(
            rid="engine-rid-1", positions=positions, source="engine.test"
        ),
        model_output=output,
    )

    assert receipt.rid == "engine-rid-1"
    assert receipt.prompt_positions == tuple(positions)
    assert receipt.prompt_token_count == 5
    assert receipt.encoder_kv_handle is encoder_kv
    assert lifecycle.encoder_kv_handle("engine-rid-1") is encoder_kv


def test_request_scoped_self_conditioning_is_raw_for_visited_and_zero_for_fresh():
    lifecycle = OptimusGemmaLifecycle()
    lifecycle.prefill(
        "rid-a",
        token_ids=[1, 2],
        engine_positions=engine_span("rid-a", [0, 1]),
        model_output=NativeOutput(encoder_past_key_values=("prompt-kv",)),
    )
    lifecycle.prefill(
        "rid-b",
        token_ids=[3, 4],
        engine_positions=engine_span("rid-b", [100, 101]),
        model_output=NativeOutput(encoder_past_key_values=("prompt-kv-b",)),
    )

    first_positions = [10, 11]
    first_logits = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    lifecycle.observe_decoder(
        "rid-a",
        engine_positions=engine_span("rid-a", first_positions),
        logits=first_logits,
    )

    inputs_a = lifecycle.self_conditioning_inputs(
        "rid-a", engine_positions=engine_span("rid-a", [11, 12, 10])
    )
    assert inputs_a.visited == (True, False, True)
    assert inputs_a.has_visited
    assert inputs_a.logits.shape == (1, 3, 2)
    assert inputs_a.logits.dtype == first_logits.dtype
    assert inputs_a.logits[0, 0].tolist() == [3.0, 4.0]
    assert inputs_a.logits[0, 1].tolist() == [0.0, 0.0]
    assert inputs_a.logits[0, 2].tolist() == [1.0, 2.0]
    assert torch.equal(inputs_a.raw_previous_logits[0], first_logits[1])
    assert inputs_a.raw_previous_logits[1] is None

    fresh_b = lifecycle.self_conditioning_inputs("rid-b", engine_positions=engine_span("rid-b", [200, 201]))
    assert fresh_b.logits is None
    assert fresh_b.visited == (False, False)
    assert fresh_b.raw_previous_logits == (None, None)


def test_decoder_observation_requires_engine_positions_matching_logits():
    lifecycle = OptimusGemmaLifecycle()
    lifecycle.prefill(
        "rid", token_ids=[1], engine_positions=engine_span("rid", [0]),
        model_output=NativeOutput(encoder_past_key_values=("kv",)),
    )
    with pytest.raises(LifecycleContractError, match="prompt prefill has not been recorded"):
        lifecycle.observe_decoder(
            "other", engine_positions=engine_span("other", [16]), logits=torch.zeros(1, 8)
        )
    with pytest.raises(LifecycleContractError, match="native rid mismatch"):
        lifecycle.observe_decoder(
            "different",
            engine_positions=EngineSpan(rid="rid", positions=[1], source="engine.test"),
            logits=torch.zeros(1, 8),
        )
    with pytest.raises(LifecycleContractError, match="logits must be"):
        lifecycle.observe_decoder(
            "rid", engine_positions=engine_span("rid", [16, 17]), logits=torch.zeros(1, 8)
        )


def test_block_commit_records_engine_encoder_kv_and_blocks_reuse():
    lifecycle = OptimusGemmaLifecycle(block_length=8)
    lifecycle.prefill(
        "rid",
        token_ids=list(range(8)),
        engine_positions=engine_span("rid", list(range(8))),
        model_output=NativeOutput(encoder_past_key_values=("prompt-kv",)),
    )
    commit_positions = list(range(8))
    tokens = [100 + index for index in range(8)]
    encoder_kv = {"native": "committed-encoder-kv"}
    receipt = lifecycle.commit_block(
        "rid",
        engine_positions=engine_span("rid", commit_positions),
        encoder_token_ids=tokens,
        model_output=NativeOutput(encoder_past_key_values=encoder_kv),
    )

    assert BLOCK_LENGTH == 256
    assert receipt.block_index == 0
    assert receipt.engine_positions == tuple(commit_positions)
    assert receipt.encoder_token_ids == tuple(tokens)
    assert receipt.encoder_kv_handle is encoder_kv
    assert lifecycle.encoder_kv_handle("rid") is encoder_kv
    assert lifecycle.committed_block_count("rid") == 1
    assert lifecycle.committed_positions("rid") == tuple(range(8))

    with pytest.raises(LifecycleContractError, match="repeats native positions"):
        lifecycle.commit_block(
            "rid",
            engine_positions=engine_span("rid", commit_positions),
            encoder_token_ids=tokens,
            model_output=NativeOutput(encoder_past_key_values=("again",)),
        )


def test_commit_rejects_wrong_width_tokens_or_rid():
    lifecycle = OptimusGemmaLifecycle()
    lifecycle.prefill(
        "rid", token_ids=[1], engine_positions=engine_span("rid", [0]),
        model_output=NativeOutput(encoder_past_key_values=("kv",)),
    )
    with pytest.raises(LifecycleContractError, match="commits exactly 256"):
        lifecycle.commit_block(
            "rid",
            engine_positions=engine_span("rid", [1, 2]),
            encoder_token_ids=[3, 4],
            model_output=NativeOutput(encoder_past_key_values=("kv",)),
        )
    with pytest.raises(LifecycleContractError, match="token count"):
        lifecycle.commit_block(
            "rid",
            engine_positions=engine_span("rid", list(range(256))),
            encoder_token_ids=[1],
            model_output=NativeOutput(encoder_past_key_values=("kv",)),
        )
    with pytest.raises(LifecycleContractError, match="prompt prefill has not been recorded"):
        lifecycle.commit_block(
            "different",
            engine_positions=engine_span("different", list(range(256))),
            encoder_token_ids=list(range(256)),
            model_output=NativeOutput(encoder_past_key_values=("kv",)),
        )
    with pytest.raises(LifecycleContractError, match="native rid mismatch"):
        lifecycle.commit_block(
            "rid",
            engine_positions=EngineSpan(
                rid="different", positions=list(range(256)), source="engine.test"
            ),
            encoder_token_ids=list(range(256)),
            model_output=NativeOutput(encoder_past_key_values=("kv",)),
        )


def test_missing_prompt_or_outputs_are_contract_errors():
    lifecycle = OptimusGemmaLifecycle()
    with pytest.raises(LifecycleContractError, match="prompt prefill"):
        lifecycle.self_conditioning_inputs("missing", engine_positions=engine_span("missing", [0]))
    lifecycle.prefill(
        "rid", token_ids=[1], engine_positions=engine_span("rid", [0]),
        model_output=NativeOutput(encoder_past_key_values=("kv",)),
    )
    with pytest.raises(LifecycleContractError, match="no logits"):
        lifecycle.observe_decoder(
            "rid", engine_positions=engine_span("rid", [1]), model_output=NativeOutput()
        )
    with pytest.raises(LifecycleContractError, match="native rid mismatch"):
        lifecycle.commit_block(
            "rid",
            engine_positions=engine_span("different", list(range(256))),
            encoder_token_ids=list(range(256)),
            model_output=NativeOutput(encoder_past_key_values=("kv",)),
        )
    with pytest.raises(LifecycleContractError, match="encoder/past KV"):
        lifecycle.commit_block(
            "rid",
            engine_positions=engine_span("rid", list(range(256))),
            encoder_token_ids=list(range(256)),
            model_output=NativeOutput(),
        )


def test_engine_positions_are_not_inferred_from_block_width():
    lifecycle = OptimusGemmaLifecycle()
    lifecycle.prefill(
        "rid", token_ids=[1], engine_positions=engine_span("rid", [7]),
        model_output=NativeOutput(encoder_past_key_values=("kv",)),
    )
    with pytest.raises(LifecycleContractError, match="positions must be an EngineSpan"):
        lifecycle.observe_decoder(
            "rid", engine_positions=[0, 1, 2, 3], logits=torch.zeros(4, 4)
        )
