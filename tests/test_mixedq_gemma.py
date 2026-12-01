import copy
import dataclasses

import pytest

from bdlm_serving.runtime.mixedq_gemma import (
    GEMMA_BLOCK,
    GEMMA_MODEL_ID,
    GEMMA_TIERS,
    GemmaExecutionBlocked,
    GemmaReceipt,
    GemmaRequestReceipt,
    MissingDirtyWrites,
    UnsupportedGemmaArchitecture,
    UnsupportedGemmaSemantics,
    build_plan,
    classify_q,
    known_architecture,
    known_config,
    mixedq_field_compatibility,
    preflight_config,
    q_tier_label,
    q_tiers,
    validate_receipt,
)
from bdlm_serving.runtime.mixedq_plan import (
    CrossRequestAlias,
    IllegalQLegality,
    MalformedReceipt,
    MixedQReceipt,
    PlanLimitExceeded,
    QLegality,
    ResidentSlot,
    TailState,
    WriteSlot,
)


# Copied from the read-only n164 checkpoint config at
# /data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195/config.json
# (SHA-256 13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506).
# The test deliberately parses a literal dict, not a checkpoint or GPU.
REAL_CONFIG = {
    "architectures": ["DiffusionGemmaForBlockDiffusion"],
    "boi_token_id": 255999,
    "canvas_length": 256,
    "dtype": "bfloat16",
    "eoi_token_id": 258882,
    "eos_token_id": [1, 106],
    "image_token_id": 258880,
    "initializer_range": 0.02,
    "model_type": "diffusion_gemma",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "dtype": "bfloat16",
        "eos_token_id": 1,
        "final_logit_softcapping": 30.0,
        "global_head_dim": 512,
        "head_dim": 256,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 2816,
        "initializer_range": 0.02,
        "intermediate_size": 2112,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "max_position_embeddings": 262144,
        "model_type": "diffusion_gemma_text",
        "moe_intermediate_size": 704,
        "num_attention_heads": 16,
        "num_experts": 128,
        "num_global_key_value_heads": 2,
        "num_hidden_layers": 30,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
                "rope_type": "default",
            },
        },
        "sliding_window": 1024,
        "tie_word_embeddings": True,
        "top_k_experts": 8,
        "use_bidirectional_attention": "vision",
        "vocab_size": 262144,
    },
    "tie_word_embeddings": True,
    "transformers_version": "5.8.0.dev0",
    "vision_config": {
        "model_type": "gemma4_vision",
        "num_hidden_layers": 27,
    },
}


def _request(
    request_id="r0",
    requested_q=32,
    selected=None,
    *,
    block_start=1500,
    prefix_len=None,
    kv_epoch=1,
    tail_state=TailState.CLOSED,
    tail_end=None,
    allow_dirty_reads=False,
    writes=None,
    resident=None,
    dense_writes=False,
    writes_omit=(),
    stale=(),
    dirty=(),
    canvas_resident=(),
    canvas_stale=(),
    write_slot_base=100000,
    canvas_slot_base=200000,
    model_id=GEMMA_MODEL_ID,
):
    prefix_len = block_start if prefix_len is None else prefix_len
    tail_state = TailState.coerce(tail_state)
    head_end = block_start + GEMMA_BLOCK
    if tail_state is TailState.OPEN:
        tail_end = head_end + GEMMA_BLOCK if tail_end is None else tail_end
    else:
        tail_end = None
    canvas_end = tail_end if tail_state is TailState.OPEN else head_end
    if selected is None:
        selected = range(block_start, block_start + requested_q)
    selected = tuple(selected)
    if writes is None:
        written = (
            range(block_start, canvas_end) if dense_writes else selected
        )
        writes = tuple(
            WriteSlot(p, write_slot_base + p)
            for p in written
            if p not in writes_omit
        )
    if resident is None:
        rows = [
            ResidentSlot(
                p,
                p,
                kv_epoch - 1 if p in stale else kv_epoch,
                read_only=True,
            )
            for p in range(prefix_len)
        ]
        rows.extend(
            ResidentSlot(
                p,
                canvas_slot_base + p,
                kv_epoch - 1 if p in canvas_stale else kv_epoch,
                dirty=p in dirty,
                read_only=False,
            )
            for p in canvas_resident
        )
        resident = tuple(rows)
    return GemmaRequestReceipt(
        request_id=request_id,
        requested_q=requested_q,
        query_positions=selected,
        block_start=block_start,
        head_end=head_end,
        prefix_end=block_start,
        kv_epoch=kv_epoch,
        writes=writes,
        resident=resident,
        tail_state=tail_state,
        tail_end=tail_end,
        allow_dirty_reads=allow_dirty_reads,
        model_id=model_id,
    )


def _receipt(*requests, **kwargs):
    return GemmaReceipt(requests=tuple(requests), **kwargs)


def test_actual_checkpoint_config_passes_host_contract_but_not_execution():
    preflight = preflight_config(REAL_CONFIG)
    assert preflight.host_contract_ok
    assert not preflight.execution_ok
    codes = {issue.code for issue in preflight.runtime_issues}
    assert "sglang_registry_missing" in codes
    assert "sglang_encoder_decoder_unrecognized" in codes
    assert "sglang_triton_cross_attention" in codes
    assert "sglang_gemma3_single_geometry" in codes
    assert "decoder_bidirectional_canvas" in codes
    assert "decoder_does_not_update_cache" in codes
    assert preflight.require_host_contract().num_layers == 30
    with pytest.raises(GemmaExecutionBlocked):
        preflight.require_execution()


def test_known_architecture_per_layer_semantics():
    arch = known_architecture()
    assert arch.num_layers == 30
    assert arch.full_layer_indices == (5, 11, 17, 23, 29)
    assert arch.sliding_layer_indices == tuple(
        i for i in range(30) if i not in arch.full_layer_indices
    )

    sliding = arch.layers[0]
    assert (sliding.layer_type, sliding.head_dim, sliding.num_kv_heads) == (
        "sliding_attention", 256, 8
    )
    assert sliding.sliding_window == 1024
    assert (sliding.rope_type, sliding.rope_theta) == ("default", 10000.0)
    assert sliding.partial_rotary_factor == 1.0
    assert sliding.encoder_is_causal is True
    assert sliding.decoder_is_causal is False
    assert sliding.decoder_reads_encoder_kv is True
    assert sliding.decoder_updates_encoder_kv is False
    assert sliding.q_norm and sliding.k_norm and sliding.v_norm
    assert sliding.attention_scale == 1.0
    assert sliding.decoder_reads_all_live_canvas_kv is True
    assert sliding.canvas_visibility == "block_causal"
    assert sliding.same_block_bidirectional is True
    assert sliding.canvas_non_causal is True
    assert sliding.encoder_window_start(2000) == 976
    assert sliding.decoder_encoder_window_start(2000) == 977
    assert sliding.encoder_window_start(500) == 0
    assert sliding.decoder_encoder_window_start(500) == 0

    full = arch.layers[5]
    assert (full.layer_type, full.head_dim, full.num_kv_heads) == (
        "full_attention", 512, 2
    )
    assert full.sliding_window is None
    assert (full.rope_type, full.rope_theta, full.partial_rotary_factor) == (
        "proportional", 1000000.0, 0.25
    )
    assert full.encoder_window_start(2000) == 0
    assert full.decoder_encoder_window_start(2000) == 0

    with pytest.raises(UnsupportedGemmaArchitecture):
        dataclasses.replace(sliding, canvas_visibility="all_live")
    with pytest.raises(UnsupportedGemmaArchitecture):
        dataclasses.replace(sliding, same_block_bidirectional=False)


@pytest.mark.parametrize(
    "mutate, expected_code",
    [
        (
            lambda c: c["text_config"].__setitem__("global_head_dim", 256),
            "contract_global_head_dim",
        ),
        (
            lambda c: c["text_config"].__setitem__("use_bidirectional_attention", "all"),
            "contract_use_bidirectional_attention",
        ),
        (
            lambda c: c.__setitem__("canvas_length", 128),
            "contract_canvas_length",
        ),
        (
            lambda c: c.__setitem__("model_type", "gemma3"),
            "contract_model_type",
        ),
        (
            lambda c: c["text_config"].__setitem__("dtype", "float16"),
            "contract_dtype",
        ),
        (
            lambda c: c["text_config"].__setitem__("layer_types", ["full_attention"] * 30),
            "contract_layer_types",
        ),
        (
            lambda c: c["text_config"].__setitem__("attention_bias", True),
            "contract_attention_bias",
        ),
    ],
)
def test_preflight_rejects_architecture_drift(mutate, expected_code):
    config = copy.deepcopy(REAL_CONFIG)
    mutate(config)
    preflight = preflight_config(config)
    assert not preflight.host_contract_ok
    assert expected_code in {issue.code for issue in preflight.host_issues}


def test_preflight_rejects_inconsistent_or_missing_geometry():
    config = copy.deepcopy(REAL_CONFIG)
    config["text_config"]["num_hidden_layers"] = 29
    preflight = preflight_config(config)
    assert not preflight.host_contract_ok
    assert "architecture_parse" in {issue.code for issue in preflight.host_issues}

    config = copy.deepcopy(REAL_CONFIG)
    config["text_config"]["num_global_key_value_heads"] = None
    preflight = preflight_config(config)
    assert not preflight.host_contract_ok
    assert "architecture_parse" in {issue.code for issue in preflight.host_issues}

    config = copy.deepcopy(REAL_CONFIG)
    config["text_config"]["layer_types"][-1] = "sliding_attention"
    preflight = preflight_config(config)
    assert not preflight.host_contract_ok
    assert "architecture_parse" in {issue.code for issue in preflight.host_issues}


def test_b256_tiers_and_labels():
    assert GEMMA_BLOCK == 256
    assert GEMMA_TIERS == (32, 64, 128, 256, 512)
    assert q_tiers() == GEMMA_TIERS
    assert [q_tier_label(q) for q in GEMMA_TIERS] == [
        "B/8", "B/4", "B/2", "B", "2B"
    ]
    with pytest.raises(MalformedReceipt):
        q_tiers(32)
    with pytest.raises(MalformedReceipt):
        q_tier_label(100)


def test_validate_and_classify_b256_receipts():
    small = classify_q(_request("small", 32, range(1500, 1532)))
    assert (small.tier, small.legality, small.actual_q, small.underfilled) == (
        "B/8", QLegality.LEGAL, 32, 0
    )

    clipped = classify_q(_request("clipped", 256, range(1500, 1700)))
    assert (clipped.tier, clipped.legality, clipped.actual_q) == (
        "B", QLegality.LEGAL, 200
    )
    assert clipped.underfilled == 56

    tail_row = _request(
        "tail-row", 64, (1500, 1756), tail_state=TailState.OPEN
    )
    assert classify_q(tail_row).legality is QLegality.ILLEGAL

    two_b = classify_q(_request(
        "2b", 512, range(1500, 2012), tail_state=TailState.OPEN
    ))
    assert two_b.legality is QLegality.LEGAL
    assert "block-causal" in two_b.reason

    closed_2b = classify_q(_request("closed-2b", 512, range(1500, 1756)))
    assert closed_2b.legality is QLegality.ILLEGAL

    with pytest.raises(MalformedReceipt):
        classify_q(_request("bad-tier", 100, range(1500, 1600)))


def test_receipt_rejects_non_gemma_geometry_and_missing_kv():
    with pytest.raises(MalformedReceipt):
        GemmaReceipt(requests=(_request(),), block_size=32)

    request = _request()
    object.__setattr__(request, "head_end", request.block_start + 255)
    with pytest.raises(MalformedReceipt):
        validate_receipt(_receipt(request))

    request = _request()
    object.__setattr__(request, "prefix_end", request.block_start - 1)
    with pytest.raises(MalformedReceipt):
        validate_receipt(_receipt(request))

    missing_write = _request(writes_omit=(1500,))
    with pytest.raises(MalformedReceipt, match="selected Q row"):
        validate_receipt(_receipt(missing_write))

    persisted_canvas = _request(
        resident=(
            ResidentSlot(1500, 1500, 1, read_only=True),
        )
    )
    with pytest.raises(MalformedReceipt, match="Canvas-resident rows are writable"):
        validate_receipt(_receipt(persisted_canvas))

    with pytest.raises(MalformedReceipt, match="Duplicate request id"):
        validate_receipt(_receipt(_request("dup"), _request("dup", write_slot_base=200000)))

    with pytest.raises(MalformedReceipt, match="exceed requested_q"):
        validate_receipt(_receipt(_request("over", 32, range(1500, 1533))))

    with pytest.raises(MalformedReceipt, match="outside the observed canvas"):
        validate_receipt(_receipt(_request("outside", 32, (1500, 2100))))

    with pytest.raises(MalformedReceipt, match="sorted"):
        validate_receipt(_receipt(_request(
            "unsorted", 32, (1501, 1500, 1502)
        )))

    with pytest.raises(MalformedReceipt, match="Duplicate write slots"):
        validate_receipt(_receipt(_request(
            "dup-slot",
            writes=tuple(WriteSlot(p, 7) for p in range(1500, 1532)),
        )))

    with pytest.raises(MalformedReceipt, match="sparse"):
        validate_receipt(_receipt(_request(
            "unknown-write-set",
            writes=tuple(WriteSlot(p, 9000 + p) for p in range(1500, 1540)),
        )))

    dense = _request("dense", 32, range(1500, 1532), dense_writes=True)
    assert dense.write_mode == "dense_reference"
    assert len(validate_receipt(_receipt(dense))) == 1


def test_slot_aliases_follow_encoder_vs_canvas_rules():
    shared = tuple(ResidentSlot(p, p, 1, read_only=True) for p in range(1500))
    first = _request("a", 32, range(1500, 1532), resident=shared)
    second = _request("b", 32, range(1500, 1532), resident=shared, write_slot_base=200000)
    assert len(validate_receipt(_receipt(first, second))) == 2

    with pytest.raises(CrossRequestAlias):
        validate_receipt(_receipt(
            _request("a", 32, range(1500, 1532), canvas_resident=(1500,)),
            _request("b", 32, range(1500, 1532), canvas_resident=(1500,),
                     write_slot_base=300000),
        ))

    with pytest.raises(CrossRequestAlias, match="different positions"):
        validate_receipt(_receipt(
            _request(
                "a", 32, range(1500, 1532),
                prefix_len=1,
                resident=(ResidentSlot(0, 50, 1, read_only=True),),
            ),
            _request(
                "b", 32, range(1500, 1532),
                prefix_len=2,
                resident=(ResidentSlot(1, 50, 1, read_only=True),),
                write_slot_base=200000,
            ),
        ))

    same_canvas_slot = tuple(WriteSlot(p, 50000 + p) for p in range(1500, 1532))
    with pytest.raises(CrossRequestAlias, match="written by more than one"):
        validate_receipt(_receipt(
            _request("a", 32, range(1500, 1532), writes=same_canvas_slot),
            _request("b", 32, range(1500, 1532), writes=same_canvas_slot),
        ))

    with pytest.raises(CrossRequestAlias, match="read-only encoder slot"):
        validate_receipt(_receipt(_request(
            "a",
            writes=tuple(WriteSlot(p, p - 1500) for p in range(1500, 1532)),
        )))

    same_slot = _request(
        "same-slot",
        32,
        range(1500, 1532),
        canvas_resident=(1500,),
        dirty=(1500,),
        write_slot_base=300000,
        canvas_slot_base=300000,
    )
    plan = build_plan(_receipt(same_slot))
    assert plan.groups[0].write_positions == tuple(range(1500, 1532))
    assert 1500 not in plan.groups[0].resident_positions
    assert plan.groups[0].dirty_positions == (1500,)
    assert plan.groups[0].layer_reads[0].dirty_positions == (1500,)


def test_build_plan_exposes_sparse_live_kv_and_u_holes():
    request = _request(
        "r",
        32,
        range(1500, 1532),
        canvas_resident=tuple(range(1540, 1556)),
    )
    plan = build_plan(_receipt(request))
    assert plan.mode == "sparse"
    assert plan.actual_q == 32
    assert plan.write_rows == 32
    assert plan.visible_canvas_rows == 48
    assert plan.uninitialized_canvas_rows == 208
    assert plan.dirty_rows == 0
    assert plan.group_count == 1
    assert plan.qo_indptr == (0, 32)
    assert plan.request_qo_indptr == (0, 32)
    assert plan.request_order_to_flat == tuple(range(32))
    assert plan.request_order_positions == tuple(range(1500, 1532))
    assert plan.requests[0].encoder_kv_len == 1500
    assert plan.requests[0].mode == "sparse"
    assert plan.requests[0].write_rows == 32
    assert plan.requests[0].resident_rows == 16
    assert plan.requests[0].visible_canvas_rows == 48
    assert plan.requests[0].uninitialized_rows == 208
    assert plan.writes.positions == tuple(range(1500, 1532))
    assert len(set(plan.writes.slots)) == 32

    group = plan.groups[0]
    assert group.kind == "head"
    assert group.bidirectional is True
    assert group.canvas_positions == (
        tuple(range(1500, 1532)) + tuple(range(1540, 1556))
    )
    assert group.write_positions == tuple(range(1500, 1532))
    assert group.own_write_positions == tuple(range(1500, 1532))
    assert group.resident_positions == tuple(range(1540, 1556))
    assert group.uninitialized_positions == (
        tuple(range(1532, 1540)) + tuple(range(1556, 1756))
    )
    assert len(group.layer_reads) == 30

    sliding = group.layer_reads[0]
    full = group.layer_reads[5]
    assert sliding.layer_type == "sliding_attention"
    assert sliding.encoder_positions == tuple(range(477, 1500))
    assert sliding.canvas_positions == group.canvas_positions
    assert sliding.query_positions == tuple(range(1500, 1532))
    assert sliding.write_positions == tuple(range(1500, 1532))
    assert sliding.own_write_positions == tuple(range(1500, 1532))
    assert sliding.resident_positions == tuple(range(1540, 1556))
    assert sliding.hole_count == 208
    assert (sliding.block_causal, sliding.same_block_bidirectional,
            sliding.canvas_non_causal) == (True, True, True)
    assert full.layer_type == "full_attention"
    assert full.encoder_positions == tuple(range(1500))
    assert full.canvas_positions == group.canvas_positions
    assert full.query_positions == tuple(range(1500, 1532))


def test_build_plan_block_causal_tail_and_dense_reference_label():
    two_b = build_plan(_receipt(_request(
        "2b", 512, range(1500, 2012), tail_state=TailState.OPEN
    )))
    assert two_b.mode == "sparse"
    assert two_b.actual_q == 512
    assert two_b.write_rows == 512
    assert two_b.group_qlens == (256, 256)
    assert two_b.qo_indptr == (0, 256, 512)
    head, tail = two_b.groups
    assert (head.kind, tail.kind) == ("head", "tail")
    assert head.canvas_positions == tuple(range(1500, 1756))
    assert tail.canvas_positions == tuple(range(1500, 2012))
    assert head.write_positions == head.own_write_positions == tuple(range(1500, 1756))
    assert tail.write_positions == tuple(range(1500, 2012))
    assert tail.own_write_positions == tuple(range(1756, 2012))
    assert not set(head.canvas_positions) & set(range(1756, 2012))
    assert two_b.requests[0].visible_canvas_rows == 512
    assert two_b.requests[0].uninitialized_rows == 0

    parked = build_plan(_receipt(_request(
        "open-head",
        32,
        range(1500, 1532),
        tail_state=TailState.OPEN,
        canvas_resident=tuple(range(1756, 1772)),
    )))
    assert parked.mode == "sparse"
    assert parked.group_count == 1
    assert parked.groups[0].canvas_positions == tuple(range(1500, 1532))
    assert 1756 not in parked.groups[0].canvas_positions
    assert parked.requests[0].resident_rows == 16

    dense = build_plan(_receipt(_request(
        "dense", 32, range(1500, 1532), dense_writes=True
    )))
    assert dense.mode == "dense_reference"
    assert dense.write_rows == 256
    assert dense.visible_canvas_rows == 256
    assert dense.uninitialized_canvas_rows == 0
    assert dense.groups[0].own_write_positions == tuple(range(1500, 1756))
    assert dense.requests[0].mode == "dense_reference"

    full_width = build_plan(_receipt(_request(
        "full-width", 256, range(1500, 1756)
    )))
    assert full_width.mode == "sparse"
    assert full_width.write_rows == 256
    assert full_width.visible_canvas_rows == 256
    assert full_width.uninitialized_canvas_rows == 0

    with pytest.raises(IllegalQLegality):
        build_plan(_receipt(_request("closed-2b", 512, range(1500, 1756))))

    with pytest.raises(UnsupportedGemmaSemantics):
        build_plan(_receipt(
            _request("sparse-a"),
            _request("dense-b", dense_writes=True, write_slot_base=400000),
        ))


def test_build_plan_group_order_and_multi_request_projection():
    first = _request("a", 32, range(1500, 1508), write_slot_base=100000)
    second = _request("b", 64, range(1500, 1516), write_slot_base=200000)
    plan = build_plan(_receipt(first, second), group_order=(1, 0))
    assert plan.group_permutation == (1, 0)
    assert plan.inverse_group_permutation == (1, 0)
    assert [group.request_id for group in plan.groups] == ["b", "a"]
    assert plan.qo_indptr == (0, 16, 24)
    assert plan.request_qo_indptr == (0, 8, 24)
    assert plan.request_order_to_flat == tuple(range(16, 24)) + tuple(range(16))
    assert plan.restore_request_order(plan.flat_positions) == (
        tuple(range(1500, 1508)) + tuple(range(1500, 1516))
    )


def test_dirty_writes_are_mandatory_and_stale_residents_become_holes():
    request = _request(
        "epoch",
        32,
        range(10, 42),
        block_start=10,
        prefix_len=10,
        kv_epoch=3,
        stale={3, 4},
        canvas_resident=tuple(range(10, 26)),
        dirty={12},
    )
    plan = build_plan(_receipt(request))
    for read in plan.groups[0].layer_reads:
        assert 3 not in read.encoder_positions
        assert 4 not in read.encoder_positions
        assert read.encoder_positions == (0, 1, 2, 5, 6, 7, 8, 9)
        assert read.dirty_positions == (12,)
        assert 12 in read.own_write_positions
        assert read.resident_positions == ()
        assert read.uninitialized_positions == tuple(range(42, 266))
    assert plan.dirty_rows == 1

    for allow_dirty in (False, True):
        with pytest.raises(MissingDirtyWrites):
            validate_receipt(_receipt(_request(
                "dirty-unpaid",
                32,
                range(13, 45),
                block_start=10,
                prefix_len=10,
                kv_epoch=3,
                canvas_resident=(12,),
                dirty=(12,),
                allow_dirty_reads=allow_dirty,
            )))

    stale_canvas = _request(
        "stale-canvas",
        32,
        range(10, 42),
        block_start=10,
        prefix_len=10,
        kv_epoch=3,
        canvas_resident=(100,),
        canvas_stale=(100,),
    )
    plan = build_plan(_receipt(stale_canvas))
    for read in plan.groups[0].layer_reads:
        assert 100 in read.uninitialized_positions


def test_plan_limits():
    with pytest.raises(PlanLimitExceeded):
        validate_receipt(_receipt(_request(), max_query_rows=1))
    with pytest.raises(PlanLimitExceeded):
        validate_receipt(_receipt(
            _request("a"), _request("b", write_slot_base=200000), max_groups=1
        ))
    with pytest.raises(PlanLimitExceeded):
        validate_receipt(_receipt(_request(), max_resident_per_request=1))


def test_field_names_are_compatible_with_real_mixedq_plan():
    compat = mixedq_field_compatibility()
    assert compat["request"] == compat["mixedq_request"]
    assert compat["receipt"] == compat["mixedq_receipt"]
    assert set(compat["mixedq_plan"]) <= set(compat["plan"])
    assert known_config()["canvas_length"] == GEMMA_BLOCK
    # Field-name compatibility is not execution compatibility: the real
    # mixedq_plan still rejects a 256-token LLaDA batch receipt.
    with pytest.raises(MalformedReceipt):
        MixedQReceipt(requests=(), block_size=GEMMA_BLOCK)
