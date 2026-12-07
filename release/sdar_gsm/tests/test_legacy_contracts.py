from __future__ import annotations

import importlib


def test_historical_validators_still_import_and_expose_their_contracts():
    contract = importlib.import_module("experiments.sdar-serving.native_contract")
    native = importlib.import_module("experiments.sdar-serving.native_sdar_sglang")
    mixedq = importlib.import_module("experiments.sdar-serving.mixedq_fifo")
    assert contract.ALGORITHM == "LowConfidence"
    assert native.MASK_ID == 151669
    assert native.WARMUP_REQUESTS == 256
    assert native.MEASUREMENT_REQUESTS == 2048
    assert mixedq.MixedQBackend.run is not None


def test_old_frozen_queue_sha_is_still_available():
    replay = importlib.import_module("experiments.sdar-serving.check_fifo_replay")
    assert set(replay.PHASE_SHA) == {"warmup", "measurement"}
    assert replay.PHASE_SHA["measurement"]
