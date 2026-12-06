"""Run the SDAR-specific paid-row/KV check on an explicitly handed-off H800."""
import argparse
import json
import os
from pathlib import Path

from tools import mixedq_llada_runner as srt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if (not a.execute or not os.environ.get("CUDA_VISIBLE_DEVICES") or
            os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models"):
        p.error("requires --execute, one visible device and the staged SDAR model plugin")
    if a.output.exists():
        p.error("use a new output path")
    cfg = json.loads((a.checkpoint / "config.json").read_bytes())
    geometry = tuple(cfg[k] for k in ("num_attention_heads", "num_key_value_heads", "head_dim"))
    if (cfg["architectures"], cfg["num_hidden_layers"], geometry) != (["SDARForCausalLM"], 36, (32, 8, 128)):
        p.error("not the dense SDAR-8B checkpoint")
    expected = srt.check_checkout(a.checkout, require_transport=True)
    a.backend, a.q, a.benchmark = "flashinfer_fa2", (4, 16), False
    report = dict(schema="sdar-mixedq-model-smoke-v1", formal_result=False,
                  architecture=cfg["architectures"][0], geometry=geometry)

    def exercise(runner, config, result, bind):
        srt.exercise(runner, a, config, result, bind, geometry=geometry)

    srt.run(a, cfg, report, expected, exercise_loaded=exercise,
            model_identity=("SDARForCausalLM", "mixedq_sdar_models.sdar"))
    with a.output.open("x") as file:
        json.dump(report, file, allow_nan=False, indent=2)
    if report["status"] != "pass":
        raise RuntimeError("SDAR full-model mixed-Q numerical screen failed")


if __name__ == "__main__":
    main()
