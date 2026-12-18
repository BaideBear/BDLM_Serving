"""Run the released LLaDA FIFO profile or a fixed-budget quality arm."""

from __future__ import annotations

import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from bdlm_serving.runtime import mixedq_tp


BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
REPO = Path(__file__).resolve().parents[2]
INPUTS = REPO / "release/inputs/llada21"
TIMEDB = REPO / "docs/mixedq/timedb"
ATLAS_INDEX = "22a9306a559178cf854dfbbe96b5f604601190eeb758f5240124e82ddb1fe9fe"


def _find_summary(output: Path) -> dict:
    """The measured window is the tuned decoder MoE arm; fifo/summary.json is its wrapper."""
    # ``output`` is the run's fifo directory.
    found = sorted(output.glob("*/summary.json"))
    tuned = [path for path in found if path.parent.name.endswith("tuned_decoder_moe")]
    if len(tuned) == 1:
        return json.loads(tuned[0].read_text())
    if len(found) == 1:
        return json.loads(found[0].read_text())
    single = output / "summary.json"
    if len(found) == 0 and single.exists():
        return json.loads(single.read_text())
    raise RuntimeError(f"expected one FIFO summary under {output}, found {len(found)}")


def _compare_llada_rank(rank: int, peer_output: Path) -> dict:
    """A peer rank is accepted when it made the same decisions and delivered the same tokens."""
    mine, theirs = _LLADA_SUMMARIES["primary"], _find_summary(peer_output)
    keys = ("request_count", "decoder_F", "prefill_F", "committed", "M2T", "actual_Q", "prompt_Q",
            "output_sha256", "stop_reasons", "fallback_waves", "queue_sha256")
    differing = [key for key in keys if mine.get(key) != theirs.get(key)]
    return {"rank": rank, "agree": not differing, "differing": differing,
            "timing": {key: theirs.get(key) for key in ("wall_ms", "forward_cuda_ms", "prefill_ms")}}


_LLADA_SUMMARIES: dict[str, dict] = {}


class CompletionCapture(dict):
    """Collect output already present in completed request reports."""

    def __init__(self, requests, captured):
        super().__init__(requests)
        self.captured = captured

    def pop(self, key, *default):
        value = self.get(key)
        if isinstance(value, dict) and value.get("output_ids") is not None:
            self.captured[key] = {"output_ids": list(value["output_ids"]), "stop": value.get("stop")}
        return super().pop(key, *default)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True, help="physical GPU index or CUDA UUID")
    parser.add_argument("--batch", type=int, choices=BATCHES, required=True)
    parser.add_argument("--price-library", type=Path)
    parser.add_argument("--quote-extension", type=Path)
    parser.add_argument("--llada-profile", choices=("llada20", "llada21"), default="llada21")
    parser.add_argument("--tpf-inputs", type=Path, help="LLaDA 2.0 TPF index, export and gain table")
    parser.add_argument("--fixed-arm", choices=("q4", "q8", "q16", "q32", "q32-2b"))
    parser.add_argument("--head-mask-gate", default="0", help="maximum head MASKs or off")
    args = parser.parse_args()
    group = mixedq_tp.from_env()
    # Under tensor parallelism each rank is a copy of this process on one GPU. Rank 0 keeps
    # the requested output directory; the other ranks write beside it for the final comparison.
    published = args.output
    args.output = group.output_dir(args.output) if group is not None else args.output
    if args.output.exists():
        parser.error("select a fresh output directory")
    if args.fixed_arm and args.batch != 64:
        parser.error("the registered fixed quality profile uses BS64")
    if args.head_mask_gate != "off" and not args.head_mask_gate.isdecimal():
        parser.error("head-mask gate must be a nonnegative integer or off")
    if not args.fixed_arm and (not args.price_library or not args.quote_extension):
        parser.error("the throughput profile requires --price-library and --quote-extension")
    target_override = os.environ.get("LLADA_EXPERIMENT_SOFT_Q_TARGET")
    if target_override is not None and (args.fixed_arm or not target_override.isascii()
                                       or not target_override.isdecimal() or int(target_override) < 1):
        parser.error("LLADA_EXPERIMENT_SOFT_Q_TARGET requires a positive dynamic budget")
    if args.llada_profile == "llada20":
        if args.tpf_inputs is None or args.head_mask_gate != "0" or target_override is not None:
            parser.error("LLaDA 2.0 requires a TPF atlas, h=0 and the uncapped soft Q profile")
        os.environ.update(
            LLADA_MIXEDQ_MASK_THRESHOLD=".95",
            LLADA_MIXEDQ_EDIT_THRESHOLD="1",
            LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP="1",
            SCHEDULER_DISABLE_SOFT_ROW_CAP="1",
        )
    soft_query_target = target_override if target_override is not None else "2320"

    ablation_margin = os.environ.get("BDLM_ABLATION_HEADROOM_PERCENT", "0")
    if ablation_margin not in {"0", "5", "10", "20"}:
        parser.error("invalid time margin for the registered ablation")
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        SCHEDULER_PRICE_TIME_HEADROOM=(
            f"{1.0 + int(ablation_margin) / 100:.2f}"
        ),
    )
    if group is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = group.visible_device
        group.start_peers(Path(str(published) + ".tp-peers"))
    if args.head_mask_gate == "off":
        os.environ.pop("BDLM_2B_HEAD_MASK_GATE", None)
    else:
        os.environ["BDLM_2B_HEAD_MASK_GATE"] = args.head_mask_gate
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "BACKEND_TIMEOUT": "7200",
    }.items():
        os.environ.setdefault(key, value)
    sys.path.insert(1, str(args.sglang_checkout.resolve() / "python"))

    from release.benchmark_queue import measurement_count, quality_speed_queue
    from release.llada_gsm.workload import load_llada_tokenizer, load_workload

    quality_speed = quality_speed_queue()
    if quality_speed:
        samples = load_workload(args.manifest, require_manifest=True).bridge_rows()
    else:
        samples = json.loads(args.manifest.read_text())["samples"]
    tokenizer = load_llada_tokenizer(args.checkpoint)
    prompts = []
    for index, sample in enumerate(samples):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": sample["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        prompts.append((index, tuple(int(value) for value in ids)))

    special = frozenset(tokenizer.all_special_ids) | {156892, 156895}
    batch = args.batch
    captured = {}
    atlas_root = args.tpf_inputs if args.llada_profile == "llada20" else INPUTS / "atlas180"
    atlas_index = (
        sha256((atlas_root / "index.json").read_bytes()).hexdigest()
        if args.llada_profile == "llada20"
        else ATLAS_INDEX
    )

    if args.fixed_arm:
        count, warmup = measurement_count(len(samples), batch), 0
        atlas = (
            atlas_root / f"response-{args.llada_profile}-180.json"
            if args.llada_profile == "llada20"
            else INPUTS / "response-llada21.json"
        )
        timedb = TIMEDB / "per-batch-200/llada21/timedb.json"
        seed, cohort = 20261203, "frozen90"
    else:
        smoke_count = os.environ.get("MIXEDQ_MEASUREMENT_COUNT")
        if smoke_count is not None:
            count = int(smoke_count)
        else:
            count = measurement_count(len(samples), batch) if quality_speed else (
                256 if batch < 16 else 1024
            )
        if not quality_speed and len(samples) < count:
            parser.error(f"the throughput profile requires at least {count} samples")
        if os.environ.get("TP2_SMOKE") == "1" and os.environ.get("MIXEDQ_WARMUP_COUNT"):
            warmup = max(2 * batch, int(os.environ["MIXEDQ_WARMUP_COUNT"]))
        else:
            warmup = 4 * batch if batch <= 64 else 512 if batch == 256 else 256
        atlas = atlas_root / f"response-{args.llada_profile}-180.json"
        # A tensor parallel run prices waves with the TimeDB sampled on that same geometry;
        # the response atlas (TPF) is unchanged by tensor parallelism.
        timedb = Path(os.environ.get("LLADA_TP2_TIMEDB", TIMEDB / "per-batch-200-step4-16/llada21/timedb.json"))
        closing_timedb = Path(os.environ.get("LLADA_TP2_CLOSING_TIMEDB", INPUTS / "closing-timedb.json"))
        seed, cohort = 20261206, "extension90"
        os.environ.update(
            SCHEDULER_NATIVE_PRICE_LIB=str(args.price_library.resolve()),
            SCHEDULER_GC_OFF="1",
            SCHEDULER_HOST_KV_LEASES="1",
            SCHEDULER_DEFER_LAST_PROMPT_CHECK="1",
            SCHEDULER_COMPACT_PRIVATE_OWNERSHIP="1",
            SCHEDULER_PRIVATE_SLOT_PREFIX="1",
        )
        ctypes.CDLL(os.environ["SCHEDULER_NATIVE_PRICE_LIB"], mode=ctypes.RTLD_GLOBAL)

    import tools.mixedq_scheduler32 as scheduler

    def workload(*_args, **_kwargs):
        return prompts, special

    scheduler.workload = workload
    if args.fixed_arm:
        from release.fixed_quality.policy import install_llada

        install_llada(scheduler, args.fixed_arm)
    if args.fixed_arm or quality_speed:
        from bdlm_serving.runtime import mixedq_request_srt as runtime

        base_driver = runtime._Driver

        class CaptureDriver(base_driver):
            def __init__(self, *driver_args, **driver_kwargs):
                super().__init__(*driver_args, **driver_kwargs)
                self.report["requests"] = CompletionCapture(self.report["requests"], captured)

        runtime._Driver = CaptureDriver

    skip_closing = os.environ.get("LLADA_TP2_SKIP_CLOSING") == "1"
    skip_moe_config = os.environ.get("LLADA_TP2_SKIP_MOE_CONFIG") == "1"
    if skip_closing:
        os.environ["LLADA_TP2_NO_CLOSING"] = "1"
    sys.argv = [
        "tools/mixedq_scheduler32.py",
        "--checkpoint", str(args.checkpoint.resolve()),
        "--checkout", str(args.sglang_checkout.resolve()),
        "--corpus", str(args.manifest.resolve()),
        "--atlas", str(atlas), "--timedb", str(timedb),
        "--llada-profile", args.llada_profile,
        "--atlas-index-sha256", atlas_index,
        # The closing table is a refinement for drain waves; without a TP2 closing table the
        # scheduler prices those waves on the ordinary phase of the TP2 main TimeDB.
        *([] if skip_closing and not args.fixed_arm else
          ["--closing-timedb", str(closing_timedb if not args.fixed_arm else INPUTS / "closing-timedb.json")]),
        "--count", str(batch), "--seed", str(seed), "--cohort", cohort,
        "--out", str(args.output.resolve()),
        "--fixed-request-count", str(count), "--fixed-warmup-requests", str(warmup),
        "--steady-windows", "1" if skip_moe_config else "2",
        "--decoder-moe-arm", "tuned_decoder_moe",
        "--trace-retention", "events", "--batch-frozen-sampling",
        "--use-committed-prefix", "--use-logit-extrema", "--use-prefill-kv-only", "--use-host-edits",
    ]
    if not args.fixed_arm:
        sys.argv.extend([
            "--price-row-target", soft_query_target,
            *([] if skip_moe_config else
              ["--paired-decoder-moe-config", str(INPUTS / "moe.json")]),
            "--probe-other-h800",
            "--use-setwise-slot-checks", "--use-price-solver", "--use-shared-quote-menu",
            "--native-numeric-menus", str(args.quote_extension.resolve()),
            "--numeric-menu-columns", "--numeric-joint-menu", "--numeric-eos-menu",
            "--batched-quote", "--bracket-price",
            "--paired-gain-table", str(atlas_root / "gain-table-180.npz"),
            "--paired-counted-menu", str(args.price_library.resolve()),
            "--native-budget-validator", "--packed-paid-head", "--use-read-ownership",
            "--compact-decoder-audit", "--unique-prompt-ownership", "--freeze-startup-gc",
        ])
        if os.environ.get("LLADA_TP2_SAMPLED_LOGITS", "1") == "1":
            sys.argv.append("--sampled-vocab-rows")
    scheduler.main()
    if group is not None:
        _LLADA_SUMMARIES["primary"] = _find_summary(args.output)
        summary = json.dumps(
            group.finish(published, compare=_compare_llada_rank), indent=2, sort_keys=True) + "\n"
        (args.output / "tensor-parallel.json").write_text(summary)

    if args.fixed_arm or quality_speed:
        ordered = {}
        for rid, value in captured.items():
            match = re.fullmatch(r"fifo-(\d+)-task-(\d+)", rid)
            if match is None:
                raise RuntimeError(f"cannot recover the sample identity of {rid}")
            ordinal, index = map(int, match.groups())
            if ordinal < len(samples):
                ordered[ordinal] = {
                    "rid": rid, "ordinal": ordinal, "queue_index": index,
                    "task_id": samples[index]["task_id"], "first_pass": True,
                    "max_new_tokens": 512, "output_source": "same_inference_request_report",
                    **value,
                }
        if set(ordered) != set(range(len(samples))):
            raise RuntimeError("the quality first pass is missing responses")
        with (args.output / "outputs.jsonl").open("x", encoding="utf-8") as stream:
            for key in sorted(ordered):
                print(json.dumps(ordered[key], separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
