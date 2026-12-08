"""Build a ShareGPT release table from verified paired receipts."""
import argparse
import json
from pathlib import Path


MODELS = ("llada", "sdar")
BATCHES = (16, 32, 64, 128, 256)
ARMS = ("native", "mixedq")
PHASES = ("prefill", "decode", "mixed")


def decode_rates(row):
    phase = row["phase_cuda"]
    forward_seconds = (phase["decode"]["cuda_ms"] + phase["mixed"]["cuda_ms"]) / 1000
    wall_without_pure_prefill = row["wall_seconds"] - phase["prefill"]["cuda_ms"] / 1000
    if min(forward_seconds, wall_without_pure_prefill) <= 0:
        raise ValueError("Invalid decode throughput denominator")
    return row["delivered"] / forward_seconds, row["delivered"] / wall_without_pure_prefill


def collect(root, allow_incomplete=False):
    pairs = []
    missing = []
    for model in MODELS:
        model_uuids = set()
        for bs in BATCHES:
            path = root / model / f"bs{bs}" / "pair.json"
            if not path.is_file():
                missing.append({"model": model, "batch": bs})
                continue
            pair = json.loads(path.read_bytes())
            if (pair["model"], pair["batch"]) != (model, bs):
                raise ValueError(f"Wrong pair identity in {path}")
            for arm in ARMS:
                row = pair[arm]
                uuid = row["gpu_uuid"].lower()
                model_uuids.add(uuid[4:] if uuid.startswith("gpu-") else uuid)
                if set(row["phase_cuda"]) != set(PHASES):
                    raise ValueError(f"Invalid phase set in {path}")
                decode_q = sum(row["phase_cuda"][phase]["decode_q"] for phase in PHASES)
                row["decode_position_q"] = decode_q
                if (ledger_q := row.get("decoder_q")) is not None:
                    mixed_prompt_q = row["phase_cuda"]["mixed"]["prompt_q"]
                    if ledger_q != decode_q and not (
                        model == "sdar" and arm == "native" and ledger_q == decode_q + mixed_prompt_q
                    ):
                        raise ValueError(f"Decoder Q ledger cannot be reconciled in {path}: {arm}")
                    if row.get("m2t") is not None:
                        row["ledger_token_efficiency"] = row["m2t"] / ledger_q
                        row["token_efficiency"] = row["m2t"] / decode_q
            pairs.append(pair)
        if len(model_uuids) > 1:
            raise ValueError(f"{model} sweep uses multiple GPUs")
    if missing and not allow_incomplete:
        raise ValueError(f"{len(missing)} unverified pairs: {missing}")
    return {"schema": "sharegpt-serving-results/v1", "pairs": pairs, "unverified": missing}


def markdown(data):
    lines = [
        "# ShareGPT 服务测速结果",
        "",
        f"已验收 {len(data['pairs'])}/10 个同卡配对。"
        "端到端吞吐包含 prefill、decode 和调度；分阶段三列是互斥的 CUDA forward 秒数。",
        "",
        "| 模型 | BS | 方案 | 端到端 token/s | 加速比 | 请求/s | 墙钟 s | 纯 prefill s | "
        "纯 decode s | 混合 s | TPF | Token efficiency | 解码 Q/forward |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in data["pairs"]:
        for arm in ARMS:
            row = pair[arm]
            phase_times = [f"{row['phase_cuda'][phase]['cuda_ms']/1000:.2f}" for phase in PHASES]
            tpf = f"{row['tpf']:.2f}" if "tpf" in row else "—"
            efficiency = f"{row['token_efficiency']:.2%}" if "token_efficiency" in row else "—"
            q = (f"{row['decode_position_q']/row['decoder_forwards']:.2f}"
                 if "decoder_forwards" in row else "—")
            ratio = f"{pair['throughput_ratio']:.3f}×" if arm == "mixedq" else "1.000×"
            cells = [pair["model"], str(pair["batch"]), arm, f"{row['delivered_per_second']:.2f}",
                     ratio, f"{row['requests_per_second']:.3f}", f"{row['wall_seconds']:.2f}",
                     *phase_times, tpf, efficiency, q]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Token efficiency 和解码 Q/forward 只计生成位置的实际 Q。"
        "原生 SDAR 旧账本在混合 forward 中还计入 prompt Q；"
        "JSON 保留原始 `decoder_q`，对比使用 `decode_position_q`。",
        "",
        "— 表示本轮未采集相应解码账本，不能从交付 token 反推。",
        "",
        "## 解码吞吐对照",
        "",
        "CUDA 口径为实际交付 token ÷（纯 decode + 混合 forward 的 CUDA 时间）；"
        "扣纯 prefill 的墙钟口径保留混合轮及调度、提交等开销。"
        "两种口径都不能从混合轮中拆掉 prompt 计算，也不是用户侧 TPOT。",
        "",
        "| 模型 | BS | CUDA：原生 → Mixed-Q（token/s） | CUDA 加速 | "
        "扣纯 prefill 的墙钟：原生 → Mixed-Q（token/s） | 墙钟口径加速 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for pair in data["pairs"]:
        native, mixedq = (decode_rates(pair[arm]) for arm in ARMS)
        cells = [pair["model"], str(pair["batch"])]
        for left, right in zip(native, mixedq):
            cells.extend((f"{left:.2f} → {right:.2f}", f"{right / left:.3f}×"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing llada/ and sdar/")
    parser.add_argument("--format", choices=("json", "md"), default="md")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    data = collect(args.root, args.allow_incomplete)
    print(markdown(data) if args.format == "md" else json.dumps(data, allow_nan=False, indent=2),
          end="" if args.format == "md" else "\n")
