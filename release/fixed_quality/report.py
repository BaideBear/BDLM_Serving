"""Audit both sets of receipts and render the fixed-Q quality matrix."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from release.benchmark_queue import measurement_count
from release.fixed_quality.policy import ARMS
from release.fixed_quality.score_cell import DATASETS


MODELS = {"llada": "LLaDA 2.1-mini", "sdar": "SDAR-8B-Chat-b32"}
LABELS = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "mbpp": "MBPP full/test", "ifeval": "IFEval"}
MANIFESTS = {
    "gsm8k": "ba52bb195a5d47a06d48895b994b453e5e898d2c5fb69171cc2e0404f8826d67",
    "humaneval": "4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f",
    "mbpp": "3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621",
    "ifeval": "dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11",
}
TOKENIZERS = {
    "llada": "0a1db22fe3dfb28f9b2be6d87f472af371b50235d7f5366ecac14b52ff8c002b",
    "sdar": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}
SCORERS = {
    "gsm8k": "c22b81bccaaebfd1123be296e8b3c3dca3ddc704c46b70bf4a50603bb627e197",
    "humaneval": "79901c6f5b59701c465b164aed290fa53abc35abc80a5378fc10f4dac1f9a84c",
    "mbpp": "1c905e8de742d67e73f9bf4cd217d8ccd5e327bfc0f8db9d89077d7551e9cdb6",
    "ifeval": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
}
DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def natural(value, limit=None):
    return type(value) is int and value >= 0 and (limit is None or value <= limit)


def collect(runs, scores, manifests):
    roster = {}
    for dataset, digest in MANIFESTS.items():
        path = manifests / ("gsm8k/manifest.json" if dataset == "gsm8k" else
                            f"manifests/{dataset}.json")
        raw = path.read_bytes()
        ids = {sample["task_id"] for sample in json.loads(raw)["samples"]}
        if sha256(raw).hexdigest() != digest or len(ids) != DATASETS[dataset]:
            raise ValueError(f"invalid pinned roster for {dataset}")
        roster[dataset] = ids

    inference_paths, score_paths, result = set(), set(), []
    for model in MODELS:
        for dataset, total in DATASETS.items():
            base_verdicts = None
            primary = "strict" if dataset == "ifeval" else "audit"
            for arm, q in ARMS.items():
                cell = f"{model}/{dataset}/{arm}"
                ip = runs / f"{cell}.verified.json"
                sp = scores / f"{model}-{dataset}-{arm}.json"
                inference_paths.add(ip)
                score_paths.add(sp)
                row = dict(model=model, dataset=dataset, arm=arm, total=total, state="pending")
                result.append(row)
                if not ip.exists():
                    if sp.exists():
                        raise ValueError(f"score without inference receipt: {cell}")
                    continue

                receipt = json.loads(ip.read_bytes())
                keys = ("schema", "model", "arm", "batch", "cap", "unique", "manifest_sha256")
                expected = ("fixed-quality-cell-v1", model, arm, 64, 512, total, MANIFESTS[dataset])
                raw_sha = receipt["outputs_sha256"]
                if tuple(receipt[k] for k in keys) != expected or not DIGEST.fullmatch(raw_sha):
                    raise ValueError(f"unexpected inference receipt: {cell}")
                ledger = receipt["ledger"]
                joint = arm == "q32-2b"
                counts = ledger["offer_counts"]
                count_keys = {f"requested_q{q}", "q64_eligible_not_taken"}
                if joint:
                    count_keys |= {"requested_q64_joint_spawn", "requested_q64_joint_resident",
                                   "requested_q64_eos_writeback"}
                spawns = counts.get("requested_q64_joint_spawn", 0)
                resident = counts.get("requested_q64_joint_resident", 0)
                eos = counts.get("requested_q64_eos_writeback", 0)
                if (ledger["schema"] != "fixed-quality-budget-v1" or ledger["arm"] != arm
                        or ledger["base_q"] != q or ledger["allows_joint"] is not joint
                        or ledger["requests"] != measurement_count(total, 64)
                        or not natural(ledger["joint_requests"], ledger["requests"])
                        or counts.keys() - count_keys or not all(map(natural, counts.values()))
                        or bool(ledger["joint_requests"]) != joint
                        or bool(spawns + resident) != joint
                        or ledger["joint_requests"] > spawns + resident
                        or counts.get(f"requested_q{q}", 0) + spawns + resident < ledger["requests"]):
                    raise ValueError(f"invalid fixed-Q witness: {cell}")
                row.update(state="verified", outputs_sha256=raw_sha, manifest_sha256=MANIFESTS[dataset],
                           first_pass=total, joint_spawn=spawns, joint_resident=resident,
                           joint_requests=ledger["joint_requests"], eos_writebacks=eos)
                if not sp.exists():
                    continue

                score_hash = sp.read_bytes()
                score = json.loads(score_hash)
                detail, marks = score["detail"], score["scores"]
                metrics = {"strict", "loose"} if dataset == "ifeval" else {"raw", "audit"}
                if (score["schema"] != "fixed-quality-score-v1" or score["inference"] != receipt
                        or score["dataset"] != dataset or score["total"] != total
                        or not natural(score["empty"], total) or marks.keys() != metrics
                        or score["tokenizer_sha256"] != TOKENIZERS[model]
                        or detail["source_sha256"] != SCORERS[dataset]):
                    raise ValueError(f"unexpected score receipt: {cell}")
                for name in metrics:
                    verdicts = detail[name]
                    if (verdicts.keys() != roster[dataset]
                            or not all(type(v) is bool for v in verdicts.values())
                            or not natural(marks[name], total) or marks[name] != sum(verdicts.values())):
                        raise ValueError(f"invalid {name} score or coverage: {cell}")
                row.update(state="scored", scores=marks, empty=score["empty"],
                           score_receipt_sha256=sha256(score_hash).hexdigest(),
                           tokenizer_sha256=score["tokenizer_sha256"],
                           scorer_source_sha256=detail["source_sha256"])
                if arm == "q32":
                    base_verdicts = detail[primary]
                elif arm == "q32-2b" and base_verdicts is not None:
                    enabled = detail[primary]
                    row["paired_vs_q32"] = {
                        "metric": primary,
                        "gained": sum(enabled[k] and not passed for k, passed in base_verdicts.items()),
                        "lost": sum(passed and not enabled[k] for k, passed in base_verdicts.items()),
                    }
                if dataset == "ifeval":
                    instr = detail["instruction"]
                    if (instr.keys() != metrics or
                            any(not natural(x["total"]) or x["total"] < total
                                or not natural(x["passed"], x["total"]) for x in instr.values())
                            or instr["strict"]["total"] != instr["loose"]["total"]):
                        raise ValueError(f"invalid instruction-level coverage: {cell}")
                    row["instruction_scores"] = instr
    if set(runs.rglob("*.verified.json")) - inference_paths or set(scores.glob("*.json")) - score_paths:
        raise ValueError("unexpected receipt filename in the input snapshot")
    return result


def markdown(rows):
    cells = {(r["model"], r["dataset"], r["arm"]): r for r in rows}
    scored = sum(r["state"] == "scored" for r in rows)
    verified = sum(r["state"] != "pending" for r in rows)
    lines = ["# BS64：五档固定 Q 的质量对比", "",
             f"**推理验收 {verified}/{len(rows)}，离线评分 {scored}/{len(rows)}。**",
             "同一题单、最大输出 512 token；只评分首遍答卷。Q=32（2B）仅在允许时升到 Q64。",
             "MBPP full/test 覆盖官方测试集全部 500 题（题号 11–510）。",
             "`待验收` 不表示失败或零分。", ""]
    for title, normal, ifeval in [
        ("主口径", "audit", "strict"), ("对照口径", "raw", "loose")
    ]:
        if normal == "audit":
            note = "GSM8K 用数值归一，HumanEval / MBPP 用单候选代码抽取，IFEval 用官方 prompt-level strict。"
        else:
            note = "GSM8K / HumanEval / MBPP 不抽取答案，IFEval 用官方 prompt-level loose。"
        lines.extend([f"## {title}", "", note, "",
                      "| 模型 | 数据集 | Q=4 | Q=8 | Q=16 | Q=32 | Q=32（允许 2B） |",
                      "|---|---|---:|---:|---:|---:|---:|"])
        for model, model_name in MODELS.items():
            for dataset in DATASETS:
                values = [model_name, LABELS[dataset]]
                for arm in ARMS:
                    row = cells[model, dataset, arm]
                    if row["state"] != "scored":
                        values.append("待评分" if row["state"] == "verified" else "待验收")
                        continue
                    total = row["total"]
                    passed = row["scores"][ifeval if dataset == "ifeval" else normal]
                    values.append(f"{passed}/{total}（{100 * passed / total:.2f}%）")
                lines.append("| " + " | ".join(values) + " |")
        lines.append("")
    paired = [row for row in rows if "paired_vs_q32" in row]
    if paired:
        lines.extend(["## 允许 2B 后，有多少题的判定发生了变化？", "",
                      "按主口径逐题配对，比较纯 Q=32 与允许 2B 的同一批题目。",
                      "净变化等于新答对减去新答错；只列出两档均已评分的组合。", "",
                      "| 模型 | 数据集 | 错 → 对 | 对 → 错 | 净变化 | 分数变化（百分点） |",
                      "|---|---|---:|---:|---:|---:|"])
        for row in paired:
            gains = row["paired_vs_q32"]
            delta = gains["gained"] - gains["lost"]
            lines.append(f"| {MODELS[row['model']]} | {LABELS[row['dataset']]} | "
                         f"{gains['gained']} | {gains['lost']} | {delta:+d} | "
                         f"{100 * delta / row['total']:+.2f} |")
        lines.append("")
    lines.extend(["## 跨块执行核验", "",
                  "仅列已验收的 2B 档；其余已验收档均没有跨块选行。次数按请求计，不是整批 forward 次数。",
                  "EOS 只写回不采样，不计为双块解码。", "",
                  "| 模型 | 数据集 | 新开后块 | 已开后块联合执行 | 执行过双块的请求 | EOS 写回 |",
                  "|---|---|---:|---:|---:|---:|"])
    for row in rows:
        if row["arm"] == "q32-2b" and row["state"] != "pending":
            values = [MODELS[row["model"]], LABELS[row["dataset"]]]
            values += [str(row[k]) for k in ("joint_spawn", "joint_resident", "joint_requests",
                                             "eos_writebacks")]
            lines.append("| " + " | ".join(values) + " |")
    lines.extend(["", "机器可读计数和指纹见 [quality-matrix.json](quality-matrix.json)。", ""])
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "scores", "manifests", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    rows = collect(args.runs, args.scores, args.manifests)
    scored = sum(row["state"] == "scored" for row in rows)
    if args.require_complete and scored != len(rows):
        p.error(f"{scored}/{len(rows)} cells scored; not publishing as complete")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "quality-matrix.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.out / "QUALITY.md").write_text(markdown(rows), encoding="utf-8")
    print(f"{scored}/{len(rows)} scores audited")


if __name__ == "__main__":
    main()
