"""Render measurements.json as a compact Chinese engineering report."""
import json
from pathlib import Path


def render():
    here = Path(__file__).resolve().parent
    rows = {(r["batch"], r["label"]):r for r in json.loads((here/"measurements.json").read_text())}
    optimus = {r["batch"]:r for line in (here/"../../docs/mixedq/serving-speed-matrix.jsonl").read_text().splitlines()
               if (r := json.loads(line))["method"] == "optimus"}
    lines = ["# 在相同解码轨迹下，Mixed-Q 能否更快交付 token？", "",
             "LLaDA 2.1-mini，H800，`include_zero`（10% 时间余量）。对照为固定算法的原运行时；"
             "不改预算选择、T2T、停止条件、精度、MoE 后端或 Optimus。每次 2,048 个请求，"
             "独立预热；计时包含首批 prefill、补位、收尾排空和最终同步。", "",
             "|最大并发|TPF（两版相同）|实际 Q/F|原运行时 token/s|候选运行时 token/s|吞吐变化|Optimus 历史 token/s|",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for n in [128, 256]:
        a = rows[n,"base1"]
        total = lambda version: sum(rows[n, version+str(i)]["wall_ms"] for i in (1,2))
        v0, v1 = (2000*a["committed"]/total(k) for k in ("base","fast"))
        lines.append(f"|{n}|{a['tpf']:.2f}|{a['actual_Q']/a['decoder_F']:.2f}|{v0:,.2f}|{v1:,.2f}|"
                     f"{(v1/v0-1)*100:+.2f}%|{optimus[n]['output_tokens_per_s']:,.2f}|")
    lines += ["", "两次同卡完整计时，合并 token 数除以合并墙钟，不是峰值。128 用卡 4，顺序为快、原、原、快；"
              "256 用卡 0，顺序为原、快、快、原。第二对额外保留已有的分段计时，两臂一致。", "",
              "|并发|第几对|原 token/s|快 token/s|变化|原→快平均规划 ms/F|原→快平均 decoder ms/F|",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for n in [128,256]:
        for i in [1,2]:
            a,b = [rows[n,k+str(i)] for k in ("base","fast")]
            lines.append(f"|{n}|{i}|{a['tok_s']:,.2f}|{b['tok_s']:,.2f}|{100*(b['tok_s']/a['tok_s']-1):+.2f}%|"
                         f"{a['planner_ms_per_F']:.2f} → {b['planner_ms_per_F']:.2f}|"
                         f"{a['decoder_ms_per_F']:.2f} → {b['decoder_ms_per_F']:.2f}|")
    lines += ["", "## 哪些工作被省去", "",
              "1. 已提交的干净 KV 前缀用连续位置和槽位索引表示。每轮仍对照当前 live KV 表；请求释放、行复用或前缀增长会更新索引。减少的是主机上重复构造和检查元数据，不是模型应做的 Q 或注意力。",
              "2. 原有升档前沿深度 1、2、4、全体候选、时间表、误差余量、排序与同分处理均保留。只对每个请求的可升级选项排序一次；在已确认查表只读 `(batch, Q)` 的这个策略中不再逐候选重复维护标记计数。其他时间表不走这条捷径。",
              "3. 四个绑定字段合并读回的独立实验没有可辨认的吞吐改善，不包含在快版中。逐轮算法指纹不用于性能计时。", "",
              "## 在哪里继续优化", "",
              "下表为第二对运行的均值，整次 GPU forward 使用 CUDA 事件；主机阶段和 GPU 可重叠，不能求和。", "",
              "|并发|版本|整批墙钟/F ms|decoder 墙钟/F ms|GPU forward/F ms|布局构造/F ms|绑定/F ms|采样及提交/F ms|",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for n in [128,256]:
        for k in ["base2","fast2"]:
            r = rows[n,k]
            ph = r["phase_ms_per_F"]
            lines.append(f"|{n}|{k}|{r['wall_ms']/r['decoder_F']:.2f}|{r['decoder_ms_per_F']:.2f}|"
                         f"{r['forward_cuda_ms']:.2f}|{ph['receipt_and_validation_plan']:.2f}|"
                         f"{ph['worker_and_bind']:.2f}|{ph['sample_and_commit']:.2f}|")
    lines += ["", "## 验证及复现", "",
              "冻结父标签 `mixedq-llada-edge-r2-20261206`。冻结标签的每轮计数、预算回执、开块/收尾统计与本次各轮对齐。"
              "在另行开启指纹的对照中，比对有序的请求 ID、授予预算、实际 Q 位置、采样位置、已刷新的脏行、更新和交付 token、退休块。"
              "128 的 290 轮和 256 的 190 轮逐轮一致。这是本负载上的轨迹验证，不代表对其他模型及所有输入的证明。", "",
              "运行 `bash experiments/runtime_edge/run.sh GPU N LABEL`；`base1/fast1` 是纯计时，`base2/fast2` 还保留既有阶段计时。"
              "`fast-witness` 带轨迹核对。使用[冻结实验协议](../fixed_batch_edge/PROTOCOL.md)中的相同环境、编译扩展、输入表和持卡交接。"
              "每个标签只创建一个新 lane，不覆盖原数据。", "",
              "证据：[汇总数据](measurements.json)、[集群验收脚本](compare.py)、[运行脚本](run.sh)。"
              "重新执行 `python experiments/runtime_edge/compare.py \"$ROOT\" --labels frozen reference one_read prefix "
              "fast-witness base1 fast1 base2 fast2` 生成汇总，然后运行 `python experiments/runtime_edge/report.py`。"
              "未重测 16、32、64、Gemma 和 Optimus；不声称已覆盖全并发范围。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(__file__).with_name("README.md").write_text(render())
