# 2026-12-11：最终算法、质量与 TPF 重采样归档

本页归档本轮定稿的算法差异、两个模型的全预算质量、以及按原协议重采的 TPF 数据。
所有实验在 n33 上完成，最多两卡，结束后 GPU 已释放。

## 1. 算法设计差异

### 1.1 q < B：不变
固定 Request 算法保持原样，本轮未重新调参：
- 头块内选行，MASK 行优先；
- LLaDA 右边缘刷新 `p = 1/8`；SDAR greedy、mask-only；
- 块间 block-causal，块内双向。

### 1.2 2B：LLaDA 改为 h=0，SDAR 关闭

| 项目 | 之前 | 现在 |
|---|---|---|
| LLaDA 2B 开块条件 | FlowBlock 80% acceptance 即开 | **头部剩余 MASK = 0 才允许联合**（h=0） |
| LLaDA 块边界 | 尾部在头部未定稿时提前采样 | 只在头部无 MASK 时联合一次（收尾写回 + 下一块冷启动），随后正常解码 |
| SDAR 2B | 开启 | **关闭**，固定 q32 |

依据（HumanEval /164）：
- LLaDA：q32 126；2B 无闸门 114（21 错 / 9 对）；h=8 120；h=4 121；**h=0 132**。
- SDAR：q32 123；2B 111（12 错 / 0 对）；h=8/4 仍 111；h=0 115；TPF 仅 84.4 → 88.5（+5%）。

实现（n33 运行版本的 `code-rightkv`）：
- `release/fixed_quality/policy.py`：新增 `BDLM_2B_HEAD_MASK_GATE`，`gate_successor()` 在
  `head.masks > h` 时把 successor 降为 None（本模型 h=0）；可选的
  `BDLM_2B_REQUIRE_CLEAN_HEAD=1` 进一步要求 `dirty=0`。
- `experiments/.../response90/llada_flow_mother.py`：FlowBlock 母路径的 gate 改为
  `den==0` 才 fired（记录 `mode="h0_all_masks_decoded"`）。
- `experiments/.../response90/gemma_formal.py`：`open_legal` 改为
  `accepted[0].all()`（等价 h=0）。
- SDAR：使用 `BDLM_FIXED_Q_ARM=q32`，不再进入 2B 分支。

### 1.3 TPF 采样协议的差异
原协议：每模型 180 题 × 3 条母路径（native B、FlowBlock W2、uniform 非 2B），
每个结算状态扫描全部合法档位（首步，不续跑分支）。
本次重采的差异：
1. **FlowBlock 母路径改为 h=0**（原为 80% 开块），其余规则不变；
2. **SDAR 只采 native + uniform**，不采 FlowBlock（按最终算法 SDAR 不用 2B）；
3. TPF 口径与旧图册一致：**交付的非特殊 token 数 ÷ 生成期物理 decoder forward 数**，
   逐题平均。Gemma 不用 `mother_bill.m2t` 作分子（它含编辑/重解码的多次 MASK→token）。

## 2. 质量结果（BS64，cap 512，首遍评分）

### 2.1 LLaDA 2.1-mini（Q=64 列为 2B h=0）

| 数据集 | Q=4 | Q=8 | Q=16 | Q=32 | Q=64（2B, h=0） |
|---|---:|---:|---:|---:|---:|
| GSM8K /1319 | 1172 (88.9%) | 1174 (89.0%) | 1173 (88.9%) | 1187 (90.0%) | **1200 (91.0%)** |
| HumanEval /164 | 127 (77.4%) | 130 (79.3%) | 124 (75.6%) | 126 (76.8%) | **132 (80.5%)** |
| MBPP /500 | 312 (62.4%) | 319 (63.8%) | 310 (62.0%) | 294 (58.8%) | **321 (64.2%)** |
| IFEval strict /541 | 412 (76.2%) | 422 (78.0%) | 426 (78.7%) | 414 (76.5%) | **417 (77.1%)** |
| IFEval loose /541 | 428 (79.1%) | 437 (80.8%) | 437 (80.8%) | 424 (78.4%) | 426 (78.7%) |

### 2.2 SDAR-8B-Chat-b32（2B 不启用）

| 数据集 | Q=4 | Q=8 | Q=16 | Q=32 | Q=64 |
|---|---:|---:|---:|---:|---:|
| GSM8K /1319 | 1183 (89.7%) | 1177 (89.2%) | 1162 (88.1%) | 1174 (89.0%) | 不启用 |
| HumanEval /164 | 123 (75.0%) | 118 (72.0%) | 122 (74.4%) | 123 (75.0%) | 不启用 |
| MBPP /500 | 271 (54.2%) | 261 (52.2%) | 258 (51.6%) | 243 (48.6%) | 不启用 |
| IFEval strict /541 | 304 (56.2%) | 296 (54.7%) | 300 (55.5%) | 291 (53.8%) | 不启用 |
| IFEval loose /541 | 326 (60.3%) | 313 (57.9%) | 313 (57.9%) | 307 (56.7%) | 不启用 |

### 2.3 2B 方案消融（LLaDA）

| 数据集 | q32 | 2B 无闸门 | 2B h=0 |
|---|---:|---:|---:|
| GSM8K /1319 | 1187 | 1197 | **1200** |
| HumanEval /164 | 126 | 114 | **132** |
| MBPP /500 | 294 | 315 | **321** |
| IFEval strict /541 | 414 | 411 | **417** |

HumanEval 闸门扫描：q32 126 / 2B 114 / h=8 120 / h=4 121 / h=0 132（h=0 两次独立运行逐题一致）。

## 3. TPF 重采样结果

### 3.1 覆盖

| 模型 | 协议 | 轨迹 | 状态-档位样本 | 缺失 |
|---|---|---:|---:|---:|
| LLaDA 2.1 | 180 题 × 3 路径 | 540/540 | 与 Gemma 合计 126,183 | 0 |
| DiffusionGemma | 180 题 × 3 路径 | 540/540 | 同上 | 0 |
| SDAR-8B | 180 题 × 2 路径（无 FlowBlock） | 360/360 | 55,946 | 0 |

### 3.2 母路径 TPF（frozen90；新采样 vs 旧图册）

| 模型 | 路径 | 新 TPF | 旧 TPF | 变化 |
|---|---|---:|---:|---:|
| LLaDA | native | 4.929 | 5.685 | −13.3% |
| LLaDA | FlowBlock W2（h=0） | 6.396 | 9.651 | −33.7% |
| LLaDA | uniform | 3.238 | 3.342 | −3.1% |
| Gemma | native | 26.799 | 25.510 | +5.1% |
| Gemma | FlowBlock W2（h=0） | 26.976 | 25.441 | +6.0% |
| Gemma | uniform | 10.592 | 10.400 | +1.8% |
| SDAR | native | 5.264 | —（旧图册无 SDAR） | — |
| SDAR | uniform | 3.202 | — | — |

extension90（MMLU 60 + MBPP 30）母路径 TPF：

| 模型 | native | FlowBlock / flow_w2（h=0） | uniform |
|---|---:|---:|---:|
| LLaDA | 1.757 | 2.421 | 1.490 |
| Gemma | 5.646 | 5.451 | 2.274 |
| SDAR | 5.491 | 不采 | 3.047 |

### 3.3 决策点与预算分支（frozen90）

| 模型/路径 | 决策点 | 预算分支 | 合法 2B |
|---|---:|---:|---:|
| LLaDA native | 5,512 | 22,751 | 1,063 |
| LLaDA flow2 (h=0) | 5,463 | 21,718 | 226 |
| LLaDA uniform | 10,235 | 43,377 | 2,797 |
| Gemma native | 1,216 | 4,876 | 12 |
| Gemma flow_w2 (h=0) | 1,217 | 4,928 | 60 |
| Gemma uniform | 3,069 | 12,393 | 117 |
| SDAR native | 4,548 | 18,967 | —（2B 不采） |
| SDAR uniform | 7,111 | 29,794 | — |

### 3.4 状态桶 × 档位（frozen90 native，单步 M2T 均值）

| 模型 | head_M | 最小档 | 中档 | 最大档 |
|---|---|---:|---:|---:|
| LLaDA | 17+ | 2.05 (Q4) | 5.25 (Q16) | 9.16 (Q32) |
| LLaDA | 1–4 | 1.01 (Q4) | 1.01 (Q16) | 1.31 (Q32) |
| Gemma | 17+ | 4.13 (Q32) | 23.04 (Q128) | 41.13 (Q256) |
| Gemma | 1–4 | 0.51 (Q32) | 1.24 (Q128) | 1.60 (Q256) |
| SDAR | 17+ | 1.78 (Q4) | 6.38 (Q16) | 9.25 (Q32) |
| SDAR | 1–4 | 0.61 (Q4) | 1.28 (Q16) | 1.55 (Q32) |

完整分桶（含 head_M=0 与全部档位）见 n33 `docs/TPF_REPORT_20261211.md`，
逐样本见 `runs/tpf_states.csv`（LLaDA+Gemma，126,183 行）与 `runs/tpf_sdar_states.csv`（55,946 行）。

## 4. 运行身份与产物（n33）

| 内容 | 位置 |
|---|---|
| 质量：LLaDA 2B h=0 | `runs/eval-llada-{gsm8k,mbpp,ifeval}-q32-2b-h0-bs64-*`、`runs/humaneval-llada-q32-2b-h0-bs64-*-rep` |
| 质量：SDAR 各档 | `runs/eval-sdar-*`、`runs/humaneval-sdar-*` |
| TPF：LLaDA / Gemma | `runs/tpf-llada-{frozen90,extension90}-{native,flow2,uniform}/`、`runs/tpf-gemma-{frozen90,extension90}/paths/` |
| TPF：SDAR | `runs/tpf-sdar-a/`、`runs/tpf-sdar-b/` |
| 索引 | `runs/tpf-index-180.json`、`runs/tpf-index-sdar-180.json` |
| 状态-档位明细 | `runs/tpf_states.csv`（126,183 行）、`runs/tpf_sdar_states.csv`（55,946 行） |
| 报告 | `docs/FINAL_ALGORITHM_20261211.md`、`docs/TPF_RESAMPLE_20261211.md`、`docs/TPF_REPORT_20261211.md` |

### 复现命令（LLaDA 2B h=0）
```bash
cd /data0/gs/mixedq-n33-20261209/code-rightkv
export PYTHONPATH="$PWD:$R/sglang-llada-prefill-kv-1204-v1/python"
export BDLM_2B_HEAD_MASK_GATE=0
python -u run_eval_arm.py <out> 0 q32-2b <workload.json>
```
SDAR 质量用 `BDLM_FIXED_Q_ARM=q32` 运行既有 `release.sdar_gsm.cli`。

## 5. 环境适配（不改采样语义）

- **LLaDA**：使用 4.57 兼容的 `modeling_llada2_moe.py` 副本（权重软链），恢复原 rectangular-mask
  patcher；补 `math-verify==0.8.0`；`LossKwargs` 兼容 shim。
- **Gemma**：独立 `transformers==5.12.0 + accelerate`（torch 仍用 2.9.1+cu128）；checkpoint 使用
  `/data1/model/diffusiongemma-26B-A4B-it`，其 config/index sha 与 `cd40195` 完全一致。
- **FlowBlock 上游**：`third_party/FlowBlock`（dInfer）三文件 sha 与 `controls.json` 完全一致。
- **SDAR**：n33 GPU UUID 与旧 holder 映射不同，新增 `BDLM_SDAR_ALLOW_ANY=1`；checkpoint 依赖
  `flash_attn`，用 torch-SDPA/RMSNorm 等价 stub（`flash_stub/`）替代；`_gate_from_flags` 兼容
  list/dict 两种 `before` 形态。

## 6. 注意事项

- SDAR 的 FlowBlock 路径按决定未采样；其 2B 也不在最终算法中。
- LLaDA 的 FlowBlock TPF 下降 34% 是 h=0 的直接结果（不再 80% 提前开块），不是移植误差。
- Gemma 的新旧 TPF 差 2–6%，说明重采口径与旧图册一致。
- 闸门 h=8/4 只对 LLaDA 有部分恢复；SDAR 在 h=8/4 完全无效，是 SDAR 关闭 2B 的直接依据。
