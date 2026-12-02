# SGLang 融合 MoE 的完整前向测试

Gemma 的原路径在每个 decoder 层按请求和 canvas 分别调用 Transformers experts。
这会让一次已打包的 attention forward 仍触发多次专家计算。对照使用三个实现。

| 实现 | 物理专家调用 |
| --- | --- |
| Transformers 分 canvas | 每层每组一次 |
| Transformers 整批 | 每层一次 |
| SGLang fused experts | 每层一次，由原生融合路径完成专家重排、两次 GEMM、激活和加权归并 |

SGLang 路径复用原有 BF16 experts 权重和 Gemma router 给出的 top-8 ID 与权重。
局部补丁为 pinned SGLang 融合路径接入已有的 CUDA tanh GELU 算子，符合 checkpoint
的 `gelu_pytorch_tanh`。服务可通过 `BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh` 显式选择，
每个 decode 波记录实际 expert backend 和调用数。旧分组路径仍为默认。

## 同形状完整前向

每张卡 14 个配对形状，源于已封存的短且不等长的实际 HTTP 几何。每个方案两轮预热、
五轮随机交错计时，三臂使用相同输入、槽地址和 KV 快照。实算总 Q 从 123 到 3,114，
组可见 full K 从 117 到 963，含合法双块。两张卡各自做三臂配对，不能据此比较 FA2 和 FA3
跨卡的细微差距。

| Sliding 路由（full 固定 Triton） | 完整 forward P50 加速，融合相对分组 / 整批 HF | 回放墙钟 P50 加速，融合相对分组 / 整批 HF | 融合改变 top-1 |
| --- | ---: | ---: | ---: |
| FA2，H800-0 | 1.51× / 1.09× | 1.42× / 1.07× | 1,657 / 20,590（8.05%） |
| FA3，H800-4 | 1.51× / 1.09× | 1.43× / 1.07× | 1,596 / 20,590（7.75%） |

加速按每个同形状 P50 的比值取中位。在 H800-0、六请求、Q1,504 上，
完整 CUDA forward 是 **279.40 → 186.63 → 168.30 ms**，回放墙钟是
**318.81 → 225.59 → 207.35 ms**。30 层的专家调用从 240 次降到 30 次。
收益主要来自合并专家调用，融合在此基础上再加速。两张卡的 12 请求、
Q2,282 和 Q2,547 形状均出现融合回退，关闭了在所有负载下统一提速的结论。

整批 Transformers 相对分组路径，在每张卡的 20,590 个合成回放行上 top-1 都一致。
融合路径有上表的差异。这项比较属于固定状态的 logits 检查。正式模型质量按冻结题面
和 Transformers 原生推理评分。Fusion 的模型时间模型也需重新用 HTTP 计时校准。

逐形状的完整 forward、回放墙钟、logits 误差及原始文件 SHA-256 见
[84 行明细](gemma-moe-load.csv)。每形状的五次计时 P95 采用最近秩，因此等于该组最大值。
原始记录在 n164 的 `mixedq-srt-1201/moe-qualification-1203-v1/h{0,4}/gemma.jsonl`。

## 复现

在锁定 SGLang checkout 上用 `BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh`
运行 [prepare-upstream.sh](../../integrations/sglang/prepare-upstream.sh)，使其应用
补丁 0005。设置 `DECODER_COMPARE_GEMMA_MOE=1`、已验收的
`DECODER_PROFILE_TRACE`、`DECODER_BATCH_SIZES` 后，用
`MIXEDQ_ENTRY=tools.mixedq_decoder_grid` 调用占卡守护器的 `gemma` 项。
使用 `DECODER_GEMMA_MOE_LAYER_CHECK=1` 可增加三层同输入的专家误差检查，该检查在计时结束后执行。
