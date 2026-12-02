# DiffusionGemma 26B / B=256 首个实 GPU 参照

**状态：** 已在 n164 GPU0 跑通真实 frozen HF encoder+decoder 的 B=256
forward，以及仓库既有 `CanvasProjector`/`WaveKV` 选行路径。它是 SGLang 的
数值 oracle 和语义参照，**不是 SGLang `ModelRunner`/`ForwardBatch` forward**。

## 原始证据

| 项目 | 路径 |
|---|---|
| 最终精度/计时 run | `/data1/project_data/gx-erqw-20261123/results/mixedq-gemma-reference-1202-v1/gemma-b256-h0-v1/H0/run6` |
| 同目录 compact | `run6/gemma.compact.json` |
| SGLang 单层后端 probe | `/data1/project_data/gx-erqw-20261123/results/mixedq-gemma-reference-1202-v1/gemma-b256-h0-v1/H0/sglang-probe2` |
| 本地 compact 副本 | [`gemma-reference-2026-12-02.json`](gemma-reference-2026-12-02.json) |
| 本地 probe 副本 | [`gemma-sglang-probe-2026-12-02.json`](gemma-sglang-probe-2026-12-02.json) |

最终 run：

| 字段 | 值 |
|---|---|
| receipt SHA-256 | `a001cc93ceb4b46b2e614d16c61d14c44c5f19b4dd8c15beee345ef33d02d475` |
| checkpoint config SHA-256 | `13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506` |
| GPU | `NVIDIA H800 PCIe`，UUID `ceadb3cd-e63f-1446-a2d5-a291144f8efb` |
| prompt | `Explain in one sentence why the sky is blue.`，19 tokens，SHA-256 `c9784bd8e237eac70bba14bdf8fe80ac70c0cb7e13262a0a58bce1c2064ff5df` |
| canvas seed / SHA-256 | `20261202` / `76b967a592c619afab2ffc9f93270d6f10dcafe7bf37770e971a160558785111` |
| torch / transformers | `2.9.0+cu128` / `5.12.0` |
| load / peak allocated | `33.93 s` / `53,174 MiB` |
| 运行前 GPU0 | holder 单进程，17,020 MiB，64,087 MiB free |
| 运行后 | 共享 `tools/mixedq_h800_screen.sh` 已恢复 holder；GPU4 未触碰 |

## 这次到底跑了什么

1. **dense native**：真实 `DiffusionGemmaForBlockDiffusion` 对完整 256 行 canvas
   做 decoder forward。mask 走冻结生成路径（2-D all-True 被 shortcut 为 `None`）。
2. **dense masked（对照）**：同一 dense forward，显式 4-D all-True mask，强制
   SDPA math 路径。它只用于说明 kernel 路径差异，不是主 oracle。
3. **sparse full 256**：既有 `CanvasProjector` + `WaveKV`，冷启动写满 256 行。
   对 all-True live mask 做了**不改变可见性**的 shortcut：丢弃 all-True mask，
   回到 native GQA 路径；含 False 的 mask 保留。
4. **all-resident q=128/64/32**：先用同一 bank 全量 bootstrap 256 行，再只重写
   选中行；这是“已常驻 + 部分 dirty 写回”的真实选行路径。
5. **cold subset q=128**：不复用 resident，直接只投影 128 行；U holes 缺席，
   仅作为语义边界记录，不作为 dense 对拍失败。
6. **重复性**：dense native 重复一次；q64 选行重复一次。
7. **SGLang probe**：单独进程验证 pinned SGLang
   `extend_attention_fwd_unified` 能否在真实 Gemma 层几何上运行；不加载权重，
   不是模型 forward。

## 精度结果

`top1` 是选中行 argmax token 一致率；`top5` 是每行两个 top-5 集合的重合数
（满分 5）。`max/mean` 是 logits 的绝对误差；`exact` 是逐元素 bitwise 相等比例。

| 对比 | q | top1 | top5/5 | max abs | mean abs | exact | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| sparse full vs dense native | 256 | 1.000 | 5.000 | 0.000 | 0.000 | 1.000 | 严格过门 |
| dense native repeat | 256 | 1.000 | 5.000 | 0.000 | 0.000 | 1.000 | 确定性过门 |
| all-resident q128 vs dense native | 128 | 1.000 | 4.188 | 8.746 | 0.472 | 0.021 | top1/top5 过门；logits 非 bitwise |
| all-resident q64 vs dense native | 64 | 1.000 | 4.375 | 9.493 | 0.464 | 0.032 | top1/top5 过门；logits 非 bitwise |
| all-resident q32 vs dense native | 32 | 1.000 | 4.750 | 4.832 | 0.196 | 0.067 | top1/top5 过门；logits 非 bitwise |
| q64 repeat | 64 | 1.000 | 5.000 | 0.000 | 0.000 | 1.000 | 同形状确定性过门 |
| cold U-hole q128 vs dense native | 128 | 0.898 | 2.727 | 23.799 | 1.752 | 0.004 | 语义不同，不是 parity gate |
| dense masked vs dense native | 256 | 0.980 | 3.754 | 13.032 | 0.838 | 0.009 | kernel path 对照，不是 gate |

关键判断：

- **full 256 选行路径与 dense native 完全 bitwise 相等**（`max/mean = 0`，
  `exact = 1`）。这说明 256 行全部 live 时，`CanvasProjector`/`WaveKV` 的
  选行、写入、常驻复用和可见集合没有改变真实语义。
- **q<256 的选行路径 top1 全部一致，top5 重合 4.19–4.75/5，但 logits 不是
  bitwise 相等**。此处 KV 已建齐；同形状 Q64 的两次输出逐值相同。跨形状差异与
  BF16 计算路径变化相容，但重复实验不能把原因唯一归结到 attention、GEMM 或
  MoE 的某一项，也不能保证其它输入的 top-1 一致。
- **cold subset 与 dense 不等是预期语义**。U holes 不补零、不投影；把 cold
  选行结果与 dense all-row 对比才是错误参照。
- **dense masked 与 dense native 的 13.0 max 差异**说明即使数学可见性相同，
  SDPA math path 与 native GQA/Flash path 也不能混作同一数值参照。这正是
  之前“显式 all-True mask”会把 q128 结果伪装成 exact 的原因。

## 计时结果

同一 run6、同一 GPU、10 次 CUDA Event 中位数（3 次 warmup）。仅报告单请求
decoder forward；不含 encoder、调度、采样或质量评估。

| 路径 | median ms | p95 ms |
|---|---:|---:|
| dense native B256 | 48.142 | 48.359 |
| dense masked B256（kernel 对照） | 48.445 | 49.129 |
| sparse full 256 | 60.669 | 61.988 |
| sparse q128 all-resident | 54.777 | 55.126 |
| sparse q64 all-resident | 52.192 | 52.524 |
| sparse q32 all-resident | 51.381 | 52.085 |

**这些数字不能读成“mixed 更快”。** 本实现的 sparse q<B 每次 forward 仍比
dense B 慢（51.4–54.8 ms vs 48.1 ms）。`WaveKV` gather 和选行控制都是可能的
开销来源；未做分项归因。q<B 是更少实际 Q，不是同一总 Q 的均匀/混合对照。

## SGLang 单层后端 probe

真实层几何、随机 BF16 Q/K/V、prefix 64、canvas 256；比较 pinned SGLang
`extend_attention_fwd_unified` 与 PyTorch SDPA：

| 层型 | head dim | Q/KV heads | max abs | mean abs | cosine | exact | gate |
|---|---:|---|---:|---:|---:|---:|---|
| full | 512 | 16 / 2 | 0.015625 | 5.72e-5 | 0.99999982 | 0.962 | pass |
| sliding | 256 | 16 / 8 | 0.015625 | 6.51e-5 | 0.99999988 | 0.956 | pass |

结论：**SGLang 的 unified-extend Triton kernel 在两类真实 Gemma 层几何上可复用，
单层数值与 SDPA 一致。** 但 pinned SGLang 仍没有 `DiffusionGemma` 模型 entry
（`diffusion_gemma_entry=false`），所以 `execution_ok=false`；这不是
SGLang 模型 forward，也不能据此宣称 SGLang 能执行 Gemma。

环境注记：第一次 probe（`H0/sglang-probe1/`）用基础 venv，SGLang import 因缺
`IPython` 失败，已原样保留；
第二个 probe 改用 `/data1/project_data/gx-loopep-20261119/fastenv/bin/python`，
才得到上表。该失败不是 kernel 不可用。

## 对共同决策题的判断

**可信的均匀饱和/混合计时参照必须同时固定：**

1. `n` 与总实际 Q `S=sum(r_i)`；
2. 每请求 live KV 集合、U/D/M 状态和本轮写入/dirty 集合；
3. 每层 encoder prefix 长度、sliding/full 层型与可见范围；
4. physical Q 形状对应的 attention/linear kernel 路径；
5. 输出边界与 F/Q 计费口径。

只改变 Q 在请求间的分配，才是 uniform vs mixed 的计时对照。不能用
“sparse q<B vs dense B”代替；两者物理 Q、kernel 路径和 BF16 累加顺序都不同。
数值精度应分两层：

- **同形状重复**要求 bitwise（这里 dense repeat 和 q64 repeat 都是 1.0）；
- **跨形状**用 top1/top5 和校准后的 BF16 误差带，不要求 bitwise。

## 过门范围

| 项目 | 结果 |
|---|---|
| 真实 frozen HF encoder+decoder B=256 on GPU0 | 通过 |
| full 256 sparse vs dense native | **bitwise 通过** |
| dense repeat / q64 repeat | **bitwise 通过** |
| q128/q64/q32 选行 top1 | **1.0 通过** |
| q128/q64/q32 选行 top5 | **4.19–4.75/5 通过** |
| q128/q64/q32 logits vs dense B | **未过 bitwise 门；形状相关 BF16，不冒充语义失败** |
| cold U-hole vs dense | **不作为 parity 门** |
| SGLang full/sliding 单层 kernel | **通过** |
| SGLang 完整 Gemma forward | **阻塞：无模型 entry** |
| uniform vs mixed 速度结论 | **未测，不得从本表推导** |
| 多请求 packed forward / TPF / 质量 | **未测** |

## 复现

只保留一个入口 `tools.mixedq_gemma_reference`；holder 管理由共享
`tools/mixedq_h800_screen.sh` 负责，没有第二套 guard。

```bash
cd /data1/project_data/gx-erqw-20261123/results/mixedq-gemma-reference-1202-v1/gemma-b256-h0-v1/source

MIXEDQ_PY=/data1/project_data/gx-erqw-20261123/runtime/venv/bin/python \
RESULT_DIR=/data1/project_data/gx-erqw-20261123/results/mixedq-gemma-reference-1202-v1/gemma-b256-h0-v1/H0/run7 \
GPU=0 \
MIXEDQ_ENTRY=tools.mixedq_gemma_reference \
BACKEND_TIMEOUT=1800 \
CHECKPOINT=/data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195 \
PYTHONPATH=/data1/project_data/gx-erqw-20261123/runtime/diffusiongemma-native-20261125/deps \
HF_HOME=/data1/project_data/gx-erqw-20261123/runtime/hf-cache \
bash tools/mixedq_h800_screen.sh gemma
```

SGLang 单层 probe 用同一入口和共享脚本：

```bash
MIXEDQ_PY=/data1/project_data/gx-loopep-20261119/fastenv/bin/python \
RESULT_DIR=.../H0/sglang-probe3 \
GPU=0 \
MIXEDQ_ENTRY=tools.mixedq_gemma_reference \
CHECKPOINT=/data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195 \
PYTHONPATH=/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/sglang-pinned/python:/data1/project_data/gx-erqw-20261123/runtime/diffusiongemma-native-20261125/deps \
bash tools/mixedq_h800_screen.sh sglang-probe
```

## 明确不宣称

- 不是 SGLang `ModelRunner`/`ForwardBatch` forward；
- 不是 uniform-vs-mixed 速度结果；
- 不是生成质量、TPF、EOS 或任务正确率结果；
- 不是 cold U-hole 与 dense 的等值声明；
- 不是多请求 packed forward 结果；
- 不接触 GPU4。

## 新增：外部模型入口在 H800-0 上的短上下文验证

本次给固定版 SGLang 注册了真实的 DiffusionGemma 类，并检查其原生模型解析器
`get_model_architecture()` 返回该类，而非因果语言模型 fallback。入口通过
Transformers 加载原始 BF16 权重，显式编码文本和计算指定 canvas 行。
**尚未实现 `ModelRunner.forward(ForwardBatch)`；以下不是 SGLang 全模型速度或生成质量。**

在一条 15-token prompt 上，固定随机 canvas、权重和输入，先做正常 Transformers
全块 SDPA forward，再在外部入口依次执行 Q256→128→64→32，复用同一块的
canvas KV，不采样、不更改 token。以下误差均相对原生 Q256 对应行。两次实验均核查：
每步实际经过 30 层；独立编码的原生 encoder KV 与入口的 KV 在各步前后完全相等。

| 实际 Q | 保留全真 mask：top1 相同 / 行数 | 省略全真 mask：top1 相同 / 行数 | 最大绝对误差（前→后） |
|---:|---:|---:|---:|
| 256 | 254/256 | 256/256 | 12.438 → 0 |
| 128 | 128/128 | 128/128 | 12.438 → 9.228 |
| 64 | 64/64 | 64/64 | 8.962 → 6.916 |
| 32 | 32/32 | 32/32 | 9.351 → 6.640 |

修正不改变可见 token：动态缓存按层裁剪前缀后，只在生成的 mask 确实全真时
采用 native 的无显式 mask 表示；有任何不可见项时保留 mask。Q256 在该样例
实现全 logits 精确复现，稀疏 Q 仅 top1 相同。这里没有验证跨块 Q512、
批内多请求或端到端质量。其他算子的 FP32 诊断不充当模型精度基线。

命令：在 `tools/mixedq_h800_screen.sh` 下用 `tools.mixedq_gemma_reference registered-projection`。
进程启动前设置 `SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang` 和
`SGLANG_DISABLED_MODEL_ARCHS=test_hook,test_transport`。回执均在
`n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`：
`gemma-entry-h0-1796188853/registered-projection.json`
(`9fda71efb1fd78e09b97a4ef67e580ade0cfcac58a0a9656f06ef7288044210d`)；
`gemma-entry-shortcut-h0-1796189561/registered-projection.json`
(`4627c904ec966d73b9e9704caa1d0e8d10ee7dc9b1503aba8436f4a035a5cfe6`)。

**长前缀对照。** 同卡将文本延长至 1,163 token。每一轮逐层核查实际
encoder 读长度：滑窗层 1,023、全局层 1,163。两种 mask 表示下读长度不变。
先前只对短前缀生效的版本在 Q256 的回归检查失败；动态缓存全真 mask 快捷路径
通过长前缀和短前缀两个 Q256 回归检查。各档仍使用同一个不变的 canvas，
不是四次独立的完整生成。

| Q | 长前缀 top1 相同行数（修正前→后） | 最大绝对误差（修正前→后） |
|---:|---:|---:|
| 256 | 252→256 | 12.658→0 |
| 128 | 125→128 | 11.590→5.892 |
| 64 | 63→64 | 10.834→4.053 |
| 32 | 31→32 | 10.075→4.131 |

首次失败保存在 `gemma-entry-long-h0-1796190316/`。最终回执在同一集群根目录下的
`gemma-entry-dynamic-h0-1796190711/`：
`registered-projection-long.json` (`352fe28bf56cc0453b3824e491f4ea7ad4390ac117ff35479713fe59d184265b`)
及 `registered-projection.json` (`43d093dfb960ba69d46e70259b11a5f4810668c1cdc3f7de938e137a4bcebee9`)。

## 多请求：一次 decoder forward 的数据隔离与块间方向

H800-0，真实 checkpoint。每轮把选中的行按请求和可见范围分组，在同一次
decoder 调用内完成全部线性层、MoE 和输出投影；30 层 attention 均调用 SGLang
Triton，按每层可见物理槽读取 encoder 与 canvas KV。选中的位置原址写回，
其余有效位置驻留。这里仍由 HF 承载 decoder 模型，不是由线上 SGLang
`ModelRunner` 承载的请求生命周期。没有对这个探针计时。

| 测试 | 实际工作 | 观察 |
|---|---|---|
| 两个请求，两轮选行 | 前缀 15/18；首轮按 B64、A32 排列，次轮按 A32、B64 排列；次轮改写重叠行，保留未选中的有效行并引入新行 | 只扰动 B，两轮 A 均全 logits 逐位不变，B 两轮均改变 |
| 串行对照 | 相同输入、选行和历史 canvas，分别走两个独立 HF 选行 forward | 首轮 A、B 各有 30/32、54/64 行 top1 相同；次轮 32/32、64/64。不是端到端正确率，尚未隔离 attention 更换与批形状各自贡献 |
| 五请求同时执行 | Q32、64、128、256、512，总 Q992；最后一档分成两个 256 行组 | 仅改最后一个请求的后块，其前块和其余请求的 logits 均逐位不变；改前块时该请求的前后块均变，其余四个请求不变 |

复现：`tools.mixedq_gemma_packed_check` 的 `packed` 与 `packed-five`，沿用
`registered-projection` 的 checkpoint、注册包和受控启动环境。2B 请求用的
是已开启后块的测试状态，未在本实验里触发开块、推进 sampler 或生成至 EOS。
原始数值只保存在 n164 的上述根目录：
`gemma-packed-two-h0-1796193906/packed.json`
(`6383a03708f2d07d37b53c7af15a7197723af9a96ab5ddd5e0e20f36e9e0c314`)；
`gemma-packed-five-h0-1796194305/packed-five.json`
(`821e5d92ea9dd97ee454c08f19b37ef5a3a71099b4c8effe9805f0d46aebf767`)。
