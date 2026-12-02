# DiffusionGemma 26B：从 Transformers 精度基线到 SGLang 运行时

前半部分记录 n164 H800-0 上的 Transformers 精度基线；文末是
[真实 SGLang runner 的五档组批验证](#sglang-modelrunner两轮-kv-复用和五档组批)和
[把 Q256 runner 接进原生采样器的结果](#q256从-prompt-到-eos)。两者的对照对象不同。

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
**这一节只测注册入口，不经过 `ModelRunner.forward(ForwardBatch)`。真实 runner 验收见文末。**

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

### 首轮分歧来自换 attention，还是来自组批？

在同一张 H800-0、相同权重、同一对请求、同样的 encoder KV、canvas 和两轮选行上，
交叉测试两个变量：decoder 按请求串行或打包，以及 attention 用 Transformers SDPA
或 SGLang Triton。SDPA 对每个可见性组读取与 Triton 相同的物理槽。
下表分母是匹配的 **Q 行**，分子是与串行 Transformers 选行参考 top-1 相同的行数。
四种测试都不是完整生成，也不用于测速。

| decoder 组织 | attention | 首轮（Q32 + Q64） | 次轮（Q32 + Q64） |
|---|---|---:|---:|
| 串行 | Transformers SDPA | 96/96 | 96/96 |
| 打包 | Transformers SDPA | 89/96 | 96/96 |
| 串行 | SGLang Triton | 85/96 | 96/96 |
| 打包 | SGLang Triton | 84/96 | 96/96 |

仅串行 SDPA 的两轮**所有 logits**均与参考逐位相等。只改组批，首轮就有
7 行改变 top-1；只换算子也有 11 行改变。两者同时改时有 12 行改变，不能把
前两个差值相加。直接比较两个打包后端有 11 行不同；同为 Triton、只改组批有
6 行不同。第二轮的 96/96 是在固定输入上重放的结果，不是说自由采样会自行回到相同轨迹。
这个实验能定位到两个独立因素，不能由此推出 90 题质量损失。

复现：`tools.mixedq_gemma_packed_check crossover`。逐行差异、平均和最大 logit
误差见 `gemma-packed-crossover-1796196573/crossover.json`
(`c9dca78969760cbc9e0617680b6edc418bc81ea55c025a106e4cac3d4b7a6ab7`)。

### SGLang ModelRunner：两轮 KV 复用和五档组批

2026-12-02，n164 H800-0，真实 BF16 checkpoint，Transformers 5.12.0，
SGLang `5c8bd8b51b53b9b39eb1edec582ee43b21002106`。专用的 TP1 eager
runner 加载 HF 权重；未覆盖 SGLang `ModelRunner.forward`。每轮构造真实
`DLLM_EXTEND` `ForwardBatch`，传入各请求的行、encoder KV 和组间可见性，
30 层 decoder attention 用 SGLang Triton。初始化的 `torch_native` 后端不参与这些 forward。

| 用例 | 实际 runner 调用 | 验收 |
|---|---:|---|
| 前缀 1,500 / 700，两个请求先按 Q64+32 再按 Q32+64 打包 | 2 次，各 96 Q | 次轮不重新导入 encoder KV。两轮 `[96,262144]` 全部 logits 均与独立 KV 存储的直接打包对照逐位相等 |
| 五请求 Q32/64/128/256/512；Q512 的前后块各一组 | 1 次，992 Q，6 个可见性组 | `[992,262144]` 全部 logits 同样逐位相等 |

这个对照只隔离 **接入 runner** 带来的差异，两端都用同一个 packed decoder 和
Triton。不能由此宣称与原生 Transformers 或 90 题质量等价。五档用例的后块
已经开启，不包含开块决策。未计时。首次两例均止于外部模型重复注册，未执行
forward；修正为仅 `gemma_entry` 导出 `EntryClass`，未修改精度标准或可见性。

复现入口：`integrations.sglang.gemma_runner_probe --case two-wave` 或
`--case all-tiers`，显式传本地 checkpoint、固定 SGLang checkout 及新输出文件；
H800 作业封装在 `tools/mixedq_h800_screen.sh`。失败日志 `gemma-runner-h0-1796196954/`；
成功回执 `gemma-runner-regfix-h0-1796197296/two-wave.json`
(`7d0b62e2fe31288e42601f5abcc5d80a80a15e6e0add26ba170af3fded81e610`)
与 `all-tiers.json` (`fd2f2717b2eeb8ef0dace0a9e8eb616e4d21da4d4cd3999a1bdad829177db517`)。

### Q256：从 prompt 到 EOS

同一张 H800-0、同一进程、同一权重、每题重置相同种子，分别执行未修改的
`Transformers.generate` 和只替换 decoder forward 的生成。在替换组中，每个
decoder 步骤都经过真正的 `ModelRunner.forward`；encoder、采样、下一轮
self-conditioning、去噪停止和 EOS 处理仍由 Transformers 执行。每次实算当前块
全部 256 行。两次运行串行，不是两请求组批，不用于测速。

| 短请求 | 前缀长度 | 原生 / runner 的 decoder 调用 | runner 实际总 Q（不含 prefill） | 生成结果 |
|---|---:|---:|---:|---|
| 法国首都 | 25 | 2 / 2 | 512 | 均到 EOS；交付的 token ID 逐个一致，答案 Paris |
| up 的反义词 | 41 | 3 / 3 | 768 | 均到 EOS；交付的 token ID 逐个一致，答案 down |

5 个 runner 调用中，两题第一轮没有 self-conditioning，随后 3 轮均收到原生采样器
返回的 logits。原始 stop trace、逐题 token ID 和 encoder/decoder 调用序列：
`gemma-generate-b-h0-1796197903/generate-b.json`
(`f936f631940f71e75cb0ac220639a164ac1d14ede126dbd634328cf634d44a37`)。
这不是小预算或 Q512 的生成回归，也没有验证 SGLang 原生服务调度器。

**Q256 顺序换块。** 在独立进程中请求逐行输出 1 至 300 的整数，生成上限设为
512。未改的 Transformers 和 runner 两端都实走两个 canvas，均因到达长度上限
而终止，没有提前 EOS，512 个后缀 token ID 全相等。原生 encoder 先处理 33 个
prompt token，首块提交后再处理 256 行。runner 侧第一块（前缀 33）用了 6 个
decoder forward，第二块（前缀 289）用了 4 个；两个块均只在首步导入 encoder KV。
总计 2,560 decoder Q，另外有 256 行生成阶段的 encoder 计算，prefill 33 行单列。
原生也用了 10 个 decoder forward。该结果验证了在保持 `generate` 提交语义时
增大 encoder 版本号、重新导入所需行的顺序换块路径。未测两个活动块同时去噪或
后块晋升，不能代替 Q512 的测试。

`integrations.sglang.gemma_runner_probe --case generate-epoch`；原始
`gemma-epoch-h0-1796198290/generate-epoch.json`
(`3d5d041f42f5c6de135a591bccf76d4c91d7f855a9bb2dc1e1233a12fed7dad9`)。

**接入长期服务前的约束：** 当前 runner 只接受显式标记的 TP1 eager batch；
stock scheduler 的请求页表和 attention metadata 没有接上。跨轮物理槽的活跃
所有者仍需调用方保证；若换了 encoder 内容但没有推进版本，旧槽不会自动失效。
一轮 forward 如果只写到部分层便失败，不能把这份 KV 用于后续请求；当前测试
进程遇错退出，没有实现服务级回滚。以上三条都不是可以靠数值误差容忍解决的问题。

### 冻结 Request 的五档串行对照

本节的对照是仓库冻结的 `CombinedRequest`，**不是**未修改的
`Transformers.generate`。同一题、checkpoint、种子 `20261202` 和生成上限 512；
保留原来的选行、采样、self-conditioning、验证、EOS 和 encoder 提交，只替换 decoder
投影。双块时每层专家仍分前后块两次执行。以下 F/Q 只计 decoder；prefill 不计，
生成阶段的 encoder 另列。轮次和 token 编号均从 1 起。

| 请求 | 名义预算 | 冻结 F / 实算 Q | SGLang F / 实算 Q | 两端 encoder F | 最终输出 | 首个事件不同的轮次 |
|---|---:|---:|---:|---:|---|---:|
| 法国首都 | 32 | 19 / 595 | 19 / 587 | 0 | 6 个 ID 全同，到 EOS | 15 |
| 法国首都 | 64 | 12 / 759 | 11 / 699 | 0 | 同上 | 3 |
| 法国首都 | 128 | 7 / 867 | 7 / 872 | 0 | 同上 | 3 |
| 法国首都 | 256 | 3 / 768 | 3 / 768 | 0 | 同上 | 无 |
| 法国首都 | 512 | 3 / 1536 | 3 / 1536 | 0 | 同上 | 1 |
| 逐行写整数 | 32 | 72 / 2252 | 71 / 2203 | 1 | 均到 cap，第 183 个 ID 首次不同 | 3 |
| 逐行写整数 | 64 | 102 / 6291 | 45 / 2770 | 1 | 均到 cap，第 207 个 ID 首次不同 | 1 |
| 逐行写整数 | 128 | 25 / 3002 | 26 / 3061 | 1 | 512 个 ID 全同，到 cap | 3 |
| 逐行写整数 | 512 | 10 / 4352 | 10 / 4352 | 1 | 512 个 ID 全同，到 cap | 1 |

短题每档答案相同，不代表轨迹相同。长题 Q64 的首次事件差异已在**第一块第一轮**出现；
冻结 / SGLang 分别在第 57 / 23 轮提交首块。换块不是触发首次分歧的原因。两端都在
第二块实际完成了计算；不能用这一题的轮数差推断吞吐改善或质量涨跌。

**Q512 的物理边界。** 冻结 v1 在剩余长度允许时即建立第二块，不等于按
FlowBlock 的开块信号授权。长题 7 次实算 512 行，首块提交时 encoder 多算
256 行，后块晋升并重新导入 encoder KV；最后 3 次实算 256 行。请求的名义
offer 始终是 512，不能将最后三轮各记作 512，也不能为让账单好看而捏造后块。
首次长题因 planner 拒绝 CLOSED + Q512 失败，保留在
`gemma-fixed-v1-h0-1796199241/fixed-promotion.log`。修复只改变物理计划；
输出行数与词表宽度均核对后才更新 request 的 KV 有效行清单。

原始证据在 n164 的 `runtime/mixedq-srt-1201/`：
`gemma-fixed-tailfix-h0-1796199709/fixed-five.json`
(`b9e2b36d44f94772a0253f358c38304b7d9f2d2da29f18be20407c67a714ec41`)、
同目录 `fixed-promotion.json`
(`9ff460ad340de67946b2365433f26438857773a41197e26c24a71ab19e102c11`)；
H800-4 `gemma-sparse-cross-h4-1796200345/fixed-sparse-cross.json`
(`1ffedcdeddf654dc0fb1daa16d1f18b095e60f73595c43fa0465f2dd87d9cad3`)。
三组均有配对的 token ID、逐轮选行、采样事件和独立 encoder 账单。

### 五个活跃请求共同生成

H800-0，五个不同 prompt、每请求相同 seed、cap 512。两臂都用相同的
SGLang runner、checkpoint 与冻结 v1；一臂逐请求执行，另一臂把仍未结束的
请求各推进一步，共用一次 decoder forward。每个请求保留自己的 RNG、
self-conditioning、encoder epoch 和互不重叠的槽。attention 按请求与前后块
可见性组批；各层用原生路由结果按同一顺序切分专家调用。

| 请求 | 名义 Q | 串行 decoder F / 实算 Q | 混合 decoder F / 实算 Q（该请求参与量） | 首次事件不同 | 生成 ID |
|---|---:|---:|---:|---:|---|
| 法国首都 | 32 | 19 / 587 | 19 / 598 | 第 15 轮 | 6 个全同，EOS |
| up 的反义词 | 64 | 11 / 703 | 13 / 791 | 第 3 轮 | 6 个全同，EOS |
| 2 加 2 | 128 | 7 / 881 | 6 / 708 | 第 1 轮 | 6 个全同，EOS |
| 雪的颜色 | 256 | 2 / 512 | 2 / 512 | 无 | 6 个全同，EOS |
| 逐行写整数 | 512 | 10 / 4352 | 9 / 4096 | 第 1 轮 | 512 个全同，cap |

首轮是同一个 `ModelRunner.forward` 的 992 Q，6 个实际组
`[32,64,128,256,256,256]`，30 层共 180 次专家调用。活跃请求数依次为
`5×2轮 → 4×4轮 → 3×3轮 → 2×4轮 → 1×6轮`。串行是 **49 次**
decoder 调用、7,035 行 Q；混合是 **19 次**、6,705 行 Q。各有一次生成阶段
encoder 调用，不在上述 decoder 数字中。**不能把 49/19 当作加速比。**
混合一侧第九轮后已不含长请求；没有让结束的请求用 padding 陪跑。

复现入口 `integrations.sglang.gemma_runner_probe --case cohort-five`；完整
回执 `gemma-live-five-h0-1796201260/cohort-five.json`
(`348e61f30cc7c41a72c061ae6c5f97fe85ed73700f6f3a6756fc2b41168d35d3`)。
此实现是单进程 TP1 eager 的固定 cohort，围绕冻结 `step()` 在投影处汇合；
没有热插新请求、没有接通 stock scheduler，也不是正式 90 题质量或吞吐基准。
目前证据使用全新请求标识。请求 ID/物理槽的生命周期不应跨进程或多批次重用并假定旧 KV 自动失效。

**同卡墙钟复测。** 同一模型进程、相同五条请求与各自预算、每轮使用独立请求
标识，两臂各预热一次后反转实测顺序。`perf_counter` 两端同步 CUDA，包含 prefill、
计划构造、decoder、采样与 encoder 提交，排除加载模型、tokenization 和网络。
这些是五个请求全部完成的时间，不是单步 kernel 时间或线上服务延迟。

| 执行方式 | 预热（不入统计） | 第一对（先混合） | 第二对（先串行） | 两次中位数 |
|---|---:|---:|---:|---:|
| 逐请求 | 23.316 s | 3.386 s | 3.395 s | 3.390 s |
| 活跃请求组批 | 17.820 s | 5.852 s | 9.570 s | 7.711 s |

混合两次都更慢，中位墙钟是串行的 **2.27 倍**；只有两对，不能估可靠的 P95。
每次复测的 F、实际 Q、输出长度均复现上表，所有输出 ID 也逐个复现。
两臂的生成工作量略有不同，故这不是严格同工作量的 attention 测试。
尚不能区分主机构建/同步、self-conditioning 的临时张量、专家分组以及实际 decoder
各占多少；下一步应拆时间，不应据此开发新 kernel 或宣称最终后端已定型。
`gemma-live-speed-h0-1796201862/cohort-speed.json`
(`a6883b3fe5f23ad936ccae994f849b29d60223fd6300fc0e16f254f63a5f374a`)。
# 补充：五请求混合执行慢在哪里？

无插桩的五题墙钟与新增的逐形状算子对照见[后端选型报告](backend-load.html)。另一次
Nsight Systems 采集使用相同五题，各臂预热一次，只采一轮混合和一轮串行；每臂末同步。

| 诊断区间（秒） | 混合 | 串行 |
|---|---:|---:|
| 整臂 NVTX 墙钟 | 8.736 | 4.900 |
| runner 主机区间（含内部调用） | 2.193 | 4.009 |
| sampler.consume 主机区间（含等待） | 5.353 | 0.167 |
| 全臂 GPU kernel 时间并集（不重计重叠） | 1.524 | 1.993 |

不要把这些行相加或用墙钟差反推纯 CPU 时间。采样区间长是应当验证的线索，不等于
已经定位到某个同步、内存拷贝或 sampler 算子。集群原始 trace
`gemma-stageprof-h0-1796203193/cohort-profile.nsys-rep` SHA-256
`b743f77fafbb834a2e851f1cff6c413b85e1ee73882c86050b9adbcd30b665eb`；
`integrations.sglang.gemma_profile` 从导出的 SQLite 归并上述区间。未插桩时间才用于测速。

**同一份 trace 重新按线程归因。** 混合 33 次采样的主机区间共 5,352.6 ms，其中
13 次 `cudaMalloc` 占 5,155.1 ms（96.3%），最长一次 933.1 ms。
同一区间的 `cudaStreamSynchronize` 合计 66.0 ms，串行为 80.2 ms。
串行 32 次采样中未捕获该区间内的 `cudaMalloc`。当前证据把长延迟定位到了
分配调用。触发分配的 Python 张量、分配大小及驱动等待来源仍需用分配器历史确认。
复算用 `python -m integrations.sglang.gemma_profile PATH.sqlite --sample-runtime`。

**首轮采样对拍（与延迟独立）。** 长枚举题 Q64，同初始 ID、同位置、同采样 RNG；
分别交换冻结版与 SRT 的 logits / RNG，原样回放均复现采样器实际结果。冻结版与 SRT
的 top-1 有 5/64 行不同，logit 最大绝对差 10.1692；随机采出的 token 有 9/64 行不同，
接受集合只差一个绝对位置 46。固定 logits 只交换这两份相同的 RNG，没有差异。
说明这个输入的首轮差异在送入采样器时已存在，不证明不同 logits 唯一由 attention 造成，
也不能外推整条轨迹。回执 `gemma-q64-draw-h4-1796203304/first-event.json` SHA-256
`7e1d5406459d2b79b4c15e1c7be7952a074df82408e0f363201728799d958f23`。
本次 GPU 使用的诊断模块 SHA-256 `1f50a3ffeaa9b92c8d7fdf7eacd844111ac871651125c593cdbc43916738f14a`；
归档脚本后又加了 FP32 类型断言、逐位相等检查与首个差异坐标字段，未当作新的 GPU 结果。
## 按层切换 attention 后端

H800-4 将 sliding 层选为 FA3，full 层选为 SGLang Triton。五档各一请求在一次
`ModelRunner.forward` 执行 992 行。Q512 的 Head、Tail 各占 256 行，遵循不同的
KV 可见范围。同样输入和后端的独立 KV bank 对拍中，完整 logits 逐位相同。
路由在启动时显式指定，默认两层型均为 Triton。

相同五题、每题固定预算、每臂预热一次。以下四次都包括 prefill、建计划、decoder、
采样和提交，排除权重加载和 tokenization。

| 执行方式 | 两次墙钟 (s) | Decoder 调用 | 实际 Q | 各请求 F（从 Q32 到 Q512） |
|---|---:|---:|---:|---|
| 混合 | 3.792 / 6.255 | 19 | 7,739 | 19 / 11 / 9 / 2 / 11 |
| 串行 | 3.436 / 3.430 | 51 | 7,220 | 19 / 13 / 6 / 2 / 11 |

五题输出长度在两臂均为 6、6、6、6、512，Q64 与 Q128 两题各差末尾一个
token（串行 106、混合 1），其余三题逐 token 一致。两臂各自的重复输出一致。
历史 Triton/Triton 数据来自 H800-0。换后端后的净变化仍需用同卡、同进程条件验证。
本组报告精确 ID 差异和墙钟。冻结评测集质量仍以 Transformers 原生输出为对照。

原始目录 `gemma-routed-h4-1796205446/`，`all-tiers.json` SHA-256
`0545ee0ad5b364e6fc9da2483c448c30e30a55955a92828242d0a52edbf813af`，
`cohort-speed.json` SHA-256 `8acd26cfadbcfdd54fcff1abbb6c89818c7e7405ddc5692cd23afa8f346ad161`。

**H800-0 同卡复跑。** 两个进程使用相同的五题、预算、随机种子和 Transformers 5.12.0。
Full 层均使用 Triton。进程内混合、串行各预热一次，随后按交错顺序计两轮。

| Sliding 后端 | 混合两轮 (s) | 串行两轮 (s) | 混合 F / Q | 串行 F / Q | 混合与串行逐 token 一致 |
|---|---:|---:|---:|---:|---:|
| Triton | 5.507 / 7.635 | 3.427 / 3.429 | 19 / 6,705 | 49 / 7,035 | 5/5 |
| FA2 | 4.419 / 5.277 | 3.274 / 3.282 | 17 / 6,760 | 47 / 6,892 | 3/5 |

FA2 进程内，Q64 和 Q256 的混合输出与串行各有一个 token ID 不同，输出长度相同。
每路由只有两对。FA2 的混合墙钟更短，但计算轨迹也发生变化，净算子贡献需用相同轨迹回放。
同路由混合仍慢于串行。两臂未插桩。

原始目录 `gemma-frozen-samecard-h0-1796212702-{sglang_triton,flashinfer_fa2}/`。
`cohort-speed.json` 的 SHA-256 分别为
`939fe24c510b4edf5f59844cd4d18221eaff35045c8ef10e973036e5b84e4409` 与
`906ebe3de1c51ccad2f73bd9abec2108f607ae573e84af63a9adf70c10e0f192`。
前一次启动 `gemma-frozen-samecard-h0-1796212573-*/` 因导入 Transformers 4.57.1
在启动检查处退出。使用已锁定的 5.12.0 依赖后重跑。
