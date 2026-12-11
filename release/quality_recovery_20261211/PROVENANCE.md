# 2026-12-11 质量恢复与吞吐归档

[主 README、完整矩阵](../../README.md) · [离线 HTML](../../docs/quality-recovery-20261211.html) · [固定质量及 TPF 原始报告](../../docs/final-results-20261211.md)

| 数据 | 表 | 清单文件 SHA-256 |
|---|---|---|
| ShareGPT | [sharegpt.csv](sharegpt.csv) | `1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29` |
| WildChat-1M | [wildchat.csv](wildchat.csv) | `fe42f475ffcf1c51ab75c448ad4f24f75623bc569b5d0e64cc6f3d42e24c2cd2` |
| LongBench v1 | [longbench.csv](longbench.csv) | `f3a61322889c4726444b913c26885d5a309f336c1712146317ed797111cd9eff` |

三份 CSV 各有两模型 × 九档并发。每行记录 256 或 1,024 条实际完成请求的全局与 decode CUDA 吞吐，单位 tok/s。WildChat 与 LongBench 另列各臂的平均交付 token。WildChat 的历史原生全局补充列收录对齐的 15 档，空值表示对应历史点缺测或无法对齐。主列均有本次交付的实测回执。

## 清单与队列

主 README 的三臂同顺序规则按冻结样本 ID 与输入 token 验证。ShareGPT 前 256 条的 FOCUS 清单文件 SHA-256 为 `76b23c52b70218f5e6252f1c76e393929ebd603761f9c695ff4706f796ebb5d2`。全清单在 ShareGPT 工作区和 FOCUS 工作区文件 SHA-256 相同。可在授权工作区取得清单，公共归档存身份与统计。

WildChat-1M 用 shard 1。筛选英文、非 toxic、恰好两轮、纯文本，prompt 至少 60 字符、参考回复至少 200 字符，按 prompt 去重，两个 tokenizer 下的 prompt 均不超过 512 token，`Random(20261210).sample(1024)` 后保留抽样顺序。

LongBench v1 源归档 SHA-256 为 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`。按参考回复长度优先选取 GovReport、MultiNews、QMSum、VCSum 各 200 条，DuReader 130 条，SAMSum 94 条，再按带种子的哈希定序。使用官方任务格式，使用两个模型 chat template 分别核验；对长输入的上下文做首尾保留，将模板输入控制在 736 token 以内。两模型实测中位输入 735/718 token，裁剪前为 8150.5/8614。参考长度按两模型 tokenizer 的中位数为 130/147 token。统一 cap 512，按正常 EOS 结束。

## 对照复现

[FOCUS 协议和环境](../sharegpt_main_20261210/focus/PROTOCOL.md)给出 SGLangFOCUS 上游、模型对应 YAML 及计时方法。以下使用与已有 ShareGPT FOCUS 对照相同的前 256 条清单，使用空闲 GPU。`FOCUS_WORKSPACE` 包含固定的上游 checkout、venv 和脚本，`MANIFEST_SHA` 为表述的子集清单 SHA-256。

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" FOCUS_GPU_UUID="$GPU_UUID" FOCUS_GPU_INDEX="$GPU_INDEX" \
FOCUS_CLUSTER=n33 CUDA_HOME=/usr/local/cuda-12.6 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$FOCUS_WORKSPACE/venv/bin/python" \
  release/sharegpt_main_20261210/focus/focus_native_runner.py \
  --model llada --manifest "$SHAREGPT_256" --checkpoint "$LLADA_CHECKPOINT" \
  --focus-root "$FOCUS_WORKSPACE/FOCUS/SGLangFOCUS" \
  --algorithm-config "$FOCUS_WORKSPACE/FOCUS/SGLangFOCUS/configs/llada2_focus.yaml" \
  --batch 1 --max-total-tokens 16384 --output "$OUT" \
  --expected-manifest-sha256 "$MANIFEST_SHA"
```

原生 SGLang 的准备与调用见 [LLaDA runner](../llada_gsm/README.md) 和 [SDAR runner](../sdar_gsm/README.md)。下例复用已经准备好的原生 0.5.9 runtime 和 n164 holder，`SDAR_ROOT`、`SDAR_RUNTIME`、`SDAR_NATIVE_SOURCE` 及 LLaDA 的环境按各自 launcher 设置。若在 n33 跑，启动前按物理卡 UUID 核实空闲，用单卡普通进程执行相同 native bench CLI，不启动占卡器。

```bash
# n164 的 LLaDA 原生，8 档以下截前 256 条。
GSM_WORKLOAD="$MANIFEST" BDLM_SHAREGPT_PHASES=1 MIXEDQ_MEASUREMENT_COUNT=256 \
  MIXEDQ_WARMUP_COUNT=64 bash release/llada_gsm/native_lane.sh 0 "$OUT" 8

# n164 的 SDAR 原生，BS128 的 workspace 可在启动时扩大。
GSM_WORKLOAD="$MANIFEST" BDLM_SHAREGPT_PHASES=1 BDLM_KV_READ_POLICY=clean \
  SDAR_PAIRED_FIFO_KV_POOL=1 SGLANG_FLASHINFER_WORKSPACE_SIZE=2147483648 \
  bash release/sdar_gsm/run_gsm_native.sh 4 128 "$OUT"
```

正式 FOCUS 使用 upstream 自带的 BF16/FlashInfer 和 delayed cache，不加载本项目的 Mixed-Q 调度。LLaDA BS1 历史小池运行触发 DLLM partial-block KV 断言。本轮 ShareGPT 补测复用原 256 条、原 YAML、阈值和 0 预热，只扩大 KV 池为 16,384 行。WildChat/LongBench 的 LLaDA BS1 对照也记录了扩大池的配置。SDAR BS1 原回执已完整。 最新 ShareGPT LLaDA BS1 的 256 条回执含两项分母、交付 token、样本和算法配置指纹。 [补测回执](sharegpt-focus-llada-bs1-receipt.json)

## 运行来源与口径

最新 ShareGPT Mixed-Q 来自 2026-12-11 的复测。LLaDA 使用 n33 的 `sharegpt-1024-llada-20261211T140054-dRAM` 工作区，SDAR 使用 n164 的 `sharegpt-sdar-sweep-20261211T140212-A2hW` 工作区。ShareGPT FOCUS 的其余 17 个点复用已核对的上游原始回执，原生大档使用已对齐的原生记录。2026-12-10 的数据独立保存在 [ShareGPT 历史发布](../sharegpt_main_20261210/)。

WildChat 与 LongBench 的本轮工作区分别为 `wildchat-mq-refresh-20261211` 和 `longbench-1024-20261211`。WildChat 复用 16 个已对齐的 FOCUS 点，两个 BS1 在同口径补测。LongBench 三臂均按新清单运行。两套数据所有原生点重测获得 decode CUDA。SDAR 原生 BS32、128 和 256 分流到 n33，128 和 256 用 2 GiB FlashInfer workspace，32 用上游默认。n164 两卡运行完后恢复 holder，n33 实验进程跑完即释放。

速度矩阵描述实测时的冻结源码与输入，发布入口将等价配置写成可运行命令。LLaDA 使用 h=0、180 题 Atlas 和稠密 TimeDB。SDAR 使用单块、mask-only、0% 余量与原提交的校验过的 gains/time 输入。关键源文件在计时工作区的 SHA-256 如下，可与归档回执独立对照。

| 模型 | 计时工作区文件 | SHA-256 |
|---|---|---|
| LLaDA | tools/mixedq_scheduler32.py | 9d39b4feae98042c6819f3dd94d69ede9907ef7e33345e860c222cec7a8ed9e9 |
| LLaDA | bdlm_serving/runtime/mixedq_request_srt.py | 565bc01eef2b625779f4d8c878cf47546cb723bdb8202fb87ec70fb4b53de9fb |
| LLaDA | bdlm_serving/runtime/mixedq_quote_state.cc | f764272ed47f4746cba4e1b40e87d3c2373d99f2e7c991190a2a26f83bc97bba |
| SDAR | release/sdar_gsm/runner_mixedq.py | 3ebfcd82e6964117ce4c25d145af96f598c7cd97112f10606be7088c5873f9ed |
| SDAR | experiments/sdar-serving/atlas_sampler.py | cb9cb60c512a6468146d40468d07ca3c094f2ace3386566c2767e92d0bb711c5 |
| SDAR | experiments/sdar-serving/srt_wave.py | cba88b1bf2fc3ab2cf01096a5cbf5d3f1fa5dcc2cbaf46ad521b63a71a5713cb |

LLaDA 小 Q 右 KV 刷新、h=0 与定价修订的提交在此分支的实验历史中，SDAR 实测运行包含单块及主机侧快路径补丁。旧硬件及运行库的比值可再看全局墙钟。CUDA 事件统计包含含 decode 的 mixed forward，事件边界会随实现而异。质量恢复评分另外跑固定预算和完整题集，吞吐三套语料只计速度和输出长度，质量结果记录见[主 README](../../README.md#质量结果)。
