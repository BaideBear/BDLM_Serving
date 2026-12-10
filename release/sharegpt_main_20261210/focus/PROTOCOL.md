# SGLangFOCUS 测试协议（对照臂）

本目录记录 **FOCUS 对照臂**的完整测法，确保任何人能按同样的方式复现，用于与 Mixed-Q 的主结果比较。

## 1. 用的是哪个 FOCUS

| 项 | 值 |
|---|---|
| 仓库 | `FOCUS`（双栈：`lmdeploy/` 与 `SGLangFOCUS/`），远端 `/data0/gs/FOCUS` |
| 使用路径 | **`FOCUS/SGLangFOCUS`**（SGLang 底座），HEAD `277f1d1 "Polish the SGLangFOCUS README"` |
| Python | venv, CPython 3.12.14 |
| 关键包 | torch 2.11.0+cu129, sglang 0.0.0.dev0（FOCUS 内置） |
| CUDA_HOME | /usr/local/cuda-12.6 |
| 工作区 | n33: `/home/gs/.local/share/focus-sharegpt-20261208` |
| 备注 | Optimus 才是 LMDeploy 底座；FOCUS 一直是 SGLang 版本 |

## 2. 启动参数（`focus_native_runner.py`）

```python
ServerArgs(
    model_path=...,                      # SDAR-8B-Chat-b32 / LLaDA2.1-mini
    trust_remote_code=True, dtype="bfloat16", tp_size=1,
    max_running_requests=BATCH,          # 并发档位 1..256
    max_total_tokens=BATCH * (prompt_token_max + 512),
    disable_radix_cache=True,
    random_seed=20261206,
    attention_backend="flashinfer",
    disable_cuda_graph=True,             # FOCUS 也是 eager
    dllm_algorithm="LowConfidence",
    dllm_enable_focus=True,
    dllm_enable_delayed_cache=True,
    dllm_algorithm_config="configs/sdar_focus_0p9.yaml",
    mem_fraction_static=0.8,
)
```

算法配置（[`sdar_focus_0p9.yaml`](sdar_focus_0p9.yaml)）：

```yaml
block_size: 32
threshold: 0.9
enable_delayed_cache: true
enable_focus: true
focus_alpha: 1.5
```

约束：**不改 FOCUS 源码**——只允许把解码阈值定为 0.9（与 Mixed-Q 对照）和按并发等比放大
`max_total_tokens`。LLaDA 沿用其原配置。

## 3. 工作负载

- 同一份 ShareGPT manifest（`samples_sha256=1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29`），
  1,024 条；FOCUS 的 BS≤8 档使用 256 条子集（`focus-256-*`）。
- 生成上限 512，prompt 走模型自己的 chat template。
- **FOCUS 不预热**；对照臂（Mixed-Q）预热过，这一点在报告里已注明。

## 4. 计时与指标

`phase_timing.py` 用 CUDA event 把每次 forward 归入 `prefill / decode / mixed` 三类（互斥）：

```python
prompt_q = prompt
decode_q = total_q - prompt_q
kind = "mixed" if prompt_q and decode_q else "prefill" if prompt_q else "decode"
row[kind]["cuda_ms"] += start.elapsed_time(end)
```

由此得到三个对外口径：

| 指标 | 定义 |
|---|---|
| 端到端 | delivered_non_special ÷ `wall_seconds` |
| 扣纯 prefill 墙钟 | delivered ÷ `prefill_cuda_adjusted_wall_seconds` |
| 纯 decode CUDA | delivered ÷ (`decode_cuda_seconds` + `mixed_cuda_seconds`) |

## 5. 运行方式与占卡

```bash
# n33（FOCUS 环境所在机器；GPU 只在空闲时使用，不长期占用）
FOCUS_MODEL=sdar bash scripts/run-lane.sh \
  /home/gs/.local/share/focus-sharegpt-20261208 n33 2 \
  <manifest.json> 256

# n164（可选，脚本内置 holder 交接）
FOCUS_MODEL=sdar bash scripts/run-lane.sh <ws> n164 4 <manifest.json> 256
```

`run-lane.sh` 负责：设置 `CUDA_VISIBLE_DEVICES`（按 GPU UUID）、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、
`HF_HUB_OFFLINE=1`、GPU 文件锁；n164 上还额外做 `gpu-hold` 停止/恢复。

## 6. 跨机对照的公平性

FOCUS 在 **n33** 上测，Mixed-Q 在 **n164** 上测，两机：

- GPU 同为 `NVIDIA H800 PCIe`、驱动同为 565.57.01；
- CPU 同为 AMD EPYC 9654，单核基准 0.149 s vs 0.151 s（2e6 次乘加循环）；
- 同形状 cuBLAS 实测上限：507 TFLOPS（n164）/ 523 TFLOPS（n33）。

因此跨机比值可用；仍建议同批对比时把两臂放在同一台机器上复核。

## 7. 已知问题（影响复现的坑）

1. **nsys 会让 FOCUS 的 scheduler 段错误** —— 放弃用 nsys，改用 `torch.profiler` 或内置 phase timing。
2. **`engine.start_profile()` 会挂住** —— 其 profile 需要 scheduler round-trip，而 runner 先做了
   `finish_native` 同步；曾用 `FOCUS_SGLANG_PROFILE=start:count` 的方式绕开（见 runner 中的环境变量分支）。
3. **n164 上直接跑 FOCUS 会被 SIGKILL（exit 137）**——模型加载约 2 分钟后被杀，本机 RAM 充足、
   dmesg 无 OOM；因此 FOCUS 一律在 n33 上跑。
4. **Q 账目不可比**：其 `decode_q = total_q - prompt_q` 中的 `total_q` 是调度批次行数；按其自报 Q
   反推的算力超过本机 cuBLAS 上限 1.67 倍，说明两边的 “CUDA 时间” 覆盖范围不同，
   跨实现的 per-Q 比较不可靠，应使用端到端/墙钟口径。
5. **KV 池与 OOM**：`max_total_tokens` 必须按 `batch × (max_prompt + 512)` 给足，否则 BS256 会
   在 prefill 阶段 OOM；这一项属于等比放大，不属于改实现。

## 8. 文件

| 文件 | 说明 |
|---|---|
| `run-lane.sh` | 启动包装（环境、锁、holder 交接） |
| `focus_native_runner.py` | 外部喂请求的 runner（构造 Engine、写 run-manifest、跑 generate） |
| `phase_timing.py` | 分阶段 CUDA 计时与汇总 |
| `sdar_focus_0p9.yaml` | SDAR 的算法配置（threshold 0.9） |
