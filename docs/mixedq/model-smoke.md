# LLaDA 2.1 ModelRunner smoke

后续实测：[原版 Optimus 与四个后端](optimus-model-error.md)。本文的零误差只适用于初始输入；新输入上原生 Triton 也出现了非零差异。

**Status:** Real TP1 `ModelRunner` tested on n164 H800. One backend qualified on the matched four-request fixture. This is not an end-to-end serving benchmark.

### 实测结果

| 后端 | `[16,16,16,16]` logits 最大逐行相对 L2 | `[32,16,8,8]` 同指标 | 完整 forward 中位数：均匀 / 异构 |
|---|---:|---:|---:|
| SGLang Triton | 0.00% | 0.00% | 12.303 / 12.291 ms |
| FlashInfer FA2 | 43.71% | 27.02% | 数值未过线，不计时 |
| FlashInfer Unified | 43.71% | 27.02% | 数值未过线，不计时 |
| FlashAttention-3 | 21.61% | 23.56% | 数值未过线，不计时 |

同一模型实例、真实权重、四个请求、总 Q=64、每请求读 32 个 KV。本轮 Triton 在两组被选位置的 hidden 与 logits 都与原生 B32 参考相等；该形状上的异构/均匀时间比为 **0.999**。这是解码器单步的时间，不是生成到 EOS 的吞吐，也不代表另一个上下文长度。各后端使用同一组校验阈值，未按结果放宽。以上误差是本组最差 token 行，不是平均误差或质量下降的百分比。

在原生 forward 的 20 层逐层截取相同 Q 和已写入的 KV，分别重放各候选，对 FP32 数学参考的最大逐行相对 L2：原生和 Triton 约 0.215%，FA2 和 Unified 约 0.203%，FA3 约 0.215%。这表明同输入的单个 attention 输出没有出现与端到端误差相当的偏离；**并未证明根因是 MoE 路由**，也不能由此忽略后续非线性与跨层缓存差异。下一步应固定所选位置和 KV 来源，区分使用同一后端预填 KV 与使用原生 KV，并记录首次出现差异的层、token 和专家选择。

独立 `[8,16]` 双请求 Unified 检查：所有 20 层读写和形状检查成功，hidden/logits 的最大逐行相对 L2 为 7.25% / 8.03%，超过预设 5% 上限。上述两次失败均保留：[双请求记录](llada-q8-q16-smoke.json) · [四请求全候选记录](llada-runner-pairs.json)。逐次毫秒数据见 n164 的 `forward-1796138360/paired.json`；摘要附完整文件 SHA-256。

## Verified checkpoint and source

A read-only preflight on `n164` read `/data0/ysy/models/LLaDA2.1-mini/config.json`. Its SHA-256 is `6b1db3737e1d173a0326cd0bb740d7ae81515f5ea9468903fa008dadca9cffde`. The config, local `AutoConfig` Python file, and safetensors index all matched the [frozen LLaDA 2.1 manifest](../../benchmarks/checkpoints/llada21.json); the eight shard names and sizes matched as well. Shard contents were loaded for the GPU run but not rehashed.

The checkpoint declares `LLaDA2MoeModelLM`, BF16, 20 layers, hidden size 2,048, vocabulary size 157,184, and attention geometry 16 Q heads / 4 KV heads / head dimension 128. The pinned [native SGLang model](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/models/llada2.py#L758) exports that architecture as `EntryClass`. The launcher checks actual registry resolution and the loaded model type, requires local safetensors, and never substitutes a different checkpoint, installs dependencies, or falls back to the Transformers model. `trust_remote_code=True` is for the verified local `AutoConfig` module; Hub/Transformers access is offline during the run.

## Launch

From the BDLM repo root on the H800 host, set `SGLANG_CHECKOUT` to the already patched `5c8bd8b51b53b9b39eb1edec582ee43b21002106` checkout, `MIXEDQ_PY` to the Python executable for that pin's CUDA environment, and `GPU_UUID` to one authorized, available H800. The pin's `python/pyproject.toml` specifies Torch 2.9.1, Transformers 4.57.1, and `sgl-kernel` 0.3.19. The script neither checks ownership nor manages holders; select the device separately before launching.

CPU-only preflight (no Torch/SGLang import):

```bash
"$MIXEDQ_PY" -B -m tools.mixedq_llada_runner --check-only \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --sglang-checkout "$SGLANG_CHECKOUT"
```

GPU smoke, to be launched manually:

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
PYTHONPATH="$PWD:$SGLANG_CHECKOUT/python${PYTHONPATH:+:$PYTHONPATH}" \
"$MIXEDQ_PY" -B -m tools.mixedq_llada_runner \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --sglang-checkout "$SGLANG_CHECKOUT" \
  --backend sglang_triton --q 8 16
```

The GPU invocation requires one visible H800. It verifies the checkout SHA, checks that the hook patch reverse-applies, and verifies the Python import comes from that checkout. It uses TP/EP/PP/DP size one, eager BF16, page size one, and the direct `TritonAttnBackend` hook. `--backend` selects the adapter's actual attention implementation, not the runner's dispatch backend; failures propagate without substitution. The default is `sglang_triton`. `--q` takes two distinct head-only tiers from `4,8,16,32`.

## What the GPU run checks

1. Allocate two real SGLang request rows and 64 native KV slots. Run one **untagged** `DLLM_EXTEND` forward with B32 per request to seed KV and provide a reference. The pinned [`LogitsProcessor`](https://github.com/sgl-project/sglang/blob/5c8bd8b51b53b9b39eb1edec582ee43b21002106/python/sglang/srt/layers/logits_processor.py#L395) returns all row logits in this mode; a temporary pre-hook on that module reads the real final hidden states before projection.
2. Build one plan for two different actual budgets. Default `[8,16]` gives 24 noncontiguous rows with unchanged input IDs and absolute positions. The plan reverses the two attention groups to exercise output restoration. Both groups can read their own full 32-token block. Poison the selected K/V slots in all 20 layers so stale selected entries cannot silently satisfy the smoke.
3. Call `bind` once, then call `ModelRunner.forward` once with the tagged batch. Require finite hidden `[24,2048]` and full logits `[24,157184]` for the default budgets, check that every poisoned slot was rewritten and unselected resident KV stayed unchanged, and compare each row to its native seed counterpart. The final JSON reports shapes, errors, device, budgets, and planned group sizes. The numerical screen requires max row-relative L2 `<= 0.05` and min row cosine `>= 0.995` for hidden and logits. These are smoke thresholds, not calibrated accuracy tolerances. A numerical failure emits metrics and exits nonzero; loader, adapter, kernel, and structural failures stop at the actual error.

This checks a same-token, single-block sparse refresh using real model layers and KV storage. It does not validate the full model against Hugging Face, token changes across steps, prefix sharing, two-block opening, continuous batching, sampler/EOS/writeback lifecycle, or throughput.

## Optional paired benchmark

```bash
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
PYTHONPATH="$PWD:$SGLANG_CHECKOUT/python${PYTHONPATH:+:$PYTHONPATH}" \
"$MIXEDQ_PY" -B -m tools.mixedq_llada_runner \
  --checkpoint /data0/ysy/models/LLaDA2.1-mini \
  --sglang-checkout "$SGLANG_CHECKOUT" \
  --benchmark --timings "$RESULT_DIR/llada-modelrunner-pairs.json"
```

`RESULT_DIR` must exist and the output file must be fresh. Omit `--backend` and `--q`; this mode compares `sglang_triton`, `flashinfer_fa2`, `flashinfer_unified`, and `sgl_fa3`, with the same model loaded once. The two arms are `Q=[16,16,16,16]` and `Q=[32,16,8,8]`, with `n=4`, total actual `Q=64`, and exactly 32 visible KV slots per request in both arms.

One untagged native B32 forward for all four requests supplies reference hidden states, logits, and resident KV. Each arm gets separate native slots. Before timing, both arms of a backend must pass the native numerical screen, expose 64 actual Q/K/V rows at every attention layer and 64 output rows, rewrite selected KV, and preserve unselected KV. Failures are recorded per arm; neither arm is timed for that backend. The run exits nonzero if the result is partial or failed.

Each qualified arm gets eight warmups and 30 measured forwards. Every round shuffles backend order and alternates the first arm per backend. Start and end CUDA events are recorded on the same stream around one eager `ModelRunner.forward`, including its attention, KV writes, dense/MoE layers, final norm, and full logits. Binding, checks, output copying, and fixture setup are outside events. To keep inputs fixed, the selected KV slots are restored from the native seed before each trial on that stream, outside the event window. This is a warm-cache comparison; the restoration can affect cache residency. The JSON records raw milliseconds in measurement order, validation, and per-backend summaries.

Matched Q and K fix nominal attention work, not model-wide work. The two arms select different token rows, and BF16 differences can also change MoE routing. Expert loads, token grouping, and kernel efficiency can differ. A timing delta here is for this full model path and fixture, not an attention-only cost, production tail latency, or proof that total Q alone predicts model time.
