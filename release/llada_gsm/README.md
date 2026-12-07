# LLaDA2.1-mini GSM8K：Mixed-Q 与原生 SGLang

Mixed-Q 已恢复使用冻结的 edge-r2 算法、10% 时间余量和 sealed KV 实现。
两臂共用完整题单，输出在测速后离线评分。SDAR 的 greedy 修正不改变 LLaDA。

## 输入与桥接

顶层契约使用冻结 manifest：

```json
{
  "schema":"gsm8k-workload/v1",
  "samples":[{"task_id":"gsm8k/test/0000","prompt":"完整 5-shot prompt",
              "reference":"raw upstream answer","seed":17000}]
}
```

- `prompt` 是完整题单文本，禁止截断；`bridge.jsonl` 每行保留原
  `task_id`、`prompt`、`reference`、`seed`。
- 计划文件只记录 prompt/reference 的 SHA-256 和 token 长度，不生成缩略文本。
- 正式队数只读 `release.benchmark_queue.measurement_count(unique_count,batch)`，
  并交叉核对 1319 题的 1328/1344/1344/1408/1536。
- LLaDA chat template 只在测速前规划时编码一次；官方 manifest 记录队列口径。
- `plan`/run 要求官方 manifest，因为评分必须进入
  `release.gsm8k_workload.score_offline`。

## 入口

```bash
python -m release.llada_gsm.cli --mode bridge --workload manifest.json --output bridge.jsonl
python -m release.llada_gsm.cli --mode plan --workload manifest.json \
  --checkpoint /path/to/LLaDA2.1-mini --batch 256 --output plan-b256
release/llada_gsm/run.sh --arm native --batch 256 --workload manifest.json \
  --checkpoint /path/to/LLaDA2.1-mini --output run/native-b256 \
  --gpu-uuid GPU-xxxx
release/llada_gsm/score.sh --workload manifest.json --inputs run/mixedq-b256/b256/n256 \
  --batch 256 --output run/mixedq-b256/b256/n256/outputs.scored.jsonl \
  --scorer pinned/grade-school-math/dataset.py \
  --checkpoint /path/to/LLaDA2.1-mini
```

- Mixed-Q 入口为 `run.sh --arm mixedq`；`LLADA_GSM_MIXEDQ_CODE_ROOT`
  指向 `stage_sealed` 生成的目录。每档使用新的输出目录。
- `score.sh` 只消费已导出的答案，不触发推理。
- 原生臂使用历史 SGLang 0.5.9 `JointThreshold`，`block_size=32`、`threshold=0.5`、
  `edit_threshold=0.0`、`max_post_edit_steps=16`、FlashInfer、贪心、
  EOS 开启、512 cap、关闭跨请求 radix cache；每档 warmup 为 `max(256,2*BS)`。
- 所有前台 GPU 命令用 `python -m release.phase_gate measure -- ...`；评分用
  `python -m release.phase_gate score -- ...`，后者隐藏 CUDA 并持排他锁。

## Mixed-Q 同一次推理导出

冻结 edge-r2 在每条请求结束时已经把 `state.tokens` 写入
`driver.report["requests"][rid]["output_ids"]`。shadow 的 `CaptureReport.pop`
在历史代码 pop 该 report 前保留这个 list 引用；`run_window` 停止墙钟并返回后，
才排序并写完整 measurement 队列的 `outputs.jsonl`。没有 tokenizer.decode、
评分、`.cpu()`、`.item()` 或新增 CUDA 同步进入热路径。如果行数或 rid roster 不
等于正式队列，launcher 失败；不允许缺测、占位或重跑生成。

## 官方评分

测速后，score phase 离线解码 Mixed-Q 的 `output_ids`（`skip_special_tokens=True`）。
native 直接使用引擎已返回的 completion text。两者都交给
`release.gsm8k_workload.score_offline`；该函数加载 pinned
`grade-school-math/dataset.py` 并调用上游 `is_correct`。本目录没有答案抽取器，
不使用 lm-eval strict-match。完整 1,319 题必须有唯一 first-pass 输出；
`quality_publishable` 为 true 才能发布 accuracy。

`--mode compare` 先核对两臂 batch、正式请求数、queue hash 和 manifest
`samples_sha256`；再比较墙钟和官方 accuracy。任一 summary 缺少同一次推理导出
审计时拒绝比较。

## 当前验证

- n164 的 `gsm8k-llada-edge-X74yLVuC/qualified-bs{16,32}` 已有正式推理
  回执，正式请求数分别为 1328、1344，评分均只使用首轮 1319 题。
- n32 的 `audit-v1-llada-mixedq-bs16-bs32` 保存了同次生成的逐题 strict 与
  normalized 结果；后者只是诊断指标。

## 2026-12-07 启动合约修正

- `run.sh` 先把 workload 所在目录 `cd` 后拼 `basename`；不再对 manifest 文件本身
  执行 `cd "$WORKLOAD"`。
- Mixed-Q shadow 不依赖 target 恰好排在 h800 prepended `CODE_ROOT` 前面。guarded
  `release/llada_gsm/sitecustomize.py` 在 Python 启动时把 target 移到最前；测试用
  伪 CODE_ROOT 复现 h800 prepend，并对照无 guard 时确实选中原文件。
- Native 走 `release.llada_gsm.holder` 包装的注册 n164 holder：继承原 handoff 的
  FD、UUID、foreign-process watch、stop/restore；child 再调用 holder 的
  `verify_device`。Mixed-Q 仍使用历史 `tools/mixedq_h800_screen.sh` 的同一 holder
  stop/restore 路径，不嵌套另一层 holder。
- Native Engine 输出只观测 completion metadata。F/Q/M2T/T2T 明确写
  `observed:false/null/estimation_policy:forbidden`；没有这些 scheduler 观测接口
  时不得估算，也不得把 0 当缺测。
- `run.sh --dry-run` 只做文件、路径、队列数、shadow 顺序、holder 和计数契约检查，
  不创建 holder run directory，不调用 phase gate，不启动 GPU。
