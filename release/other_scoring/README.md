# HumanEval / MBPP full / IFEval 离线输入准备

此目录只提供来源下载、完整题单冻结、输入校验和评分输入适配。
没有模型调用，也没有 `score`、`run` 或执行候选代码的命令。
不导入上游评分模块；不实现 pass@1、指令检查或 loose 清洗。
现有 GSM8K 和其他评分文件不需要修改。

## 来源与版本

`sources.lock.json` 固定 28 个文件的提交、原始字节数和 SHA-256。
程序还固定该锁文件自身的 SHA-256；准备或校验时检查全部来源文件。

| 来源 | 固定版本 | 用途 |
|---|---|---|
| OpenAI `human-eval` | `b9453e8f1865df0a0057a1383767caa400acfbcf` | 164 道原题、官方 `evaluate_functional_correctness` 及执行器 |
| Google `google-research` | `cd1487a47bbe6d08ab025cd7a522ca3da0c79a58` | 原版 MBPP 数据、IFEval 输入和评分程序 |
| EleutherAI `lm-evaluation-harness` | `v0.4.9.2` / `ad3f4d0cad1cfcdb815f1e795f7947e49ed9f2e9` | 任务模板、MBPP 三个示例和 `utils.pass_at_1` |
| HF `evaluate-metric/code_eval` | `b9bbd07a81faa38c020f938c01bfdcbf035b7f9b` | `code_eval.py`、`execute.py` 和声明的 requirements |

锁文件 SHA-256：
`b07b960abf2920c2938fcbf83823ce6de119c814d4a90d0e095fab1f8470a5f3`。

这里固定的是上游源码及其声明的 requirements。独立评分环境中实际安装的
Python、包版本、NLTK 数据、镜像 digest 和资源限制，仍需在沙箱验收和正式评分
回执中冻结。requirements 中的未固定依赖不等于已完成环境锁定。

## 准备完整独立题单

以下命令从仓库根执行。仅 `fetch` 访问网络，其余命令读取本地锁定的文件。
下载和评分包目标必须是新目录；题单目标必须是新文件，不覆盖旧材料。

```bash
python -m release.other_scoring fetch --destination /path/to/new-sources
python -m release.other_scoring verify-sources --source-dir /path/to/new-sources
python -m release.other_scoring freeze \
  --task humaneval --source-dir /path/to/new-sources \
  --output /path/to/humaneval-manifest.json
```

`--task` 另支持 `mbpp` 和 `ifeval`：

- HumanEval：`HumanEval/0` 至 `HumanEval/163`，0-shot，原始函数 prompt 不加包装。
- MBPP：`mbpp/11` 至 `mbpp/510`，仅 full/test；3-shot 使用 harness
  `list_fewshot_samples()` 的 2、3、4 号示例，保留原版代码、CRLF 和测试。
- IFEval：541 条官方 `data/input_data.jsonl`，按源文件顺序，0-shot，
  split 名为 train；`task_id` 为 `ifeval/<官方 key>`，prompt 原样保留。

共同 schema 为 `manifest["samples"]`：`task_id`、`prompt`、
`prompt_sha256`、仅供离线计分的原始文档 `reference`、`seed`，另含
`index`、`source_id` 和 `fewshot_ids`。seed 为 `17000 + index`。
512 是发布协议的生成上限，不是这些任务的官方默认上限。
不扩充测量队列；扩充和第一次正式请求选择由 `release/benchmark_queue.py`
及引擎导出层负责。

```python
from release.other_scoring import load_manifest, requests

manifest = load_manifest(
    "/path/to/humaneval-manifest.json",
    "/path/to/new-sources",
    expected_sha256="<freeze 命令输出的 manifest_sha256>",
)
engine_inputs = requests(manifest)  # 不含 reference，也不导入评分器。
```

## 适配第一次正式输出

输入是一次实际推理导出的完整独立第一遍，JSONL 每条包含：

```json
{"task_id": "HumanEval/0", "completion": "    return ...\n"}
```

`completion` 是实际交付的续写，不含输入 prompt。失败保留 ID 并用空字符串，
不能删题缩小分母。可附 `prompt_sha256` 和零起始 `request_index`；若提供，
适配器会核对其对应原始 prompt 和第一遍顺序。记录的到达顺序可以打乱；
产物恢复题单顺序。缺题、重复 ID、未知 ID、空值及不匹配的绑定均拒绝。
适配器不从重复测量中挑输出，也不能仅凭一条字符串证明它来自哪次推理；
正式评分还须提供匹配的运行回执。

```bash
python -m release.other_scoring prepare \
  --manifest /path/to/humaneval-manifest.json \
  --source-dir /path/to/new-sources \
  --sha256 <manifest_sha256> \
  --outputs /path/to/real-first-pass.jsonl \
  --destination /path/to/new-scoring-bundle
```

每个包含原始 `first_pass.jsonl`、来源锁以及 `bundle.json`。
回执记录源输出、题单、完整题号集合和每个产物的 SHA-256、字节数及下游调用合约。
状态始终是 `prepared_not_scored`；没有虚构的准确率或通过率。

| 任务 | 适配产物 | 官方/选定入口 |
|---|---|---|
| HumanEval | `samples.jsonl`、字节不变的 `problems.jsonl.gz` | `human_eval.evaluation.evaluate_functional_correctness(sample_file=..., problem_file=..., k=[1])` |
| MBPP | `code_eval_inputs.json` 中的 `references: list[str]`、`predictions: list[list[str]]`；每题仅一个 candidate，附 `task_map.jsonl` | harness `lm_eval.tasks.mbpp.utils.pass_at_1(**payload)`，其内部 HF `code_eval` 使用 `k=[1]` |
| IFEval | 字节不变的 `input_data.jsonl`、原 prompt 与原 response 配对的 `responses.jsonl` | `python -m instruction_following_eval.evaluation_main --input_data=... --input_response_data=... --output_dir=...` |

HumanEval 续写不会重复拼入函数头。MBPP references 严格取原始三个
`test_list` 断言并用换行连接，和锁定的 task YAML 一致；不私自追加
`test_setup_code` 或 challenge tests，也不剥离 candidate 的 markdown、
停止符或空白。IFEval 不修改空白、标点和换行；拒绝重复 prompt，
避免官方基于 prompt 的字典覆盖答案。

## 后续评分验收

HumanEval、MBPP 的真实执行必须在独立、禁网、无凭据、限制 CPU/内存/
进程数/运行时间、限制文件系统访问的 CPU 沙箱进行，不能在推理节点执行。
本包的输入校验和官方执行器自身的 reliability guard 都不是安全沙箱。
后续验收应覆盖正常通过、断言失败、语法失败、超时、资源限制，以及完整题号
回执；记录沙箱配置/镜像和所有实际依赖版本。此次没有执行这些候选程序。

MBPP 的上游 `utils.py` 在**导入时**调用 `evaluate.load("code_eval")`
并执行代码自检。准备阶段通过 AST 只读取 literal few-shot 数据。
将来在获准的沙箱内，应先从已核验的本地 `hf_code_eval` 源码加载 metric，
再在受控 import 的全过程把 `evaluate.load("code_eval")` 绑定到这个
已加载实例，之后调用原 `utils.pass_at_1`。不要直接导入后再替换实例：
那样导入时已可能访问未固定的远端执行器。当前包不执行这个步骤。

IFEval 仍需真实输出以及官方 `evaluation_main` 的端到端验收，
包括固定依赖和离线 NLTK/语言资源。主指标为 prompt-level strict，
附表保留 prompt/instruction 的 strict/loose 四项；不在这里重写聚合或清洗。

正式评分与同机测速依发布协议隔离。代码执行评分只部署在通过验收的独立
CPU 环境；如该环境同时运行发布测量，沿用既有 `release.phase_gate`，
不要绕过已有锁或修改现有评分文件。

## 本地合约测试

测试仅解析/复制数据，不导入评分库、不执行候选代码。完整来源测试显式提供
下载目录；不提供时该部分标为 skipped，不冒充真实来源验收。

```bash
PYTHONDONTWRITEBYTECODE=1 OTHER_SCORING_SOURCE_DIR=/path/to/new-sources \
  python -m pytest -q -p no:cacheprovider release/other_scoring/test_contracts.py
```

测试覆盖完整 ID 集合、模板、原始字节保留、参考答案隔离、乱序对齐、失败占位、
缺题/重复/篡改拒绝、源码锁、无网络导入和三类 CLI 产物合约。
包含可能产生副作用的 candidate 文本也只作为字符串往返，不执行该文本。
