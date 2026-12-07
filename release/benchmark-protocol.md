# 四组真实任务的速度与质量测试

只比较 LLaDA 2.1-mini（Mixed-Q 10% 时间余量）与 SDAR B32（0%，保留软 Q 预算）各自的 Mixed-Q 和原生 SGLang。历史 TPF 题单和历史 baseline 保留作归档，不作为新测试内容或新结果。

依次使用 lm-evaluation-harness v0.4.9.2 的这四个任务定义，分别建队列、测速和打分。固定上游模板、示例、渲染后的输入及顺序；同模型两种引擎复用相同 token ID。

| 顺序 | 任务配置 | k-shot | 质量指标 |
|---|---|---:|---|
| 1 | [gsm8k/main](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/gsm8k/gsm8k.yaml)，示例来自 train，评测用 test | 5 | 调用作者 `openai/grade-school-math` 的 `is_correct`，不自行提取数值，不混用其他 strict-match 规则 |
| 2 | [humaneval](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/humaneval/humaneval.yaml)，给原函数 prompt | 0 | pass@1 |
| 3 | [mbpp/full](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/mbpp/mbpp.yaml)，用任务定义提供的 3 个示例，不用旧的 sanitized 30 题子集 | 3 | pass@1 |
| 4 | [ifeval](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/ifeval/ifeval.yaml)，直接发送原指令；其官方评测数据在该配置中名为 train | 0 | prompt 与 instruction 级的 strict / loose 四项 |

**离线评分来源。** 下面区分“作者发布的评分程序”和“作者提供测试、第三方负责执行”。这些条目记录的是口径，不是已运行的实验结果。

| 任务 | 交给评分器的内容 | 评分入口和报告口径 |
|---|---|---|
| GSM8K | 每道题第一次正式生成的续写、作者的原始参考答案 | 直接调用固定版本的 [`dataset.py:is_correct`](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/dataset.py)。不另做宽松匹配。 |
| HumanEval | 每题一行 `task_id`、`completion`；只传续写，不把题目中的函数头重复拼进去 | 使用 [OpenAI HumanEval](https://github.com/openai/human-eval) 的 `evaluate_functional_correctness`，指定 `k=1`，用作者原题和测试；164 个独立任务各取一次。 |
| MBPP full | 仅 test：题号 11 至 510，共 500 题。每题取一次生成，配 [Google 原版 MBPP](https://github.com/google-research/google-research/tree/master/mbpp) 的 `test_list` | 原发布目录未提供独立评分脚本。采用已选 [lm-eval v0.4.9.2 MBPP 配置](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/mbpp/mbpp.yaml) 及其 [`utils.pass_at_1`](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/mbpp/utils.py)，由 Hugging Face `code_eval` 执行该题的三个原版断言。全部通过该题才算对。对外注明“Google 原版测试 + HF 执行器”；不换成 sanitized 或 MBPP+。 |
| IFEval | 官方 `input_data.jsonl`；逐题提交原 `prompt` 和原样 `response`，保留空白、标点和换行 | 运行 [Google Research `instruction_following_eval.evaluation_main`](https://github.com/google-research/google-research/tree/master/instruction_following_eval)；质量主图用 prompt-level strict，附表同时给 prompt/instruction 各自的 strict/loose。不要自行实现 loose 清洗。 |

代码题只在独立、禁网、无凭据、限制资源的 CPU 沙箱运行。打分前核对完整题号集合；基准原题、测试、执行器及依赖版本应随该次评分回执记录。不得用另一次生成的输出补分。

1. 每组独立运行 BS16/32/64/128/256。BS 是最大在途请求数，不是强制填充到相同 decoder 宽度。持续供给等待请求，并记录实际批宽和排空轮次。
2. 每个配置分别预热：沿用 LLaDA 的 `max(256,2×BS)` 条、SDAR 的 256 条。预热不计分、不计时。保留热模型、清空请求状态；统一两臂的 KV 缓存策略，避免把预热或重复题目的跨请求缓存命中误报为加速。
3. 每个模型 × 方法 × BS 遍历整个评测 split。冻结完整题 ID 清单和输入哈希；正式 FIFO 第一遍逐题一次，之后按同一顺序循环补到整批。不再固定 2,048 条。BS64/128/256 的正式请求数分别至少 250/500/1,000，BS16/32 不另设下限。统一两个方法的队列、种子与缓存策略。重复请求计速度但不计质量；只用每题第一次正式输出打分，按 ID 核验覆盖集合，不按完成先后挑答案。保留失败及触顶记录，不缩小分母；512 个新 token 是共同测速上限，不是各任务的官方默认生成长度。
4. 从第一批 prefill 前到最后一条请求完成、GPU 同步后计墙钟，包含调度、补位和排空。离线评分，不计入吞吐。记录 M2T/F（TPF）、T2T 总数、实算 Q 行/decoder forward、实算 Q 行/参与请求次、交付普通 token/s、质量和相对原生的加速比。不可观测的计数报缺测，不当作 0。
5. **先交付 GSM8K 的 20 个配置**（2 模型 × 2 方法 × 5 档），检查逐档速度比、同题质量变化和截断率。确认加速和质量差可接受后才推进另外三组。不把本协议记作已执行结果。

**全局统计口径（每个数据集 × 模型 × 方法 × BS 单独计算）。** 取整个正式计时区间，包括首次请求、补齐的重复请求和最后排空的轮次，不含预热。只在打分时按首次正式出现的题号去重。令 `F` 为整批实际 decoder forward 次数；第 `f` 轮实际参与的请求数、实算 Q 行数分别为 `n_f`、`Q_f`。

| 运行指标 | 从正式区间的总量计算 |
|---|---|
| 吞吐（token/s） | 全部交付的非特殊 token 总数 / 正式端到端墙钟秒数 |
| TPF（M2T/forward） | 全部 MASK→token 事件数 / `F`；零解码轮也进分母 |
| T2T | 全部 token→另一 token 的事件数之和；每轮均值另列为总数 / `F` |
| 平均 Q（每参与请求每轮） | `Σ Q_f / Σ n_f`；另列整批每轮 Q 为 `Σ Q_f / F` |

不先按题、按批或按轮分别算比值再取算术平均；平均 Q 不用标称 BS 作分母。

| 正式请求数（不含预热） | 独立题数 | BS16 | BS32 | BS64 | BS128 | BS256 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1319 | 1328 | 1344 | 1344 | 1408 | 1536 |
| HumanEval | 164 | 176 | 192 | 256 | 512 | 1024 |
| MBPP | 500 | 512 | 512 | 512 | 512 | 1024 |
| IFEval | 541 | 544 | 544 | 576 | 640 | 1024 |

**计时与判分隔离。** 正式推理只做正常交付、原有的计数及停止逻辑。不得为评分在热路径增加 GPU→CPU 拷贝、同步、文本解码、文件写入或正确性检查。先完成有效推理，记录原有终点墙钟，再导出已有输出及序号；若引擎尚不能保留实际交付输出，先解决这一点，不用另一轮生成的答案替代。本组两卡的全部测速完成后才独立运行原作者的评分器；包括程序测试在内的判分与绘图均不与同机测速重叠。两类前台命令从同一系统用户启动，外层分别用 `python -m release.phase_gate measure -- <command>` 和 `python -m release.phase_gate score -- <command>`。冲突退出 75，不启动子程序。与不同用户的无关作业不能靠此锁隔离。

GSM8K 完整后先出图验收：横轴为最大并发，原来的吞吐、TPF、实际 Q 指标保留，增加官方全题准确率；每个模型内配对比较原生与 Mixed-Q。缺测不连线，不用零填充。
