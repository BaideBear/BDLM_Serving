# 四组真实任务的速度与质量测试

只比较 LLaDA 2.1-mini（Mixed-Q 10% 时间余量）与 SDAR B32（0%，保留软 Q 预算）各自的 Mixed-Q 和原生 SGLang。历史 TPF 题单和历史 baseline 保留作归档，不作为新测试内容或新结果。

依次使用 lm-evaluation-harness v0.4.9.2 的这四个任务定义，分别建队列、测速和打分。固定上游模板、示例、渲染后的输入及顺序；同模型两种引擎复用相同 token ID。

| 顺序 | 任务配置 | k-shot | 质量指标 |
|---|---|---:|---|
| 1 | [gsm8k/main](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/gsm8k/gsm8k.yaml)，示例来自 train，评测用 test | 5 | 调用作者 `openai/grade-school-math` 的 `is_correct`，不自行提取数值，不混用其他 strict-match 规则 |
| 2 | [humaneval](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/humaneval/humaneval.yaml)，给原函数 prompt | 0 | pass@1 |
| 3 | [mbpp/full](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/mbpp/mbpp.yaml)，用任务定义提供的 3 个示例，不用旧的 sanitized 30 题子集 | 3 | pass@1 |
| 4 | [ifeval](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9.2/lm_eval/tasks/ifeval/ifeval.yaml)，直接发送原指令；其官方评测数据在该配置中名为 train | 0 | prompt 与 instruction 级的 strict / loose 四项 |

1. 每组独立运行 BS16/32/64/128/256。BS 是最大在途请求数，不是强制填充到相同 decoder 宽度。持续供给等待请求，并记录实际批宽和排空轮次。
2. 每个配置分别预热：沿用 LLaDA 的 `max(256,2×BS)` 条、SDAR 的 256 条。预热不计分、不计时。保留热模型、清空请求状态；统一两臂的 KV 缓存策略，避免把预热或重复题目的跨请求缓存命中误报为加速。
3. 每个模型 × 方法 × BS 遍历整个评测 split。冻结完整题 ID 清单和输入哈希；正式 FIFO 第一遍逐题一次，之后按同一顺序循环补到整批。不再固定 2,048 条。BS64/128/256 的正式请求数分别至少 250/500/1,000，BS16/32 不另设下限。统一两个方法的队列、种子与缓存策略。重复请求计速度但不计质量；只用每题第一次正式输出打分，按 ID 核验覆盖集合，不按完成先后挑答案。保留失败及触顶记录，不缩小分母；512 个新 token 是共同测速上限，不是各任务的官方默认生成长度。
4. 从第一批 prefill 前到最后一条请求完成、GPU 同步后计墙钟，包含调度、补位和排空。离线评分，不计入吞吐。记录 M2T/F（TPF）、T2T 总数、实算 Q 行/decoder forward、实算 Q 行/参与请求次、交付普通 token/s、质量和相对原生的加速比。不可观测的计数报缺测，不当作 0。
5. **先交付 GSM8K 的 20 个配置**（2 模型 × 2 方法 × 5 档），检查逐档速度比、同题质量变化和截断率。确认加速和质量差可接受后才推进另外三组。不把本协议记作已执行结果。

| 正式请求数（不含预热） | 独立题数 | BS16 | BS32 | BS64 | BS128 | BS256 |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1319 | 1328 | 1344 | 1344 | 1408 | 1536 |
| HumanEval | 164 | 176 | 192 | 256 | 512 | 1024 |
| MBPP | 500 | 512 | 512 | 512 | 512 | 1024 |
| IFEval | 541 | 544 | 544 | 576 | 640 | 1024 |

**计时与判分隔离。** 正式推理只做正常交付、原有的计数及停止逻辑。不得为评分在热路径增加 GPU→CPU 拷贝、同步、文本解码、文件写入或正确性检查。先完成有效推理，记录原有终点墙钟，再导出已有输出及序号；若引擎尚不能保留实际交付输出，先解决这一点，不用另一轮生成的答案替代。本组两卡的全部测速完成后才独立运行原作者的评分器；包括程序测试在内的判分与绘图均不与同机测速重叠。两类前台命令从同一系统用户启动，外层分别用 `python -m release.phase_gate measure -- <command>` 和 `python -m release.phase_gate score -- <command>`。冲突退出 75，不启动子程序。与不同用户的无关作业不能靠此锁隔离。

GSM8K 完整后先出图验收：横轴为最大并发，原来的吞吐、TPF、实际 Q 指标保留，增加官方全题准确率；每个模型内配对比较原生与 Mixed-Q。缺测不连线，不用零填充。
