# 单请求预算实验：共识与交接

归档主线：`BaideBear/BDLM_Serving:main`；原研究分支 `T2T_experiments` 的路径与历史保留。从本页恢复，不从某次聊天、临时工作树或占用率截图推断实验状态。前四节是持续有效的约定；末节是带时间戳的交接，不是实时看板。

**独立审查入口：** [固定 Request 与 Q–TPF 采样清单](request-tpf-review-checklist.md)，包含冻结行为、采样探针差异、指标口径、验收见证和只读复算命令。

**12 月 3 日，连续组批调度。** [32 轮实验任务书（原文）](mixedq/scheduler-32round-plan-v2-2026-12-03.md)。
在本轮 TimeDB 完成后，先用封存的 TPF 曲线与时延查表做多选背包，再对照 Native 和原版 Optimus。

**12 月 4 日，连续组批及运行时修正。** LLaDA 并发 32/64 已完成冻结题和独立题的 Native
与 SGLang 32 轮对照。窗口回退主要来自收尾时延缺口；独立收尾表消除了已复测序列的回退。
已提交前缀修正改善并发 64 的隔离留出误差，但独立队列的交付吞吐持平。真实长尾中的
计划停顿已用线程 CPU 和 GC 事件对齐；少量 prefill 和模型提交等待另记。
同状态 GC 对照确认，在有界窗口中延后第 2 代收集将整轮预测 P95 误差降至 5.83%。
加入窗口后清理时间后，prefill 接近的配对仍有 12.54% 的交付吞吐提升。
原版 Optimus 的连续 T2T 引擎及 H800 标定仍需资格验证。
[逐项数据与边界](mixedq/scheduler-32round.md#并发-64-的独立队列与长尾定位)。

**12 月 4 日，同 SGLang 固定 B 对照。** 原题和独立题在并发 32、64 各完成四个短窗口。
动态臂每个窗口多交付 314–934 token；当 prefill 接近时，交付吞吐在四组尚未超过固定 B。
独立题内仅延后构造候选输入和可见 KV，逐轮执行及完成输出一致。并发 32、64 的报价少花
约 42%，计入 GC 的交付吞吐分别提高 3.42%、3.48%。轻量动态与固定 B 尚需同进程对照。
[配对结果和 MUD 预算图](mixedq/scheduler-32round.md#同一-sglang-执行器上的固定-b-对照)。

**12 月 4 日，大并发。** LLaDA 独立 90 题的并发 128、256 在两条路径各完成满批 32 轮。
SGLang 的 TPF 分别为 628.00、1,260.41，交付 784.59、897.38 token/s。32/32 轮使用
安全预算，真实收尾成本另外回放。Transformers Native 参考在 H800-4 实测。
补上收尾表后，同卡交叉对照两档均无回退。相对固定 B，并发 128 的动态 TPF 提高 7.74%，
交付吞吐低 1.87%；并发 256 实算 Q 少 37.80%，TPF 和吞吐分别低 5.72%、8.92%。
原版 Optimus 的 Linux 依赖已恢复，并在 H800-4 跑通同权重的固定 chunk 小批 M2T；
带 T2T 的弹性组批仍需编辑与 KV 确认资格及两项 H800 标定。
[大并发 TPF 和交付吞吐](mixedq/scheduler-32round.md#并发-128-和-256-的同卡交叉对照)。

**12 月 4 日，Optimus-IBS T2T。** H800-4 小批资格记录确认真实 5 次 T2T 和 5 次后续
回写，客户端交付与确认账本一致。两项原版 H800 标定使用 T2T IBS，校准后才启动同卡
32 轮 FIFO，独立 90 题保留为比较集。
[兼容臂与小批验收](mixedq/scheduler-32round.md#llada-21-兼容臂的实机验收)。
原版标定后的 H800-0 正式弹性 FIFO 已完成 8、32、64、128、256。前三档满批，后两档
实际并发均值为 93.28 和 201.72。大档 TPF 为 194.88 和 421.47，交付吞吐分别为
2,034.19 和 4,226.67 token/s。分别保留大档实际并发与系统吞吐。
[完整原版弹性对照](mixedq/scheduler-32round.md#原版弹性调度的同卡实测)。
将原版 prefill 上限提到 32,768 后，128 全程满批并达到 TPF 266.88、2,440.71
token/s。256 欠填时，32 轮解码调度前没有等候请求且空闲 KV 页充足。增加客户端等待位
到 256 后，维持原准入上限，H800-0 的 8,192 行和 H800-4 的 32,768 行配置均满批。
H800-0 去掉诊断后复测 32/32 满批，TPF 531.00，交付 4,114.57 token/s。同卡 SGLang
动态臂为 1,188.34 和 1,383.78 token/s。两套运行时的质量需另做整请求回归。
[大并发两项指标和根因](mixedq/scheduler-32round.md#大并发的-tpf-与交付吞吐)。

**12 月 4 日，LLaDA 批量采样。** H800-0 同卡交叉验证只合并冻结采样的 logits 处理
与小结果回传。逐步 token 更新、开块信号、预算轨迹和完成输出一致。128 / 256 满批
复测的 TPF 仍为 676.59 / 1,188.34，吞吐为 1,527.90 / 1,550.66 token/s。
现有对照沿用原 TimeDB，批量采样需要重新验证时延表。
[采样分解和回执](mixedq/scheduler-32round.md#批量取得冻结采样所需的-token-和置信度)。

同卡独立 A/B 复测精确 DP 的行坐标裁剪，并发 256 后两窗求解 1,224.35 → 1,031.21 ms，
选档、token 与交付轨迹一致。保留裁剪规则，组合吞吐需要另测。
[精确 DP 实测](mixedq/scheduler-32round.md#缩小精确-dp-的实算-q-区间)。

合用验证中，固定 B 和动态预算均启用批量采样。128 / 256 档动态臂为
676.59 / 1,188.34 TPF、1,528.71 / 1,562.17 token/s，较等价加速后的固定 B
分别低 2.47% / 8.00% 吞吐。Optimus 满批基线继续采用同卡正式结果。
[固定 B、动态与 Optimus 的合用对照](mixedq/scheduler-32round.md#批量采样与精确-dp-合用)。

收尾表的旧长尾在 H800-4 以同态回放确认来自 Gen2 GC。在固定原采样后，推迟回收使
Q1,384 的异常单轮中位从 657.58 ms 回到 296.58 ms，CUDA 前向仍约 49 ms。
H800-0 批量采样下重新采原 55 个形状。在共同留出上，128 / 256 档的整轮 P95
相对误差由 20.55% / 100.58% 降至 11.10% / 12.76%，仍超门槛。
[回放、归因和新表验收](mixedq/scheduler-32round.md#更新批量采样的收尾时延表)。

同一 H800-0 的实算 Q 扫描覆盖 128 / 256 各九个软目标与首尾控制。近似 Optimus Q
的两档，SGLang 动态预算的 TPF 较高，吞吐分别仅达 Optimus 的 44.0% / 31.6%。
在 SGLang 内，128 的约 2,009 Q、256 的 3,584 Q 是可复验的吞吐与用量折中点。
256 近似 Optimus Q 时，SGLang 每轮组批前的回执、校验和准备仍约 120 ms。优先减少
这一固定开销，单独保留预算收益代理的后续验证。
[细粒度 Q 曲线与 Runtime 分解](mixedq/scheduler-32round.md#runtime-分解与预算权衡的测量口径)。

并发 256 下分别验证已提交 KV 对象和连续前缀段的复用。反序配对中，组批 P50 从
115.88 降到 83.26 ms，对象复用吞吐提高 7.40%；独立复测的前缀段版本再把 P50 从
84.78 降到 71.71 ms，吞吐为 1,741.27 token/s、TPF 1,188.34。所有方案保持
相同预算、物理 Q、token 更新与交付轨迹。保持私有 LLaDA 前缀提示和原地址校验，仍需
在这条实现上校准 TimeDB 并验证预算策略。
[组批精确对照](mixedq/scheduler-32round.md#减少-sglang-的已提交-kv-元数据构建)。

连续前缀路径重采原 55 个收尾形状。共同留出中，128 / 256 的整轮 P95 误差由
25.08% / 37.18% 降至 8.59% / 9.92%。两档同卡共八个满批窗口，沿用相同预热，
只更换收尾表。末对吞吐分别为 1,669.15 → 1,689.25 和 1,781.19 → 1,768.72
token/s。在同一批实算形状上交叉查表，新表系统性低估约 14%，连续调度保留旧表。
后续 Runtime 对照应固定预算向量，预算变化的收益继续用整窗时间、有效交付量及实算 Q
联合判断。[连续调度与计时口径](mixedq/scheduler-32round.md#只更换-timedb-的连续调度对照)。

单独优化 LLaDA decoder 对全词表 logits 的有限值检查。CUDA BF16 的 `aminmax`
验证保持原检查语义，128 / 256 满批末对吞吐分别提高 1.90% / 2.18%。实算 Q、
TPF、逐步 token 和完成输出一致，H800-4 实际 HTTP 换档对拍通过。
预算方面只试一个确定头块结算奖励。256 满批的 534 个候选都选 Q64，且其中
532 个实际也结算；基础与奖励策略轨迹一致，继续用原收益。
[Runtime 与预算两项隔离实验](mixedq/scheduler-32round.md#用融合归约检查全词表-logits)。

LLaDA Q64 后块已建立逐位置兑现账本。256 并发无额外 Q 上限时，计量轮解码的
9,542 个后块位置中，6,592 个有效交付、1,604 个被 EOS 截断、1,256 个期末未决，
另有 90 个特殊 ID。M>8 首次开块时，EOS 截断为 565/933。只延后这一类开块的
ABBA 使后块少算 8,256 Q，同量转到头块；总 EOS 截断上升，交付低 1.54%，继续
保留原预算策略。独立 Runtime 对照验证 prompt prefill 跳过词表投影，窗口内 prefill
耗时降 13.37%、吞吐升 3.10%，实际交付与解码轨迹相同。H800-4 的 HTTP 对拍通过。
[Q64 兑现、纯 KV prefill 与预算对照](mixedq/scheduler-32round.md#q64-后块解码的实际交付)。

在每轮都实算 3,963 Q 的 256 并发 ABBA 中，延后 M>8 首次开块使 TPF 提高
2.40%，窗口仅多交付 18 token，后块 EOS 截断增加 285；保留原开块策略。
纯 KV prompt prefill 分组 16→32 后，窗口内物理 prefill 次数为 77→43，实测
交付吞吐提高 7.49%。首个 decoder 波的 M2T 已分叉，H800-4 同槽探针确认第 3 层
首次出现 BF16 KV 差异。32 分组须经完整请求评分再决定是否启用。
[同实算 Q 与 prefill 分组回执](mixedq/scheduler-32round.md#同一实算-q-下再次比较首次开块)。

纯 KV prefill 16/32 分组已完成首轮注册独立 90 题的完整配对评分。两臂各自复现
原 ABBA 轨迹，完整得分 56/90 → 58/90（MBPP 21 → 23，MMLU 35 → 35）。
独立题的第 166 号在两臂都到 cap512 且答错，收齐全部目标请求分别需要 95 / 116 波。
保留 32 分组的短窗吞吐收益和长尾账单，默认仍为 16。
[完整质量分与逐题转移](mixedq/scheduler-32round.md#16-与-32-请求-prefill-的完整-90-题质量)。

LLaDA 256 并发同轨迹验证了可见 KV 排序、回执分组和双块读图三处去重。统一槽池
分配顺序后，八个窗口的物理地址、采样和输出完全匹配，H800-4 的 HTTP 对拍也通过。
排序复用在反序窗口将原生批次准备从 54.44 降到 50.99 ms/轮，交付吞吐提高
0.32%，三个开关保持默认关闭。以这一轨迹的 935.91 交付 token/轮计，
要与历史同卡 Optimus 交付吞吐持平，需将每轮 498.37 ms 降至 227.46 ms。
后续固定预算轨迹衡量 Runtime，固定 Runtime 衡量预算，并单独验证完整质量。
[固定回执与两条权衡线](mixedq/scheduler-32round.md#分别衡量-runtime-和预算收益)。

在当前 SGLang Runtime 上补测 19 个真实 32 波窗口。128 / 256 的实算 2,009 /
3,963 Q 分别少算约 31% / 33%，交付吞吐与各自无额外上限的末窗接近。
在近似 Optimus Q 下仍只达到同卡基线的 55% / 35% 吞吐。默认策略未切换。
[完整曲线](mixedq/scheduler-32round.md#当前-runtime-的细粒度-q-曲线)。

折中预算已完成独立 90 题质量。128 并发从 56/90 到 57/90，256 从 56/90 到
56/90，均准确复现此前 32 轮轨迹。256 后者虽累计少算 15.16% 的注册请求 Q，
最后一道达到 cap 的题从第 95 波推迟至 148 波。先做 Runtime 降时延，预算策略
保持研究状态。[完整请求质量与长尾](mixedq/scheduler-32round.md#q-折中点的完整-90-题质量与长尾)。

按用户要求先排查框架速度。H800-4 重放三个 256 请求的原版 Optimus 波，逐请求保留 Q、
query ID、位置和 K 长度。原版同步模型前向 48.90–51.85 ms，SGLang FA2 同步前向
40.75–42.48 ms，含准备 92.97–95.87 ms。历史 KV 内容各自生成。H800-0 保持整条
执行轨迹一致，将 CPU 的逐请求小张量编辑改为整波标量回传后的比较，采样提交
79.36 → 57.86 ms/轮，吞吐 1,880.78 → 1,959.61 token/s。真实 HTTP 回执一致。
[框架诊断和验证范围](mixedq/scheduler-32round.md#原版-optimus-与-sglang-的同形状完整模型前向)。

原版 Optimus 在 H800-4 的 256 并发满批中，选公共 chunk、全批选行和完整
模型输入准备 P50 为 0.15、4.95、13.93 ms。SGLang 用每请求一个 revision
菜单，规划 P50 由 75.78 降至 45.08 ms，整轮交付由 2,088.19 升至
2,238.14 token/s，实际执行完全对拍。精确 DP 余 33.02 ms P50。波内 KV 索引
复用的独立 ABBA 将 worker 绑定从 25.08 降至 14.26 ms/轮，真实 HTTP 与所有权
拒绝检查通过。[原版规划分解与候选加速](mixedq/scheduler-32round.md#原版-optimus-的规划时间与-sglang-合并报价)。

价格法在 256 并发的两组反序配对把求解 P50 从 33.12 / 22.52 ms 降至 1.53 /
1.71 ms，完整规划 P50 为 13.57 / 12.45 ms。交付吞吐提高 8.82% / 5.69%，无
DP 或安全预算回退。同一 90 题两组逐题评分均与 DP 一致（56/90）。收齐最后一题
分别从第 95 / 148 波推迟到第 115 / 155 波。
[短窗、完整质量与长尾](mixedq/scheduler-32round.md#资源价格求解与精确-dp-的真实组批对照)。

用种子 20261205 换 FIFO 顺序后，两卡 256 并发的价格求解仍为 1.57 / 1.65 ms
P50，反序交付较 DP 提升 7.31% / 6.38%，无回退。最大预测差距 6.38% 对应价格
命中 3,920 行而 DP 命中同阶段 3,963 行的 TimeDB 锚点。基础价格法可通过
`SCHEDULER_USE_PRICE_SOLVER=1` 使用，支撑域仍由同一 TimeDB 决定。
[换序、锚点与剩余框架开销](mixedq/scheduler-32round.md#价格法换-fifo-顺序的验证)。

LLaDA 256 并发同卡对照将 native KV 槽位扩展和回收合并至每波。两卡的实际 Q、槽序、
采样和完成输出一致，热态末对交付吞吐提高 0.81% 和 0.70%，补入 prefill 时间近似不变。
保留为运行时实验开关。继续在价格法已降至毫秒级的基础上分别测试 prompt prefill 的
attention 路由和 decoder 的回执准备，沿用 32 轮同卡协议。[KV 租约对照](mixedq/scheduler-32round.md#按波批量分配与回收-kv-槽位)。

LLaDA prompt attention 的同卡对照中，H800-0 的 FA3 和 H800-4 的 FA2 对照各自 Triton
末对，256 并发交付吞吐分别下降 0.73% 和 2.07%，TPF 也下降。新路由改变了后续请求轨迹，
保留 Triton prefill 和 FA2 decoder。下一处待拆分的是 decoder 回执准备的 CPU 遍历和各
交接点的设备回读，须保留发射前物理 KV 所有权检查。
[Prefill 后端对照](mixedq/scheduler-32round.md#prompt-prefill-的-attention-后端)。

**12 月 3 日，固定输入 Mixed-Q 时延数据库。** 按实算 Q 和请求数聚合完整 ModelRunner forward
与整轮墙钟。本轮采用固定 token ID 清单、32-token 输入和预登记的请求配置做受控回放。
测量保存阶段、重复状态校验及容量回执。[任务书与实验结果](mixedq/timedb.md)。

**12 月 3 日，真实批形状的后端对拍。** 从实际 HTTP 记录完整批次，在同卡用相同重建 KV 和
物理布局交错计时。LLaDA 16 波至 64 请求、Q1,169，Gemma 14 波至 24 请求、Q3,840。
完整 forward 的 FA3/FA2 比中位为 1.0058 和 0.9989。
[完整前向、回放墙钟和可复算数据](mixedq/total-q-cost.md#按真实-http-批形状配对)。
Gemma 固定 Q2,048 和每层可见 QK 对数后，8→64 请求使 FA2 完整前向从 153.33 增至
254.50 ms，回放墙钟从 190.72 增至 455.65 ms。LLaDA 固定 Q8,192，256→1,024 请求
的 FA2 完整前向从 103.42 增至 110.59 ms，回放墙钟从 220.66 增至 551.42 ms。
[同工作量的跨并发控制](mixedq/total-q-cost.md#两模型同总-q同可见-qk-的跨并发对照)。
Gemma 新的 24 并发原 90／扩充 90 服务留出均结束。加活跃数降低整轮墙钟 P95，但两向
完整前向 P95 均升高，仍未达到总 Q 成本模型目标。
[独立队列留出与拟合](mixedq/total-q-cost.md#gemma-24-并发服务的独立请求留出)。

**12 月 3 日，Gemma 的 24 路动态组批。** FIFO 按活跃请求所需的 decoder 行数上界准入，
整批上限 8,192 行。FA2 与 FA3 都执行了 24 请求、五档共 3,840 行、头块可见 K 为 101–475
的实际波。初次压力回放都在显存分配处中止。复用 SGLang 的槽位分配器并只保留 Gemma
自己的 K/V 后，两路各完成同一批 90 请求，分别经历 60 和 65 个 24 路实际波。
两路均完全释放请求槽、KV 槽与 decoder 预留行。另有 7 请求换档回归正常完成。
[准入规则、实测与回执](mixedq/gemma-service.md#24-活跃槽与-decoder-行数准入)。

**12 月 3 日，高并发 HTTP 和双块见证。** LLaDA 64 活跃槽两路各完成 180 个注册请求，
每波最多实算 1,169／1,176 Q。Gemma 16 活跃槽两路各完成 90 个请求，最大实算均为 2,592 Q。
完整上下文和阶段可核对的实际形状分别为 816、326。LLaDA 用同卡独立 90+90 队列验证，
只用总 Q 的完整前向中位误差为 22.86%／47.56%，仍高于初始目标。旧版 Gemma 服务执行
16 槽上限校验，早期 24 槽启动拒绝回执保留。0、4 卡的官方进程和递增心跳已核对。
[HTTP 和双块工作量](mixedq/workload/README.md#高并发-http-的实际形状覆盖) ·
[高并发总 Q 留出](mixedq/total-q-cost.md#llada-高并发-http-的独立请求留出)。

**12 月 3 日，短不等长 KV 的整模型高负载。** LLaDA 在 H800-0 跑通
1,152×Q16 的均匀及混合形状，宽混合完整前向 FA2／FA3／原版 Optimus 为
238.93／238.73／256.23 ms。Gemma 在 H800-4 跑通 48×Q128 锚点，宽混合
FA2／FA3 为 444.38／443.95 ms。20 个含实际后块的 arm 记录为部分匹配。
每模型另完成一组 48 种同 n、同总 Q、同可见工作的单块直方图，在 LLaDA Q7,680、
Gemma Q3,584 均达到完整前向比例门槛。两张卡官方 holder 已恢复并核对心跳。
[高负载实测](mixedq/decoder-grid.md#短而不等长-kv-的高负载配对) ·
[密集直方图与前向长尾](mixedq/decoder-grid.md#固定总-q-的密集直方图测试)。

**12 月 3 日，Gemma 整模型执行顺序复查。** 固定 SGLang fused experts、Triton full，仅切换
sliding attention。56 个真实混合波同地址配对，FA3/FA2 完整前向比中位 0.998；相同状态再跑两种
相反顺序的 14 个波，比值中位 0.995。严格整轮样本仅有 9 和 1 个，部分逐次墙钟出现长尾。
4 卡的短前缀极限复查中，FA3 单独跑通 Q32 的 120 请求和 Q64 的 108 请求。Q128 的 n84 失败与
早先 n88 成功均保留，容量依附夹具和分配器状态。当前没有足够
证据单凭速度更换默认 sliding 路由，compute-bound 仍缺硬件计数。
[整模型时延与执行顺序](mixedq/total-q-cost.md#gemma-同状态同地址的执行顺序复查) ·
[显存边界](mixedq/h800-capacity.md#短前缀独立进程的边界复查)。

**12 月 3 日，Gemma 同状态运行时和稀疏容量。** 同一张 H800 的 56 对真实混合波用独立 encoder
和 packed KV 从同状态启动，FA3／FA2 完整前向比中位为 0.996。按先运行的后端分组，前向比中位为
0.946 或 1.061。严格计入采样结果、验证及 encoder 工作量时有 9 对整轮可比。独立 cohort 的总 Q
模型继续超出误差目标。P512 快路径的 Q32、Q64、Q128 已分别至少完成 112、104、80 请求。
Q128 的 FA3 另通过 88 请求，FA2 在同形状申请完整词表缓冲时 OOM。显存证明包含块内快照，容量仍
依附当前夹具。预算输入与冻结算法保持登记口径。
[同状态整轮和留出](mixedq/total-q-cost.md#gemma-真实混合波的同状态耗时与留出误差) ·
[小预算容量](mixedq/h800-capacity.md#gemma-p512-小预算的快路径容量)。

**12 月 3 日，真实 Gemma 决策与近入口异形组批。** 在 37 个实际 Q512 冻结状态中，FA2 与 FA3
组批对同状态 Transformers 分别有 17 与 19 个离散决策相同。15 次完整验证有 14 次草稿完全相同，
15 次的 EOS 有无和位置一致。短不等长完整前向补 9 个 LLaDA 和 13 个 Gemma 均匀锚点。
两模型用快路径的严格混合开销 P95 落在自身均匀的 1.013–1.017 倍，保留 Gemma 的绝对长尾和
LLaDA 原版 Optimus 对照。硬件计数和正式容量锚点仍待验收。
[GPU 计算配对](mixedq/decoder-grid.md#双块吞吐入口附近的严格混合补测) ·
[真实 Gemma 决策](mixedq/h800-capacity.md#gemma-实际解码状态的同槽位决策对拍)。
Gemma 真实 HTTP 的同一七请求预算输入切换 FA2／FA3 后，物理波分别为 491／610，完整输出仅两条相同。
共同几何只覆盖 10 对单预算波，不能从整条运行的时间差选后端。
[滑动层 HTTP 对照](mixedq/attention-path.md#固定-full-和-experts交换-sliding-后端的真实-http-对照)。

**12 月 3 日，两模型双块整模型吞吐入口与数值对拍。** LLaDA Q64 尾段在总 Q16,384–26,624
重复观察到约 77–78 千行/s，入口约 Q6,144–8,192。真实 Q64 状态在组批和单请求间出现 M2T
差异。Gemma Q512 固定融合专家、直接 full Triton 和共享词表，打开主机复用后，90% 吞吐入口
约总 Q1,536–2,048，高位约 13.4–13.9 千行/s，八个形状两路的新旧 logits 与写回 KV 都逐位一致。
批量相对同槽位单请求仍有输出差异，两模型正式锚点暂空。后续先做 Gemma 真实状态的决策复算，
再验证接近入口的异形形状与实际服务路径。
[前向散点与决策证据](mixedq/h800-capacity.md#q64-高吞吐尾段复测)。

**12 月 3 日，Gemma full 的服务选型仍保留直接 Triton。** 单次发射完成五档冻结回归，
正确数按预算升序从 83/85/83/84/84 变为 85/86/80/83/84。真实 60 请求服务的突发/错峰
时延方向不同；逐波对齐的混合子组墙钟中位略低，P95 从 152.85 到 274.26 ms。新路径仍为
显式可选。两路分别用自己的真实突发及错峰拟合，总 Q 单变量仍超出服务成本目标。
LLaDA 同卡短前缀 Q64 的 90% 观察线首次在总 Q8,192 命中；末三点波动超过 5%，且同槽位
单请求复算有差异，正式 `S_ref_fwd` 保持空白。
[冻结分数](mixedq/gemma-service.md#full-单次发射的五档冻结验证) ·
[真实 HTTP 配对](mixedq/attention-path.md#可逐波对齐的七请求服务计时) ·
[LLaDA 平台入口](mixedq/h800-capacity.md#q64-均匀高吞吐的入口)。

**12 月 3 日，Gemma full 单次发射。** 复用 pinned unified extend 的算术、CSR 和原行序，仅
构建每组真实 Q tile 映射。H800-4 的 P512/P2048 严格混合路径中位/P95 为
1.018/1.052 和 0.987/1.037，均通过局部筛查。对齐页的四路实测显示 P2048 纯算子 Optimus
更快，计入建表/写回后单次发射更快。H800-0 整模型 21 形状三路完整 logits/写槽一致，
严格混合的时间比中位 0.989，48 请求仍有长尾。H800-4 七请求 610 波行为相同，候选为显式路由。
LLaDA 同轮补测 P512 的小预算边界，Q4/Q8 到 1,280 请求，Q16 到 1,152。
[单次发射与 Optimus](mixedq/attention-path.md#gemma-full-按真实-q-tile-单次发射) ·
[LLaDA 容量](mixedq/h800-capacity.md#q4q8q16-高并发补点)。

**12 月 3 日，Gemma 主机阶段定位。** 相同 32×Q64 的 Nsight 分解显示，前向快慢组
中的 encoder 需求构造中位为 19.13／312.17 ms；重复 canonical 重建均约 84 ms。
分别对照原始构建对象复用与相同 encoder 读集共享。两路仍逐层核对实时 KV epoch，
独立对照要求完整 logits 与已写 KV 逐位相同。
canonical 复用的 22 个对照已通过逐位检查，32×Q64 均匀 FA2／FA3 分别节省约
85／86 ms。48×Q128 有个别宽混合回退。需求表共享的 14 对也逐位一致，32×Q64
均匀 FA3 前向 P95 从 598.21 降至 258.84 ms。计划复用在真实 HTTP 610 波全部触发，
七请求逐个输出、账单和状态轨迹相同。两项同时开启也复现了原路径的全部七个请求。
组合在 32×Q64 六个严格配对上的中位加速为 1.638×；组合 14 对的完整输出和写回 KV
逐位一致。比较服务时延仍以相同负载的真实 HTTP 阶段为准。
两项使用独立显式配置；进入默认选型前，用相同方案补新的冻结题、短不等长实服务时延与成本回归。
[阶段分解与源证据](mixedq/decoder-grid.md#gemma-前向准备阶段拆分)。

**12 月 3 日，Gemma 组合路径的同卡服务回归。** H800-4 五档、融合 experts、FA2 sliding
和 Triton full。每档 90 题，正确数按预算升序 81→83、85→85、82→83、84→84、84→84，Q32 原 30
子集 29→28。候选所有 decoder 波均触发两项，服务墙钟缩短 10.37%–37.06%。实际组批与部分
输出变化，保持两项显式配置。Q512 候选同进程接在 Q128 后，原路径独立启动。
[服务 A/B 与摘要](mixedq/gemma-service.md#两项开启后的冻结-90-题)。

**12 月 3 日，Gemma 快路径的完整模型配对。** H800-0 用两组独立抽样 28 个短不等长 KV 形状，
固定 SGLang fused MoE、full Triton 与主机两项优化。完整前向的 FA2/FA3 配对比中位 1.0030，
实算总 Q2,400–4,000 进入约 13 千行/s 的吞吐带。留出完整前向误差中位/P95 为
FA2 4.31%/6.44%、FA3 4.13%/7.29%；同形状回放墙钟仍未达拟合门槛。
[配对散点与拟合](mixedq/fa2-fa3-saturation.md#gemma-复用计划与共享-encoder-需求表后的完整前向)。
实际 HTTP 的突发训练／错峰留出各 60 条，候选两个开关覆盖全 594 波。完整 CUDA 前向
误差 20.36%/70.01%；墙钟三段 43.81%/112.51%，单段 30.07%/90.54%。
[服务成本与留出](mixedq/total-q-cost.md#gemma-快路径在真实-http-上的总-q-预测)。

**12 月 3 日，短而不等长 KV 的完整前向对照。** 使用封存 HTTP 轨迹的真实前缀长度，
重建同一驻留初态，并在同实际总 Q 与每层型有效 QK 的前提下改变预算分布。
LLaDA 的 FA2／FA3／Optimus 已完成 10 个锚点、各 18 个严格混合臂。576 请求、Q9,216
的宽分布中位为 120.16／119.91／131.90 ms。
Gemma 的 FA2／FA3 已完成另外 10 个锚点。两路均有完整前向长尾，FA2 的最坏配对比
为 1.8645。Q512 的同配置四点补测显示 FA3 在 Q12,288–20,480 为 7.17–7.53 千行/s，
正式锚点与硬件瓶颈仍待验。
Gemma 32×Q64 的 Nsight 诊断中，慢组的完整前向中位为 571 ms、快组 278 ms，
两组 GPU 活动约 135 ms。主机前置区间跨两次小拷贝产生约 294 ms 的额外间隔。
继续优化时优先把位置校验、canonical plan 重建和 ownership 核对分别量清楚，保持物理地址与冻结语义。
[短前缀配对](mixedq/decoder-grid.md#短而不等长的-kv-完整前向配对)。

**12 月 3 日，SGLang 两端容量。** Gemma P512 用融合专家、共享词表存储和 full Triton，
Q512 两路过 40 请求、实算 Q20,480。LLaDA P8192 五档两路过 103 请求，104 请求超过
SGLang 驻留槽上限。96 请求的 Q8/Q16 三路严格配对保留原版 Optimus 与后块额外工作证据。
正式 `S_ref_fwd` 和工作负载 compute-bound 判定仍待验收。
[边界](mixedq/h800-capacity.md#gemma-融合专家与共享词表存储的双块扫描) ·
[三路配对](mixedq/decoder-grid.md#llada-长前缀的三路完整前向配对)。

**12 月 3 日，Gemma 词表存储五档同卡冻结 90 对照。** 900 次 HTTP 请求均到 EOS 并评分。
259/450 对完整输出一致，191 个输出变化均伴随实测组批变化。正确数依次为
82→86、85→85、82→83、84→83、84→84。Q64、Q512 的服务墙钟增加，其余三个档降低，
保留原存储默认。历史 HTTP 成本模型加入可见 QK 后也仍未达到预测目标。
[逐档数据](mixedq/h800-capacity.md#五档冻结结果) · [可见 QK 试验](mixedq/total-q-cost.md#可见-qk-对数的单特征消融)。

**12 月 3 日，Gemma 复用完整词表输出存储。** P512 的 32×Q512 用新路径在 FA2/FA3
两路完成，原路径在同一 GPU 及形状均 OOM。同卡可运行的两组冻结输入完整 logits 和写入
KV 逐位一致。对 32×Q512 的同一真实隐状态隔离复算 head 后，完整输出也逐位一致；
七个 SGLang HTTP 换档请求的输出、预算轨迹及 F/Q 均一致。配置为
`BDLM_MIXEDQ_GEMMA_LOGIT_STORAGE=shared`，默认保留原路径。
[已封存结果](mixedq/h800-capacity.md#复用词表投影存储)。

**12 月 3 日，固定 KV 分片的归因。** 无分片使 LLaDA 与 Gemma sliding 的全部 72 个单层
样本逐位一致。LLaDA Q4/Q8 的 704 请求对照确认首层 attention 输出恢复一致，差异首先
出现在同一层的 dense MLP，后续 top‑1 仍有变化。保留原默认执行路径与探索性容量标记。
[算子及完整前向证据](mixedq/attention-path.md#kv-分片与批大小相关的数值差异)。

**12 月 3 日，修正后 LLaDA 高负载配对与独立正确性。** 在相同驻留 KV 下重测 11 个锚点。
FA2 和 FA3 的块内严格混合耗时 P95 相对各自均匀为 1.014 和 1.025。
Q4 的 704 请求对单请求探针中，两路的第一处差异均在首层 attention 输出，后续存在专家选择差异。
总 Q 成本的真实 HTTP 复算加入活跃请求数后仍未过误差门槛。
[高负载数据](mixedq/decoder-grid.md#修正快照后的高负载对照) ·
[逐层复算](mixedq/h800-capacity.md#llada-的逐层定位) · [成本模型](mixedq/total-q-cost.md)。

**12 月 3 日，Gemma full 的原版后端可行性。** 已审核 Optimus 源的复用消除了每波约
17–18 ms 的审核。对齐的完整前向 A/B 新旧写槽和 logits 一致。实际 page-one 回放
60 个请求的 269 个 decoder 波均不符合原版页 ABI。沿用 SGLang full Triton 的 Q tile
分组在 48 请求的偏斜样本上有明显路径收益，较小及宽分布形状存在回退。修复了
完整模型跨分布只读 KV 快照后，候选通过 11 个整模型形状及 7 个真实换档请求的一致性
回归。完整 forward 的稳定提速仍待确认。
[保存的实验与原始回执](mixedq/attention-path.md)。

**12 月 3 日，完整模型建表配对与严格路径。** 两模型 44 个形状及路由组合的全词表 logits
在同后端新旧实现下逐位一致。LLaDA 的 FA3 高负载绑定约少 6.1 ms，Gemma 没观察到
稳定的完整 forward 收益。P512/P2048 三层型的同工作量路径共归档 1,512 条汇总，Gemma
full Triton 的混合开销仍超门槛。0、4 卡的唯一 holder 与心跳已核验。
[路径和完整前向](mixedq/attention-path.md) · [路径与整模型总 Q 预测](mixedq/total-q-cost.md)。

**12 月 3 日，按后端建表及高负载边界。** LLaDA 与 Gemma sliding 的 FA3 建表路径
在五个同形状的中位降幅分别为 34% 和 29%，两模型实际 HTTP 已通过回归。Gemma
48×Q128 和 LLaDA 544×Q64 两路均完成。Gemma 短前缀 5 个完整模型锚点及其 Optimus
对照均已封存。0、4 卡的唯一 holder 与心跳已核验。[单层实测](mixedq/attention-path.md) ·
[完整前向容量](mixedq/h800-capacity.md) · [同形状配对](mixedq/decoder-grid.md)。

**12 月 3 日，高端均匀容量与配对入口。** LLaDA 短前缀 Q4/8/16 已测到 704 请求，
Q32 到 768 请求，Q64 测到 512 请求、实算 Q32,768，两路约 80 千行/s。Gemma 的 Q512 在独立进程两路过
28 请求，共享夹具中 FA3 过 30 请求。新增按共同成功 `(n,Q)` 生成配对的统一入口，
保留探索锚与正式 `S_ref_fwd` 的区别。LLaDA 11 个 `(n,Q)` 的 FA2、FA3 与原版 Optimus
完整前向已复测。续接取最新回执见 [运行验收](mixedq/validation-status.md)。

**12 月 3 日，原生 SGLang MoE 配置与可行批量。** LLaDA 固定 FA2，用同几何的上游
MoE 配置表做配对，实际总 Q392–8,963 的完整前向缩短 11%–18%，12 个形状完整
logits 一致；60 请求同卡 HTTP 墙钟从 21.59 增到 26.54 秒，保留默认配置。Gemma 短前缀的独立 Q512 双块到 24 请求，
Q256 到 48 请求。LLaDA B1/C1 与原版 Optimus 对照已封存。
[MoE](mixedq/gemma-moe.md) · [容量](mixedq/h800-capacity.md) · [验收缺口](mixedq/validation-status.md)。

**12 月 3 日，两模型逐波账单。** 两个 SGLang HTTP 流程各 12 请求通过，分别验证了
LLaDA 的 20 层、Gemma 的 30 层 attention 和 KV 写回；Gemma 复用 SGLang fused experts，
五档冻结 90 题得分为 81/85/82/84/84。Q32 的历史分 canvas 为 84/90、366.46 秒，融合为
81/90、399.34 秒。0/4 卡已恢复。两模型 B1/C1 已封存，LLaDA 短前缀补到每档
256 请求。[逐波实测与续接位置](mixedq/validation-status.md#真实-http-逐波分解)。

**12 月 3 日，独立均匀容量与 Optimus 补采。** LLaDA 前缀 512 五档各完成 14 个
均匀批量。原生 Q32 的 896 请求重复前向通过、960 在预热申请 FP32 logits 时 OOM。
Gemma 40 请求、Q5,120 的同 KV 严格配对已保留，FA2 加 Optimus 的混合臂对本形状
最快合法均匀臂为 1.1973。继续按 [P0–P5 证据索引](mixedq/validation-status.md) 收集
尚在执行的均匀和 Optimus 整模型证据。

**12 月 3 日，FA2/FA3 的轻载到高负载实测。** 以实际总 Q 为横轴，保留逐次完整前向、
回放墙钟和 Q 行吞吐。LLaDA 约 Q6,000–8,000 开始进入吞吐增幅放缓区；Gemma 的
吞吐在 Q500–4,700 附近维持约 4.8 千行/s，较高负载下降。n164 的 ncu 计数权限受限，
图上 compute-bound 仍未确认。[实测与复算](mixedq/fa2-fa3-saturation.md)。

**12 月 3 日，完整前向计时与 SGLang MoE。** 总 Q 成本模型的主目标是完整
`ModelRunner.forward`，服务迭代墙钟另量。Gemma 接入显式 SGLang 融合 MoE 路由，
复用原 router、权重和 tanh GELU。两张 H800 各 14 个实形状的完整前向配对中位提速
1.51×，同时观察到 top-1 改变与 12 请求档回退。固定 Q256 同卡 90 题是
分组 85/90、170.96 秒，融合 84/90、151.43 秒，默认保留原路径。
LLaDA 实际走原生 `FusedMoE`，稀疏 MoE block 占四组完整前向的 77%–82%。
[完整前向误差](mixedq/total-q-cost.md) · [三臂 MoE 明细](mixedq/gemma-moe.md)。

**12 月 3 日，Gemma 显式动态契约完成首轮实测。** FA2/FA3 在真实 HTTP 下均运行
Q512→Q32→Q512，Q32 暂停后块并支付 32 个头块欠账，另 224 个未付款行从
读图排除。恢复使用同一 epoch 和同一组后块槽。固定预算仍走冻结默认入口。
最终串行与 SGLang 波次在同一 H800 上逐轮相同，均为 6 个 decoder forward、
1,312 实算 Q，到 EOS。非零验证游标和新 epoch 支付不足的拒绝在固定依赖下测试。
[动态边界、实测与复现](mixedq/source-map.md#diffusiongemma-dynamic-contract)。

**12 月 3 日，逐轮外部预算已接入 SGLang。** 测试输入按 RID、状态版本和 decoder
波对齐。LLaDA 的 FA2、FA3 均实测同头块 Q64→Q4→Q64，实算 42→4→42 行，
后块原槽位保留。五档恒定外部预算与固定到达对照的 179 波逐项一致。Gemma 五档
恒定外部预算与固定 HTTP 路径的输出 ID、停止和 F/Q 均一致。冻结入口在
decoder 前拒绝不同档报价。两卡均恢复占用。
[接口、实测与复现](mixedq/source-map.md#external-budget-vectors)。

**12 月 2 日，LLaDA HTTP 默认每波只建一个计划。** 真队列可严格配对的 24 个 FA2
形状与 26 个 FA3 形状上，规划分别省 0.379 / 0.378 ms，整波省 0.331 / 0.588 ms。
这些 HTTP 配对均为单请求波。两种路径在固定到达审计的 171 / 179 波中逐轮一致；
开放到达的输出会随合批轨迹波动，同路径重跑作为控制。诊断可设
`BDLM_MIXEDQ_SINGLE_PLAN=0`。[在线阶段计时和回执](mixedq/total-q-cost.md#llada-http-每波只建一个计划)。
[输入边界与两模型状态约束](mixedq/source-map.md#external-budget-vectors)。

**12 月 2 日，LLaDA 大波分段计时。** H800-4 在 640 请求、实算 Q14,554 的同形状
回放中复用 CPU 计划后，FA2 墙钟 419.97→264.53 ms，FA3 438.85→281.93 ms。
GPU forward 的配对中位差均小于 0.6 ms。四个形状均核对绝对 KV 布局、实算行数、
同后端 top-1。此收益限于固定回放，运行时下一项是测真实队列的建计划和绑定。
[阶段计时、样本和回执](mixedq/total-q-cost.md#llada-大波的时间花在什么地方)。

**12 月 2 日，Gemma HTTP 五档冻结回归。** 450 条全部到 EOS。Q32/64/128/256/512
为 84/87/82/85/83 正确（每档 90 题）。Q256 的宏 TPF 为 23.157，TE 为 8.52%。
两卡生成回执、缓存清理及独立复评通过。H800-4 的初次占卡交接退出 92，
后续恢复核对通过，保留两类回执。 [质量、逐题错误转换汇总与完整 F/Q](mixedq/precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。

**12 月 2 日，Gemma 接入 SGLang HTTP。** FA2 sliding 与 FA3 sliding 均通过真实队列、
异形物理波、活跃取消及最终池恢复；full 层固定 Triton。Gemma 在 SGLang 的原生
request row 与 page-one allocator 上预留整个 `prompt+cap`，沿用冻结 Request v1。
真实 HTTP 突发回放 180 条全部返回，751 个物理波中有 36 波五档同时全额实算。独立
队列测试通过原生 HTTP 503 背压、排队取消和 RID 复用。
[服务回执](mixedq/gemma-service.md) · [总 Q 实验协议](mixedq/total-q-cost.md#混合预算的分段-profiling)。

**12 月 2 日，FA2/FA3 同形状总 Q 建模。** 两模型均完成同卡随机交错对照，LLaDA 54 个
形状到 Q14,554，Gemma 45 个形状到 Q7,200。LLaDA 高负载 FA2 的整轮回放墙钟约低
3%–4%，CUDA forward 接近；Gemma 两路由无稳定优势。LLaDA 的直接服务计时用独立错峰队列
验证，总 Q 在实际迭代的持出误差仍高。Gemma 已完成独立 60 条错峰，FA2/FA3 分别有 222/212
个波落入训练区间，墙钟中位误差 42.65%/43.33%。原训练臂 FA2 服务后验 flush 超时保留，
独立对账恢复了计时证据。硬件计数器
限制仍在，拟合拐点没有标为算力饱和。[曲线、实测与复算](mixedq/total-q-cost.md#混合预算的分段-profiling)。

**12 月 2 日，FA2/FA3 动态组批优先短而不等长的 KV。** 由两模型各 180 题 × 三条封存
母路径构建请求级 workload，逐条核对原始哈希和物理 F/Q。到达间隔为低压、持续、突发
三个可复算的逻辑场景。物理 KV 长度由真实运行时按组记录。
LLaDA FA2/FA3 通过真实 HTTP 等待队列的混批、取消和槽位回收，并各完成 180 题突发回放。
Gemma FA2 sliding / Triton full 通过进程内 ModelRunner 的 180 题相同到达场景。
LLaDA 另完成 320 ms 平稳到达，实测多数轮次仍同时出现不等长 Q 和 K。
以突发实际形状固化 960/761 波做算子配对。FA2 在两模型中总体领先，LLaDA 9–16
个活跃请求时 FA3 的按波平均时间略低。正式比较继续区分单算子、模型层和整请求。
[workload 和真实 GPU 回放入口](mixedq/workload/README.md)。

**完整异构 decoder 的 B32 配对。** 同 H800-4、同总 Q 和可见 KV，实测覆盖
S64–10,240。两后端均匀与混合的差距小，固定 S 改并发仍有 5–7% 时间差。
保留默认 planner 8,192 行失败及显式 16,384 行补测，另汇总三类 attention 的有用
吞吐。NCU 实际 HBM/Tensor Core 计数仍未获得。[完整模型对照](mixedq/decoder-grid.md)。
H800-0 补齐 Gemma 4–32 请求、S512–4,096 的严格配对，以及合法全五档和均匀双块。
原版 Optimus full 需要整页兼容的 KV。单层优势尚未转为稳定的整 decoder 优势。

**LLaDA 正式质量回归。** H800-4 的 FA2 SGLang HTTP 五档各跑 90 题，统一
cap 2048，全部完成。Q4/8/16/32/64 分别为 75/74/75/74/73 正确，
宏 TPF 1.670/2.651/3.802/5.234/7.717。历史基线与新运行栈和设备不同。
[正式评估与原 30 子集](mixedq/precision-baseline.md#llada-sglang-五档冻结-90-题回归)。

**12 月 2 日，按负载选后端。** LLaDA FA2/Unified 的两请求墙钟分别为 165.74/164.75 ms；
冻结枚举题 Q64 的轨迹则分别执行了 66/58 次 forward。Gemma sliding 的首选复测候选是
FA2，full 层的整页 Optimus 可执行 127×Q512，128×Q512 碰到 CUDA grid-y 边界。
FA3 sliding / Triton full 已通过五档真实 runner，但五请求测试的混合墙钟仍高于串行。
[分负载统计](mixedq/backend-load.html) · [准确度与墙钟](mixedq/gemma-reference.md#按层切换-attention-后端)。

**12 月 2 日，冻结 LLaDA Request 五档已实际同批。** H800-4 实付 `[4,8,16,32,64]`，20 层 KV 审计与回收通过。同一枚举提示，串行 HF / SGLang Triton / Unified 的 Q64 请求分别用 9 / 6 / 58 次 decoder forward；只替换 prefill 或只替换 decoder 也会改变轨迹。[具体执行、同卡交叉实验、HF 对照与限制](mixedq/transport.md#frozen-request-v1-five-tiers)。这不是线上服务或 90 题质量验收。

**12 月 2 日，换 attention 后端后整请求是否改变。** 旧版 head-only 驱动的 LLaDA Q8/Q16 真实 SGLang 两请求在 Triton、Unified 下逐轮一致，10 对计时的中位耗时为 166.78 / 163.89 ms。[运行路径与回执](mixedq/transport.md)。Gemma 在原生 Transformers `generate()` 中替换 decoder attention，两题各臂最终 token 相同，但首都题 Optimus 用 6 F、原生和 Triton 用 2 F。不能只比最后答案或单次 forward 的速度。[逐题证据和测量边界](mixedq/precision-baseline.md)。尚未完成 Gemma 的 SGLang 模型接入、两模型的完整性能矩阵或 90 题服务回归。

**12 月 2 日，Mixed-Q runtime 的速度与精度决策。** 两模型各自以 Transformers 正常原生推理为主精度基线，FP32 仅排查算子，既往 SGLang 原生结果不改标签。速度优先，同工作量比较完整 forward 和端到端成本；精度差异须归档。[精度口径、已有数字与尚未验证项](mixedq/precision-baseline.md)；[H800 配对测速与实测边界](mixedq/h800-capacity.md)。

两模型已保留真实 `generate()` 的整请求基线。LLaDA 两请求经过 SGLang 调度批对象、worker 批对象、真实权重到 EOS，输出与 Transformers 相同；不代表完整服务或质量回归完成。[批处理传递路径](mixedq/transport.md)。Gemma 完整 SGLang 请求质量仍待验证。H800-0 的原生 B256 容量和 H800-4 的 B32 总 Q6144 单层后端对照已另列，均不作最终后端定型。独立核查中，GLM 5.3 flash、DeepSeek-flash 的继续执行遇到服务 429；未替换模型或声称三方共识。

**12 月 1 日，[MBPP / MMLU 扩题批次](response-extension.md)。** 新增的同一套 90 题由两模型共用；MMLU 从 57 学科全量测试池等概率无放回抽取 60 题。两模型已各归档 180 题 × 3 条母路径。[Q–M2T 图册与复算](ablations/first-step-response/atlas180.md)区分 2B 可用、真实开后块以及逐步实测；全池近邻只做留出题离线回测。

**12 月 1 日，Gemma 的 Q128/Q256 整请求切档。** 收尾合并相对固定 Q128 为 81→82 正确、宏 TPF 12.889→14.095、实算 decoder Q +1.65%；相对原生 Q256 为 83→82 正确、25.510→14.095、实算 decoder Q −17.45%。169 次结构条件成立时，报价全部为正，移除数值条件的回放仍作出相同决定。两卡正常退出并恢复占卡。[四臂、基线与逐轮分解](ablations/first-step-response/gemma-switch.md)。

**12 月 1 日，按下一步的写回或验证动作预测交付。** [前态规则、全 90 题留出结果、接口与复算](ablations/first-step-response/closing-curve.md)。LLaDA 有 1,155 个普通纯写回状态，Q4–32 的实算行、F、交付量全部与规则一致。Gemma 有 509 个无 MASK 的可分析状态，验证游标和实算范围可在 forward 前算出，验证后的 token 一般不可知。相对已使用 `D` 的曲线，全体状态上的升档增益 MAE：LLaDA Q16→32 为 1.810→1.548，Gemma Q128→256 为 8.635→5.913。2B 没有新增升档预测收益，不改固定算法、不代表整请求 TPF 或质量提高。

**12 月 1 日，LLaDA 的 Q16/Q32 整请求切档。** [90 题四臂同卡结果、旧探针语义核查及图](ablations/first-step-response/llada-switch.md)。状态切档相对盲切档：62→65 正确，宏 TPF 5.119→5.241，总 Q 差 −0.39%。相对固定 Q32 同为 65/90，宏 TPF 5.309→5.241，总 Q 仅少 0.65%。`M=0` 时本执行器只还 KV 欠账；`D≤16` 时两档实算相同，原生或 W2 可重新编辑的探针不是同一动作。不替换冻结算法。两卡工况与归档已验收。

**12 月 1 日，[单步曲线增加头块 `D` 的整题留出对照](ablations/first-step-response/debt-curve.md)。** LLaDA Q16→32 即时交付增益的 MAE 从 3.623 降至 1.810，随机母路径 2.182→0.562；Gemma Q128→256 为 8.975→8.635，按题 MSE 各 45 胜负，Q256→512 的即时增益无非零样本。可选接口返回各合法档位与相邻档预测、支持题数及回退标记，不选档、不改写冻结算法。只读两地各 270 份封存轨迹；未新跑推理。

**12 月 1 日，归档与收尾验收。** A800 的正式轨迹按题封口增量转至 n32；从 n32 清单重新读盘复核 270/270 份正式轨迹及 43+57 份诊断材料，三路转存均无新增题文件。归档根与修订版的准确位置见[采样清单](response90-collection-r2.md#冻结-90-题单步采样运行身份与验收)。Gemma 在 n164 的[固定 Q256 收尾对照](ablations/first-step-response/gemma-m0-pair.md#固定-q256在同一个块停止采样时交付末轮草稿还是再验证一次)完成 90 对：直接交付最后一次全头投影的草稿使宏 TPF 从 23.830 升到 27.929，TE 从 8.95% 升到 10.19%；同题评分全相同，但 19 题输出 ID 串不同。两片正常退出，H0/H4 已恢复 holder；不更改冻结算法。

**12 月 1 日，同卡三臂鉴别。** [Gemma 原生、同执行器固定 B、同执行器允许 2B](ablations/first-step-response/gemma-m0-pair.md#是跨块本身拖低-tpf还是单块执行器已经存在差距)：90 题各 83 正确，宏 TPF 分别为 25.510 / 23.830 / 24.013；跨块提高 TPF 但增加 22,016 行 decoder Q。单块已低于原生，应先分离验证与采样停止行为，不把跨块作为主要损失来源。

**12 月 1 日，Gemma 完整请求降档对照。** [90 对真实请求与历史同题基线](ablations/first-step-response/gemma-m0-pair.md)：52 题在头块无 MASK 时从已合法的 Q512 降到 Q256；两臂 90/90 最终 token 序列相同，宏 TPF 不变，实算 decoder Q 净少 14,848。该规则可用于这条双块路径的节省计算，但它仍未追平原生 B 的 TPF，不能据此推荐整条路径。

**12 月 1 日，单步选档留出审计。** [十档实测、保护块内进展的对照及反例](ablations/first-step-response/budget-choice.md)。Gemma 在 2B 合法且头块无 MASK 的 102 个前态可用 Q256 替代 Q512，省下的 26,112 个后块投影行没有进入本步采样；两臂均仍要继续生成。仅作为端到端候选，不更改冻结行为。Q64 下已有 `M=0` 并不保证可降档的反例。

**12 月 1 日，已验收轨迹的单步分析。** [可开边界的实际输出需求](ablations/first-step-response/boundary-demand.md)和[后块内的实际位置分布](ablations/first-step-response/successor-offset.md)不改变冻结 Request。Gemma 原生 W2 的 248 个可观测最终命中全部在前半后块；固定 Request 2B 可新开时 70.25% 的后块 M2T 却在后半。两者分属真实母路径和单步候选，不可合并为保留率。LLaDA 原生 W2 的 15,554 个命中有 5,874 个在后半。

2026-12-01：[正式采样与修订批次](response90-collection-r2.md)。LLaDA 在 A800 物理 2/3 上运行，不占卡；封题分片校验后转 n32。Gemma 在 n164 物理 0/4 上运行。LLaDA 旧原生的 Q64 投影、旧随机的整块参考开块门控分开核查。旧文件保留作为同题母路径对照，未经修订不得计入正式五档。两次运行间逐步核对用 `tools.response90_native_pair`（随机路径加 `--mother uniform`），最终验收用 `--require-complete`，不以排队或传输结束代替数据验收。

**当前只采单步响应：LLaDA 最多生成 512，Gemma 最多生成 1024。** 每题三条母路径正常生成到 EOS 或上限，各非终态的候选只试一步，不跑反事实后缀。[当前协议](request-q-response-sampling.md)；[实卡记录、数据位置、耗时估算与未完成项](../experiments/t2t/serving_slots/response90/README.md)。原生 B、原 FlowBlock W2 与独立随机四档的状态不能互相冒充。2B 仅在原生开块信号允许或后块已驻留可算时扫描。

**运行登记与核查。** n164 的 `results/first-step-90-llada512-gemma1024/registration.json` 固定本轮两种长度与题单摘要。用[轻量进度工具](../tools/response90_path_progress.py)核对终点文件数量；它不替代两个模型各自的逐步完整性审计。调试文件、题中断和旧 cap 不属于本轮 540 条正式路径。

[本轮采样的正式分片、无效批次和首题实卡对照](response90-collection-r2.md)。W2 接续作业已登记；等待接续与已有结果是两种不同状态。

**2026-12-01 归档边界。** A800 上的 LLaDA 每题收尾后增量搬到 `n32:/data1/gx/BDLM_Serving/results/response90-formal-20261130`，30 秒一轮，逐份核对 SHA-256，确认目标后才删除源。`native/`、`uniform/`、`flow2/` 为正式候选；`receipts/` 含试跑和冲突版本，不计数。H800 上的 Gemma 仍在 n164。两边分别运行[逐题汇总工具](../tools/response90_summary.py)，不把原始轨迹拉回 Mac。原生 LLaDA 题 01、02 在正式 worker 日志中分别有 22、72 个决策；多一次决策的 23、73 版本已隔离，不需为此重跑。

**参数归档（11 月 30 日）：** [三指标与消融证据](ablations/README.md)按实验版本拆分阈值、KV 可选份额/实际行数、开块、掩码、EOS 和写回编辑。此项仅整理已有回执，未启动推理。

**Gemma Q128 六道翻转题已重放。** [同源码跨卡、同卡收尾消融及逐题判错原因](ablations/gemma-q128-six-case-replay.md)。90 题回执为 A800 S 88 → H800 S 83 → H800 正式入口 82。第一段丢五题，第二段仅丢 HumanEval/163；对六道翻转题，H0 上历史融合实现与 v1 物理轨迹逐步相同。不外推到全部预算，不覆盖正式成绩。

**当前用卡白名单（11 月 30 日，取代下文旧配置）：A800 只用物理 2、3 卡，不占卡。** 0、1 卡已让出，不能用于新任务、续跑或重试；4–7 也不在白名单。n164 仍只用 H800 的 0、4 卡。原 A0/A1 的已完成同卡配对可保留；中断题在新卡将两臂一起重跑，记下实际物理卡，不跨卡拼接半对。

**当前定版指令：EOS 是最后一项行为验收。** 通过后直接采用 [Fixed Request v1 的两个固定实现](../experiments/t2t/serving_slots/ordered_p/fixed-request-v1.md)，不继续加特性。完整 90 题逐档封存；证据不齐标待验，不用父版代填。版本身份与各档成绩独立，输给已有基线不是另起搜索的理由。

**11 月 30 日，Gemma Q256/Q512 的 90 题基线差异。** [逐题升降、按基线长度分组与账单拆分](../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md#gemma-paired-full-block-and-two-block-comparisons)。Q256 和原生均 85/90，各独对两题；固定版净多 58 次 decoder、少一次生成期 encoder。Q512 对 Flow W2 的宏 TPF 差 −0.613，不由少数长题拖低：最长 23 题差 +0.504，其余 67 题差 −0.996。即使在最终输出 IDs 相同的 38 题里，固定版 TPF 仍是 7 胜、7 平、24 负。三组对照都匹配冻结任务、种子和 prefill 长度；旧基线没有当时的输入 token IDs，不宣称跨方法逐 token 输入验证或同卡。没有换档或新增推理实验。

**11 月 30 日，LLaDA Q64 同题对照已逐题核对。** [分组表与账单](../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md#llada-q64-what-changes-on-the-same-requests)。相对原版 IBS C64，固定版 TPF 在 87/90 题更高，但每轮实算 62.34 行对 20.93 行；相对每轮 64 行的原版 Flow W2，TPF 在 71/90 题更低。固定版对 Flow 的正确数原 30 净增 3，新 60 净减 2，不认定有稳健质量优势。两组对照均匹配输入 token、种子与任务标识；仅单列的 6 对 Flow 为同 H4。利用封存记录核对，不重跑推理、不重新开放算法搜索。

**11 月 30 日 16:24（上海）：固定版统一入口已通过同卡重放。** [调用示例](single-request.md#fixed-request-v1)和[两种模型的账单验收](../experiments/t2t/serving_slots/ordered_p/fixed-request-v1.md)。H0 两题 Gemma Q128 各有一次生成 encoder；H4 两题 LLaDA Q64 都实际用了双块。输出、N、F、实算 Q 均匹配封存件。30 项接口测试通过，不涉及模型推理。两张 H800 已恢复官方占卡；正式评分无缺档，本次不重测 90 题、不做换档。

**11 月 30 日 15:15（上海），固定预算正式成绩已齐：10/10 档，各 90 题。** [三项指标、原 30 / 新 60、基线与图](../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)。LLaDA 最后两档 Q32 为 76/90、TPF 5.124、TE 13.24%；Q64 为 75/90、7.638、8.10%。每档 84 题在 A800、6 题在 H4，同题不同消融臂均在同一物理卡；六个小档探针不计分。Gemma Q256 持平原生质量（85/90），TPF 未追平；Q512 比 Q256 的宏 TPF 高，但少答对两题。H0 已补真正硬限的 Gemma Q128 IBS，H4 已补 LLaDA 同卡 Flow 诊断。2B 的历史 IBS 对照仍标 nominal；Gemma Q128 不声称与旧父版等价。H0/H4 恢复占卡；A2/A3 已结束，无占卡。未启动换档、Serving 或曲线拟合。下文带时间戳的条目保留当时状态。

**本轮交付只限固定预算最终版（11 月 30 日，优先于下文旧计划）。** 每个请求从开始到结束固定一个 Q：LLaDA `4/8/16/32/64`，Gemma `32/64/128/256/512`。`2B` 同轮全算两块是固定档；小档没有额外 OPEN32 配额。不重搜阈值或份额。只补统一代码的同卡验收与冻结 90 题对照；阶段结果必须区分父版实测、逐题等价复用和新代码实测。定版后也不自动转入换档、预算组合、Serving 或响应曲线，等用户另行恢复。

**11 月 30 日，消融决策。** [固定预算候选、哪些结论可归因、最后三项验收](../experiments/t2t/serving_slots/ordered_p/freeze-decision.md)。冻结的是选位和计费规则，不是十档已验证的性能曲线；新结果须与相同协议的父版对照，不重新扫 `p`。

**11 月 30 日，Gemma 五档已接到同一请求对象，尚未取得组合版 90 题。** [实现](../experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py)在同一份模型缓存、逐块采样器和验证游标上执行，无需按档位切换解码器。普通轮统一调用 `ordinary_call`；只有预算足以覆盖两整块时才提前使用下一块。末轮验证真实投影，双块采用块间因果注意力和分块 MoE，推进 encoder 时换掉旧 decoder KV。[七项控制流测试](../tests/test_gemma_combined_request.py)已在 n164 的固定 Gemma 环境运行，CUDA 不可见、没有模型生成；不能代替 GPU 轨迹对照。固定入口拒绝中途换档，待固定端点完成验收再测切换。

**Gemma Q64 已核实同卡 IBS，不必重跑基线。** [逐题比较](../experiments/t2t/serving_slots/ordered_p/gemma_h0_ibs_q64_compact.json)。n164 H0：候选与实限 IBS 都为 81/90，各独对 7 题；候选和 IBS 的 TPF 为 8.121 和 11.050，实际 decoder Q 为 243,490 和 196,051。原 30 为 29 对 28，新 60 为 52 对 53。H0 观察实验 worker 完整、launcher 收尾失败的旧回执仍保留。两者是不同算法的同卡观察，不是“取消纯写回就能节省差额”的因果证据。

**11 月 30 日，LLaDA 五档组合入口进入实现验证，不是新 GPU 成绩。** [候选入口](../experiments/t2t/serving_slots/ordered_p/llada_combined_request.py)用同一份请求状态和 KV 账本运行固定 Q4/8/16/32/64。沿用单块有序候选及双块因果，前缀到达 EOS 后停止采样并付清实际欠账；仅在双块轮，已无 MASK 的块首次写回可对已投影的 dirty 行做 T2T，再次编辑必须再次付费。[状态机测试](../tests/test_llada_combined_request.py)覆盖四个单块档与旧 EOS 规则逐事件等价、无 EOS 双块与首次写回规则逐事件等价，以及同轮双块后 EOS 付清前后块欠账。这里只验证控制逻辑，没有运行 CPU 生成，也没有组合版的冻结 90 或混合预算结果。下一步用同设备真实推理做逐步验收，尤其是 Q32/Q64 收尾与两规则交互。

**11 月 30 日，LLaDA Q64 配对 90/90，保留写回兼做 T2T 为候选。** 不改两整块的 Q、块因果掩码、阈值或后块保底规则，只在已无 MASK 的物理块第一次写回时，让已实算的 dirty 行可参与 T2T。一旦改 token，新的 KV 仍须实付。H4 同卡正确数 71→73（原 30：25→25；新增 60：46→48；独对 3、独错 1）；宏 TPF 7.619→7.726，decoder TE 7.82%→8.16%。实选 decoder Q 从 507,501 降至 473,304，生成 F 从 8,136 降至 7,591，交付 token 也从 39,711 降至 38,599。逐题 TPF 升/平/降 14/67/9；单题最多节省 414 F，占净省 545 F 的 76%，但逐题宏均值剔除任一题仍为正差。不要把首次不同采样点的 707 个新增采样行解释为多算了 707 Q，也不要把“仅 4 题在首个干预轮发生编辑”解释为全程只有 4 题编辑。离历史同档 Flow W2 的 74/90、10.006、11.61% 仍有差距。两模型三小档的 `p`、提前 OPEN32 和收尾对照均无需重跑；后续先解决固定预算轨迹的实际工作量和质量重复性，再做切档。

**11 月 30 日，Gemma Q64 写回观测完成。** H0 未改算法的对照与观测臂 90/90 逐轮完全相同：81/90（原 30 对 29、新 60 对 52）、TPF 8.121、TE 13.50%。历史 A2 同配置为 85/90、8.210、13.52%，同题历史限额 IBS 是 81/90、11.050、17.65%。不能宣称 Q64 的质量优势已复现。写回后同一位置、同一输入的下次实算 top-1，对于新接纳行有 35,969/36,200 相同，冷噪声只有 17,336/32,678；这不是跳过写回的验证。worker 退出 0，旧 launcher 的后验入口不兼容，随后 holder 启动超时，退出 70；[独立复核及原状说明](../experiments/t2t/serving_slots/ordered_p/gemma_ordinary_factor_h0_conclusion.md)。10:31 另以项目 `gpu-hold start 0 --timeout 180` 恢复占卡，之后核验 PID 2476655 在 H0 持续运行超过四分钟、心跳迭代递增、为唯一计算进程。未改写原始收据。

**11 月 30 日，固定 Q64 同卡实验登记。** H0 的 Gemma [有序 MASK 写回诊断](../experiments/t2t/serving_slots/ordered_p/gemma_ordinary_factor_stage.md)已在 6 道先验资格题上验证旁路观测完全不改输出、物理调用、RNG 及缓存写入，进入冻结 90；它不是候选算法。原轮选 MASK 的 8 对不符合用户规则，已停止隔离。H4 的 LLaDA 在原有两整块的 forward 上，允许一个刚完成块的首个脏行写回顺带参与原生 T2T，所有新编辑重新欠账；旧阈值和后块不做第二次保底的规则不变。物理因果与同卡历史对照均通过，固定资格题 #1/#3/#5 的首次额外采样分别产生 0/0/1 个编辑，已开始完整 90 对。H4 运行目录（n164 结果根下）`ordered-mask-right-prefix-1130-v1/llada-q64-joint-factor-h4-r2/H4`；v1 在比较器缺字段时报错，未计分。资格题不替代正式结果；最终主指标按全 90，不只看双方答对的题。

**11 月 30 日：固定预算的差距不只是 Q 没装满。** 在同一冻结 90 题，保持每题交付和实际 decoder Q 不变，即使打破依赖、把 Q 完美排满，Gemma 收尾合并版 Q32/64/128 的宏 TPF 上限也只有 4.911/8.508/14.755，仍低于 IBS；LLaDA Q64 单保底上限 8.128，仍低于 Flow W2 的 10.006。只给纯验证免单同样不能使 Gemma 三档追平。Q64 合并版的 4252 F 已逐题归类；不要误填到旧的关闭组。这些是账单上界，不是新算法实测。[逐题账单、公式与复算](../experiments/t2t/serving_slots/ordered_p/paired_results/fixed-gap.md)。

**11 月 30 日，本轮六卡队列全部结束。** LLaDA Q8、Q16 各自两组 90 题逐 token 一致、均为 75/90。TPF 分别 `2.556→2.631` 和 `3.735→3.809`，TE `33.37%→33.82%` 和 `24.65%→24.82%`；分别净省 281/120 F、1928/1202 实选 Q。结合 Q4，三个小档均保留相同收尾规则，尚未证明质量随预算增长。Gemma 三个小档收尾合并与同卡对照相比 TPF 均有增加，但仍明显慢于同档 capped IBS（此处“慢”仅指 TPF）。不开启历史队列或混合预算；n164 H0/H4 已恢复 holder，A0–A3 已释放且无占卡。[三项指标、大表和图](../experiments/t2t/serving_slots/ordered_p/paired_results/README.md) · [LLaDA 三档和原30/新60](../experiments/t2t/serving_slots/ordered_p/paid_eos.md)。

**11 月 30 日，Gemma Q32 的缺项已补齐。** H0/H4 各完成 45 个同卡配对，`p=1/4`，不开后块。最后一次写回顺带验证前缀：79→82/90，TPF 4.804→4.846，TE 15.50%→15.42%。三题由错变对，均在新增 60 题；没有由对变错。总 F 少 39，但 decoder Q 多 567；不能声称省行或追平同预算 IBS。两卡已恢复 holder。[三档同卡证据和来源](../experiments/t2t/serving_slots/ordered_p/gemma_closing_evidence.md)。

**2026-11-30 08:50（北京时间），六卡固定预算收尾复验已出数。** 不提前开块，不重搜 `p`，不测混合预算。n164 结果根目录 `/data1/project_data/gx-erqw-20261123/results/` 下：

| 新任务 | 分片 | 正式原始回执（相对结果根目录） |
|---|---|---|
| Gemma Q32，`p=1/4`，末轮写回是否合并前缀验证 | H0/H4 各 45 对 | `gemma_q32_closing_h.IkLHcgvf/{H0,H4}/stdout.ndjson` |
| LLaDA Q8，`p=1/8`，到 EOS 停采样并写清 KV 对原策略 | A0/A1 各 45 对 | `ordered-mask-right-prefix-1130-v1/llada-paid-eos-a.wNRn3UU7/{A0,A1}/stdout.jsonl` |
| LLaDA Q16，同一协议 | A2/A3 各 45 对 | `ordered-mask-right-prefix-1130-v1/llada-paid-eos-a.wNRn3UU7/{A2,A3}/stdout.jsonl` |

每档独立覆盖含原 30 的冻结 90，不把不同档的分片合成一个样本集。登记时三档均有真实配对，尚未形成新的 90 题结论。A800 4–7 未使用，A800 不占卡。不要把空的启动尝试拼入正式结果。

**11 月 30 日，LLaDA Q4 收尾正式实测通过。** 不提前开块，冻结 `p=1/8` 与 `.85/.50`。每题在同一张卡上跑原策略和“到 EOS 停采样、写清剩余 KV”，六张卡共 90 对。两臂均为 75/90，90 题逐 token 相同；TPF `1.596→1.660`，token efficiency `40.89%→41.80%`。原 30 为 25/30，新增 60 为 50/60，两组都省 forward。实付 83 次终端写回后，净省 624 次 forward、2,463 行 decoder Q。Q4 保留该规则；不可将其他预算的回放视作同等验证。旧份额/开块队列不重开；目前 Gemma 的补项是固定 `p=1/4` 下 Q32 收尾合并的同卡对照，不是重搜 `p`。[同题账单和基线](../experiments/t2t/serving_slots/ordered_p/paid_eos.md#measured-q4-paired-frozen-90)。

**Gemma 固定 `p=1/4` 的收尾对照已对齐。** 历史 90 题 Q64 和 Q128 的最后一轮写回兼做部分验证，都没有改变逐题正误，TPF 分别 `8.068→8.210`、`13.047→13.418`；这是同题同卡比较，不是新跑两组，也未追平 IBS 的 TPF。Q32 同一比例只找到关闭组，不能借用 `p=1/8` 开启组补齐。[原 30 / 新 60 和来源](../experiments/t2t/serving_slots/ordered_p/gemma_closing_evidence.md)。

**11 月 30 日，固定预算入口与有偿 EOS。** 清查 n164 H0/H4、A800 A0–A3 时未发现遗留推理任务；没有终止其他项目进程或重开旧参数队列。LLaDA 新入口在四题五档、20 组真实 GPU 路径上与原策略逐轮相同。独立的尾部实验只改停止条件：当前块从左边到 EOS 都已解码时停止采样，所有待写 KV 都按本档预算实算。Q4 在四道 A800 配对上分别省 2、4、5、0 次 F。全 90 的五档离线账单与真实小样本分开，Q4 优先正式复测，Q64 收益太小不重复。原 30 题仍包含在 90 题中；不做混合预算，也不改开块信号、份额或阈值。[协议、对照及来源](../experiments/t2t/serving_slots/ordered_p/paid_eos.md)。

**11 月 30 日，Q64 的六卡干预诊断已完成。** H0/H4 四对复现了同卡封存母版，A0–A3 四对为各自同卡的独立对照。8 个被暂缓的后块自然写入（7 个有 KV，1 个冷位置），在头块写入获得实际 KV 刷新后，下次作为 MASK 实算仍全部选回原 token 且超过 `.85`。两臂 8/8；TPF 4.794→4.974，TE 6.72%→7.27%，其中一题少 38 次 F、另外七题合计多 3 次 F，不能外推到完整 90。原母版 90 题中 12,338 个交付位置有此类首写，661 个后来换成不同 token，但这不是未落笔时的二次预测。保留过阈值的自然写入，不推广双确认；不重新搜索阈值、`p` 或作混合预算。H0/H4 恢复本项目 holder，A0–A3 空闲无占卡。[协议、数字及来源](../experiments/t2t/serving_slots/ordered_p/llada_successor_fork.md)。

**11 月 30 日 07:46，清查旧任务并登记 Q64 后块首次写入诊断。** n164 的 H0/H4 只有本项目 holder，A0–A3 无 GPU 进程，A4–A7 是其他项目，均未终止。原 S-only 的四档 `p` 和固定 `p` 的开／不开块对比已封存，不重跑。新诊断预先固定 8 个题号，在同一块卡上配对，只留住第一个自然高置信后块写入的一行 MASK，观察下次真实预测；完整账单和物理掩码沿用原执行器。小样本和 90 题成绩分开；没有完整 GPU 回执前不报告结果。[协议](../experiments/t2t/serving_slots/ordered_p/llada_successor_fork.md)。

**11 月 30 日 07:34，Gemma Q64 同卡对照收齐，本轮队列结束。** 同一 A0 上固定 `p=1/4`：S `85/90、8.068 TPF、13.48% TE`，边界首轮只投影 32 行的 D `83/90、8.094、13.53%`。D 独对 2、S 独对 4；原 30 从 29 到 27，新 60 为 56 对 56。58 个请求共有 83 次边界调用；D 总 F 少 110，decoder Q 少 8,953，交付 token 也少 1,096。小幅 TPF 提升不值得用两个正确答案交换。Q64、Q128 均保留不开块，不调阈值、不重新搜索 `p`。A0–A3 均已释放；n164 H0/H4 同卡 holder 已核实。未重启历史任务或开展混合预算。[Q64 全部配对](../experiments/t2t/serving_slots/ordered_p/paired_results/gemma-boundary64-d.json) · [含同预算 IBS 和适用档位原生/Flow 的大表与图](../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)。

**11 月 30 日，Gemma Q128 的边界 32 行对照已完成。** 同一 A1 上新跑 S 和 D 各 90 个请求；资格 6 题不重复计入。不开块 S `88/90、13.047 TPF、11.97% TE`，边界首轮 32 行的 D `86/90、12.727、11.57%`。55 题跨过边界，77 次边界调用；D 独对 0，S 独对 2（原 30 和新增 60 各 1）。尽管首个边界轮变窄，总生成 forward 增加 157、实选 decoder Q 增加 12,055。对这一档保留 S；S 和 D 的模板、种子和现跑 GPU 相同，不能把历史参考轨迹说成在同一物理卡生成。[90 题配对与分组](../experiments/t2t/serving_slots/ordered_p/paired_results/gemma-boundary128-d.json)。

**11 月 30 日 06:59，LLaDA Q64 双整块同卡对照已封存。** 前块尚有 MASK 时，保留后块所有过阈值的写入，但不再硬填一个未过阈值的后块 MASK。前后块的投影、物理块因果掩码、阈值 `.85/.50` 和头块保底均不变。冻结 90 题中有 83 题真正发生不同写入。H800 上逐题配对：原策略 `62/90、7.099 TPF、6.58% TE`，改动版 `71/90、7.619、7.82%`。改动版独对 14 题、原策略独对 5 题；原 30 从 18 到 25，新 60 从 44 到 46。两臂均无算法失败；总生成 forward 从 10,091 降至 8,136，实际 decoder Q 从 623,759 降至 507,501。可以保留此改动作为 2B 候选，但仍未达到已归档的 Flow W2（`74/90、10.006、11.61%`）；不要用异卡原策略的 `65/90` 来估计这次收益，或据此宣称所有预算定版。H0、H4 两分片正常退出、恢复各自 holder。[配对账单与两个子集](../experiments/t2t/serving_slots/ordered_p/paired_results/llada-joint-fallback-q64.json) · [更新后的对照图表](../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)。

**11 月 30 日 06:40，Gemma 边界对照。** Q256 的固定 S、尾部提前开 L、边界首轮只计 32 行的 D 分别为 `83/24.252/8.69%`、`83/22.676/8.97%`、`83/23.520/9.02%`（正确数/90、宏平均 TPF、decoder TE）。D 与 S 的逐题对错完全相同，43 题输出 ID 改变。D 有 56 题实际经过边界，34 题无任何干预且复用 S，共 80 次边界调用；没有扩大为 90 道全新生成。A3 已释放。[Q256 审计数据](../experiments/t2t/serving_slots/ordered_p/paired_results/gemma-boundary256-d.json)。Q32 则是同一次物理 forward 的不同标签；原 90 题 79 次边界，另有 A2 五题 GPU 等价检查，不能当成新跑 D90。[Q32 证据](../experiments/t2t/serving_slots/ordered_p/gemma_boundary32.md)。

**11 月 30 日 06:25，新实验换卡。** H0/H4 交接前只有已登记 holder；A0–A3 检查时为空，没有终止任何第三方任务。原 `p` 搜索与固定份额 S/L 对比不重跑。LLaDA Q64 在 n164 `results/ordered-mask-right-prefix-1130-v1/llada-q64-secondary-fallback-h-v1/` 启动。同 H 卡上两臂用同题和种子、实投两个物理块、原掩码和 `.85/.50` 阈值。仅在前块仍有 MASK 时，实验臂不额外接受未过阈值的后块 MASK；头块本来的保底和所有自然过阈值的 MASK/T2T 均不变。不同于推迟开块或改采样阈值。

该项是独立的 90 题归因，不预设能修复相对 Flow W2 的差距。每臂每执行一次采样只调用一次原生 sampler；非收敛保留。前后两臂首次分叉核查实际采样行、原生 proposal/置信度摘要、Q/F 和落笔差异；仅两分片都正常退出并通过 90 题哈希审计才出正式点。[执行器](../experiments/t2t/serving_slots/ordered_p/llada_joint_fallback.py) · [结果汇总](../experiments/t2t/serving_slots/ordered_p/llada_joint_fallback_report.py)。

**11 月 30 日，固定预算补测已齐。** LLaDA 的 Q4/Q8/Q16 均验证了先刷清前块
KV 再提前开块。相对各自同卡的直接开块，净多答对 7/8/11 题；但相对不开块仍少
26/26/16 题。Q4 的同卡 L 为 40/90，图中原 H800 L 为 38/90，不混算。
[三档完整数据与归因边界](../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md)。
Q4 两个 A800 分片各 45，完成后不占卡；H800 的 0、4 卡已恢复占卡。
固定预算质量优先时保留不开块；这不是全部预算已胜过基线的声明。

**11 月 30 日，同卡 Q16 补测。** LLaDA 在相同的尾部开块条件下，直接开块为
50/90、3.662 TPF、17.26% TE，先付清前块 KV 更新再开为 61/90、3.772、17.43%。
不开块是 77/90、3.705、24.81%。提前开块的损失不只来自待刷新的 KV；
质量优先时，固定 Q16 仍选不开块。原 30 和新 60 的结果、配对输赢和全部计算量见
[Q16 分析](../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md#fixed-q16-result)。
两张 H800 的逐题审计通过并恢复占卡。旧搜索不要重启。

**11 月 30 日：两模型十个固定预算点已齐，尚未定版。** [只看冻结算法与基线的图](../experiments/t2t/serving_slots/ordered_p/paired_results/selected-policy.png)保留实际测量预算，不把原生推理画成所有预算下的实测值。LLaDA Q32 同阈值 `.85/.50` 的不开块 S 为 76/90、5.106 TPF、13.03% TE，提前开块 L 为 67/90、4.671、10.64%；历史强 W1 不是这个母版。LLaDA 三个小档 S 的三项均超过同档 capped IBS，但 Q64 不如 Flow W2；Gemma 三个小档 S 质量高于 IBS、TPF 低于 IBS。LLaDA Q8 先付清头块 KV 债再开（C）为 50/90、2.421、21.42%，比 L 净多 8 题，但 S 独对 26 题、C 独对 0 题。26 题里的 19 题，C 的首个分叉 token 是在后块写入、晋升后未被再次采样；全体 90 题中为 53 题，不能据此单独解释质量差距。详见[执行轨迹与分组](../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md#fixed-q8-result)。Q4 与 Q16 的 C 保持同阈值、同一套付费规则。此阶段仍不跑混合预算。

**11 月 30 日：LLaDA 统一 Q64 已封存。** 冻结 90 题、`.85/.50`，两整块间有因果掩码，无独立开块调用。正确 65/90（原 30 为 21，新 60 为 44）、宏 TPF 7.120、token efficiency 6.68%；同题 Flow W2 为 74/90、10.006、11.61%。逐题比较是本法独对 5 题、W2 独对 14 题，TPF 本法高 14 题、低 74 题、平 2 题。9,797 次调用确实投影 64 行，总计 10,517 次生成 forward，故不是名义 64 实际只算一块。两块可见性和实算行数验证通过，不代表这个执行策略有收益。详见[冻结总表](../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)和[封存账单](../experiments/t2t/serving_slots/ordered_p/paired_results/llada21-v5-2b.json)。不要用旧 `.90` Direct 2B 或强 W1 覆盖此行；A0 完成后不占卡。

**11 月 30 日 05:00（北京时间）：固定预算正式评测和开块归因。** 保留 LLaDA `.85/.50` 的 Q32 S/L（A1）与 Q64 双整块（A0）；后者只有一个公共 2B 行为，不造两个对照点。不要恢复旧 frontier、阈值搜索或混合预算。Gemma 的[统一 Q256 开/不开](../experiments/t2t/serving_slots/ordered_p/gemma_q256_open.md)和[统一 Q512 与 W2](../experiments/t2t/serving_slots/ordered_p/gemma_q512_s.md)已封存；[主表/图](../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)与[小档 IBS 归因](../experiments/t2t/serving_slots/ordered_p/gemma_ibs_gap.md)分别报告。LLaDA 的[同状态首次 OPEN 诊断](../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md)已用 90 题 × 3 档核实：头块写回的可见性会改变后块写入，但不等同于最终分数上升。端到端单变量 C 在同一个尾部信号后按常规 Q 先付清头块脏 KV，再独立用 32Q 开后块并采样。Q8 分 H0/H4（复用同卡原 L）；Q4 分 A2/A3（重跑同卡原 L）。S 的 p 不再搜索。H0/H4 结束由 holder 接回；A800 仅用 0–3，退出不占卡。资格样本和未封存分片不入主表。

**11 月 30 日：[LLaDA Q32 强 W1 / OPEN32 正式配对](../experiments/t2t/serving_slots/ordered_p/llada_bridge32.md)。** A3 冻结 90 已封存，S 逐题复现 stock `.45/.50/post16`；L 正确 72/90 对 S 的 79/90，decoder Q 多 15.0%，不晋升。D 只重标等价的 stock 边界调用；L 未早开的边界仍是 `ordinary`，不算 D。

**11 月 30 日：[LLaDA Q64 双整块诊断](../experiments/t2t/serving_slots/ordered_p/full2b_A2_RESULTS.md)。** 原始双块执行在冻结 90 题上是 66/90、TPF 6.476、TE 6.33%；同面板的 Flow W2 是 74/90、10.006、11.61%。双块执行的注意力掩码通过验证，但固定 64 行、只动后块输入时前块 logits 未逐位保持一致；这不是已通过请求级隔离验证的定版结果。旧 Q4 frontier 确认任务留在 n164 的两个 A1/A3 结果等待进程也已定点停止，不恢复旧队列，保留已有记录。

**11 月 30 日：[Gemma 不提前开块、同题逐项对比](../experiments/t2t/serving_slots/ordered_p/README.md#what-changed-on-the-same-tasks)。** 三档统一 `p=1/4` 相对零前缀，正确题净增 5、3、7，逐题 TPF 胜出 72、73、80 次。相对同档 capped IBS，Q32/64/128 的质量反转（赢/输）为 8/4、7/3、9/0，但每题 forward 增量中位数为 +18、+10、+4。Q32 的 MATH 子集净少 3 题。不能据此宣布小档胜出，更不能用它代替“开块 vs 不开”的配对测试。

**11 月 30 日：旧 A0/A2 搜索已停止，不再接力。** 两条退出码均为 143，部分结果不并入新实验。[Gemma 不开块的四比例消融](../experiments/t2t/serving_slots/ordered_p/README.md#gemma-frozen-s-only-grid)已核完 1,080 条，后续开块对照固定 `p=1/4`，三档相对同预算 capped IBS 均提高题数但降低 TPF。[Gemma Q512 双整块与原 Flow W2 配对结果](../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/README.md)单列。H0/H4 只在对应 `p` 母版回执完整、占卡归还且本模型比例冻结后，才运行同题 `S/L/D`；A800 结束不占卡。不能把探针成功或样本数到齐表述为正式开块结果。

**11 月 30 日：[单块 p 消融和配对 OPEN32 对照](../experiments/t2t/serving_slots/ordered_p/README.md)。** 四个 p 只在不开后块时搜索。冻结 p 后才比较不开与尾部开，二者都必须有同题 90 条；边界开只是归因对照。开块信号固定由上一普通轮结束时的 1/4 尾部状态给出，不搜索信号。两倍块预算直接双整块。

**区分按档选优与统一规则。** [两模型统一稀疏规则的冻结 90 题图、五档旧统一版和对照](../experiments/t2t/serving_slots/controls/coverage-profile-search/one-budget-rule/README.md)。这次是归并已有回执，不改正在跑的实验。LLaDA 小三档统一 `.85`、无可选前缀；Gemma 小三档用 `min(Q/B,1/4)`、统一关闭部分收尾验证。两者都是研究候选，不将原生和 Flow W2 接成其大档结果。

**11 月 29 日：先回到各预算历史强版本，再按 `0、1/8、1/4、3/8` 只改刷新比例。** [LLaDA 强版冻结 90 题图、阈值和回归诊断](../experiments/t2t/serving_slots/controls/coverage-profile-search/strong-parents/README.md)。保留两模型五档预算、同一 90 题与 2 张 H800、4 张 A800；H800 结束恢复 holder，A800 结束释放。先逐题核对母版；不能把换阈值、换采样/开块/收尾的旧点计作复用，或把不生效的比例算成有作用的参数。此前 `.50` 普通请求矩阵和[非统一的 24 配置图表](../experiments/t2t/serving_slots/controls/coverage-profile-search/fixed-share-comparison.md)保留为历史诊断。原生、IBS、Flow 均单列。

**上一轮：只消融固定可选 KV 刷新比例，不消融阈值；暂停置信度动态比例。** [90 题固定比例矩阵及同题得失](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md#当前实验只消融固定-kv-刷新比例)。Gemma 的零点 Q32/Q64/Q128 分别是 78/84/81 题；当时已测比例 `1/8、1/4、1/4` 分别是 85/85/88 题，TPF 4.879/8.210/13.418，尚未追平同档 IBS 的 TPF。LLaDA Q16 的零点 58 题优于 `1/8` 的 52 和 `1/4` 的 53，但仍比同档 IBS 少 14 题，不能定版。相邻比例与 LLaDA Q4/Q8 的探索记录已归档；当前补测以本页顶部的统一四比例矩阵为准。

**正式补测不按六题筛选。** [Gemma 含零点、IBS 和原生的图](../experiments/t2t/serving_slots/controls/coverage-profile-search/gemma-fixed-including-zero.png)每点 90 题。[非零比例分角色实算 Q](../experiments/t2t/serving_slots/controls/coverage-profile-search/fixed-share-roles90.json)核对 810 条请求记录，`1/8→1/4` 首次选位差异主要挤出可采样 MASK。新的 270 条零刷新记录各与注册的同卡阳性对照配对；该对照在 270/270 个请求的交付 ID、实际计费与轨迹摘要上和历史比例矩阵锚点一致。

**11 月 29 日，三档动态刷新完成冻结 90 核账：[正式表、首分叉和图](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md#置信度反馈的三档冻结-90)。** LLaDA Q16 仅取紧前物理轮反馈，51/90、TPF 4.562；零可选刷新为 58、4.009。Gemma 同块跨纯写回保留一次反馈，Q64 为 86、8.252，对照 85、8.210；Q128 为 83、13.142，对照 88、13.418。两模型不是同一有效期，不能拼成统一策略。Q128 五道失分首次分叉有两题多刷、三题少刷，不能归因于单向剂量错误；也不能凭 T2T 命中数定优。LLaDA Q16 和 Gemma Q128 的动态版不晋升。Gemma Q32 在未验收前不报正式指标。原生等价性、独立题单等平均剂量对照及其他固定档尚需验证，暂不进预算切换。

**11 月 29 日，跨纯写回保留置信度：[Gemma 两档六题及逐行核对](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md#动态刷新验证计划)。** Q64 / Q128 仍为 6/6，TPF 为 8.293 / 12.948；固定余量 1/4 的同卡对照为 8.420 / 12.399。Q128 前缀 662 Q，0 次 T2T、2 次撤销。233 次普通选位在公共状态机回放时完全复现；冻结 90 扩展 `gemma-mask-carry-a1a3-fixed90-v1` 与 `llada-q16-ordinary-feedback-h0h4-confirm84-v1` 要以完整回执归并，不按单卡进程或注册目录宣告完成。

**最新约定：阈值不可选参，前缀刷新份额由请求状态产生。** [冻结定义、公式和对照](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md)。LLaDA 五档沿用原生 MASK/T2T `.50/.50`；Gemma 沿用该模型原生采样/停止。共同开块候选固定最近同头轮新接受率 `>=.80`。下一轮可选前缀取紧前轮未解行实测置信度的补数；高置信少刷，低置信多刷。必刷不打折，未算的位置不构造 logits。以后的主表不使用历史按 Q 选优的阈值或手调前缀比例；历史表继续保留作对照。

**11 月 29 日 19:51，北京时间：[动态刷新验证计划与六题实测](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md#动态刷新验证计划)。** LLaDA Q16 提速但少对一题，补全 90；Gemma Q64/Q128 同分但 TPF 下降，先核查信号跨纯写回的有效期。大档另已核验两项固定预算 90 题：LLaDA Q64 把开块统计量换成紧前新接受率反而少对 9 题；Gemma 连续 RNG 的 Q512 相对 Q256 真实多算但无净收益。都不是动态前缀的正式 90 题成绩。

**11 月 29 日 19:28，北京时间：[同一 Request 的正式结果](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md#同一-request-的正式检验)。** LLaDA 新执行器固定 Q32、Q64 为 56/90、70/90，低于历史强 Flow 的 79、78。新执行器不是被选为默认的版本；优先查 Q32 单块的首个真实分叉，Q64 另行配对检验两种开块观测的差别。Gemma Q128 的新同卡 90 对只改 RNG，88→87 且 TPF 无增益，保留逐块播种。大档六题和 90 题必须分列；未跨过固定预算验收，不做混合预算或状态曲线拟合。

[先看一张图：当前值得保留的固定预算方案、超参、原生及同档对照](../experiments/t2t/serving_slots/controls/quality-first-shortlist/README.md)。这是冻结 90 题的独立选点，不是拼接出来的统一算法；同档另有质量与 TPF 取舍的点在图中标为空心圆。

**当前取舍（2026-11-29）：先保住质量优势，再尽量提高 TPF。** 每个模型、每个固定的实际 decoder Q 上限单独比较，参照同档有竞争力的基线和已有高质量版本，不只比较实验自己的父版。显著少答对的版本不能用更高 TPF 换取晋升；质量更好但 TPF 略低的版本保留。两者质量接近时，看同题配对、原 30 / 新 60 的方向，再比较逐请求平均 TPF；90 题上一题之差不是总体优劣的证明，也没有预设“允许丢几题”。同时披露实际 decoder Q 与 token efficiency；TPF 不等于墙钟速度。

**原生对照是每个档位的必报项。** LLaDA 原生 B32 是 **75/90、5.677 TPF、15.56% TE**；Gemma 原生 B256 是 **85/90、25.510、9.31%**。逐档列：相对默认原生的正确数差（及同题得失）、`本档 macro TPF / 默认原生 macro TPF`、与同档 IBS 及适用的 Flow W1/W2 的实际差距。小于 B 时默认整块原生不遵守这个硬上限，只作水平线，不把拆块后推算的 TPF 当实测；等于 B 可作同预算比较；大于 B 时同一上限允许原生执行，但原生只用 B，不等于实付相同。目标是在质量接近或超过原生的条件下让整条曲线靠近原生，能超过则保留真值，不截到 100%。不预设“接近”容许丢几题，不按 Q/B 外推。

[两模型五档对照图和重新生成方法](../experiments/t2t/serving_slots/controls/native-budget-targets/README.md) · [含原30、新60的数字](../experiments/t2t/serving_slots/controls/native-budget-targets/points.csv)。Gemma Q128 新版在固定现有输出、decoder Q 总量和 encoder 次数的前提下，即使不考虑任何依赖把 Q 理想装满，macro TPF 也只能达到至多 **14.755**，低于同档 IBS 的 **16.408**。进一步收窄差距要测哪些投影可以少做而不掉分；不是单靠合并已有 forward 可以解决。

具体起点：Gemma Q128 的 Live 父版 **88/90、13.047 TPF**；收尾时用写回余槽做部分有序验证的新版 **88/90、13.418**，冻结 90 逐题正误不变，但 8 题 token ID 不同，不能宣称实现等价。[分组、配对与复核说明](../experiments/t2t/serving_slots/controls/frontier-window/README.md#gemma-q128-partial-ordered-verification-at-close)。LLaDA Q64 以紧凑 Flow W2 **78/90、9.988 TPF** 为质量参照，不能用 `.8` 的 **59/90、8.343** 代替。它们是参照，不是把各档冠军拼成发布版。仍需一套执行逻辑完成两模型各五档的冻结 90 题比较，之后才进入切档与状态响应曲线。

两组中档例子（正确 / 90、macro TPF、pooled decoder TE）：LLaDA [Q16 的完整 16 位候选窗口](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-21-fixed-q16-frontier-width-16-versus-8) 为 **76、3.627、23.55%**，历史同档限额 IBS 为 **72、3.375、20.54%**；Gemma [Q64 的候选窗口](../experiments/t2t/serving_slots/controls/frontier-window/README.md#diffusiongemma-fixed-q64-90-paired-requests) 为 **85、7.192、12.10%**，历史限额 IBS 为 **81、11.050、17.65%**。后一版本虽慢仍值得保留；其原 30 是 29 对 28，新 60 是 56 对 53。两组 IBS 均是相同题目、种子的历史对照，不是本轮同卡同时新跑。这些数字不是对总体质量优势的保证。

**预算规则的收敛方向：** Gemma Q64 还有一条同样 85/90、TPF 更高的路径：[保留 Live 原采样与 EOS 验证，前缀份额从剩余预算 1/8 改为 1/4](../experiments/t2t/serving_slots/controls/gemma-factors/eos-prefix-dose-q64/README.md)，得到 **85、8.068、13.48%**。与上述前沿窗口相比，原30逐题正误完全一致；新增60只在 #78、#80 互换对错，不是同期同卡两臂。Q128 的 **88、13.047、11.97%** 也使用 1/4。下一项固定 Q32 仅把 1/8 调至 1/4，保留有凭据的原 1/8 参照 **85、4.879、15.63%**；不能先宣布一个常量已覆盖三档。B 与 2B 的开块、验证及两模型统一仍需另测。

**三档共同解释（从既有数据提出，不是重新运行 270 条）：** 对普通选位令 `α=min(q/B,1/4)`，强制写回与冷启动优先；在常规暖态从剩余额度分出 `floor(min(余量,B)×α)` 个槽位上限给当前物理块的连续已解前缀，仍为未解行留位。Q32、64、128 自然给出 1/8、1/4、1/4。三份同一设备的冻结记录可核对同一模型执行器、采样、EOS 与题单指纹；按逐题账本重算的正确数是 **85、85、88**，宏 TPF 是 **4.879、8.068、13.047**。相对历史同档硬限额 IBS，质量分别 +6、+4、+9，TPF 均较低。外部基线不是同期配对；这不是一个独立测试集，也不是当步响应预测。先与常量 1/4 正面对照再选规则，不外推到大档或 LLaDA。[原30、新60与完整90](../experiments/t2t/serving_slots/controls/frontier-window/gemma-subblock-pressure.json) · [含 IBS 的三指标图](../experiments/t2t/serving_slots/controls/frontier-window/gemma-subblock-pressure.png)。重画：`python -m tools.strong_parent_budget_curve . --plot <output.png>`。

**前缀的两项筛查：** [两模型高质量父版逐行账本](../experiments/t2t/serving_slots/controls/frontier-window/README.md#what-the-high-quality-parents-actually-spend-on-prefix)已将必须写回与可选前缀分开。Gemma Q32 在同卡六题把前缀上限从余量 1/8 改为 1/4，6/6 持平但 TPF 4.876→4.727，不扩跑。LLaDA 紧凑 W2 去掉一个干净远前缀行并保留可读 KV，六题 6/6 持平，TPF 10.154→9.659，输出也变短，不晋升。这两项均不是冻结 90 的新结果。

2026-11-29 12:04 北京时间：[LLaDA 固定五档、90 题实测及对照](../experiments/t2t/serving_slots/controls/frontier-window/README.md#five-fixed-budgets-does-looser-mask-admission-beat-the-baseline)。最后一档 Q64 是真实双块：`.8` 为 59/90、TPF 8.343、TE 15.15%；原版 Flow W2 为 74/90、10.006、11.61%，紧凑 W2 为 78/90、9.988、16.73%。`.8` 比同卡 `.9` 总体多对 2 题，但新 60 题少对 4 题，不采用这版双块规则。原版 IBS C64 的 14,004 次生成 forward 已逐次核对：最大实算 32 Q，72/90（含一个失败请求），不可说它使用了两个物理块。外部基线与同期双臂试验分列。下一项优先分离全块采样本身与阈值效应；暂不进入混合预算或轨迹拟合。

2026-11-29 11:48 北京时间：[Gemma Q64 同卡 stock IBS 对照全部90题](../experiments/t2t/serving_slots/controls/paid-agreement/README.md#q64-with-stock-ibs-closing-frozen-90)。两票一致正确数 83→77、TPF 10.715→11.803、TE 17.46%→18.24%；原30为29→29、新60为54→48，不作该档默认。Q32 六题 6→6、TPF 6.289→6.947、TE 11.45%→22.96%，输出 3068→1442，待余84确认。LLaDA Q4 刷新行允许编辑六题6→5，不扩测；Q32 剩余槽补刷六题6→6、TPF及TE均降，不扩测。H0 自有 holder 已恢复，A800 无占卡；LLaDA Q64 两片正在 A1/A3 实测，与 H0/SIX 一起归并后才可称90题。

2026-11-29 11:25 北京时间：[Gemma stock EOS 固定预算、逐题 TPF 拆分](../experiments/t2t/serving_slots/controls/paid-agreement/README.md#does-the-tpf-gain-reflect-fewer-forwards)。Q128 的 90 题 TPF 增量 +2.603，其中输出长度项 +0.496、forward 项 +2.108；质量差值的描述性配对区间跨 0。Q64 同算法六题 5→5，12.406→13.286，21.08%→22.52%，总 F 102→103，不当成全量结果。余84两片分别登记；不要以占卡、已分配或单个进程代表实题完成。

2026-11-29 11:12 北京时间：[LLaDA Q8 接收阈值中点的完整配对](../experiments/t2t/serving_slots/controls/frontier-window/llada-q8-midpoint90.json)。A1 原六题及 A1/A3 各42个不同题；同卡 `.9→.85`：71→73，TPF 2.499→2.659，TE 30.81%→34.26%；余84为65→67。与历史 capped IBS（72、2.364、29.36%）比，总分多1，原30为23对25、新60为50对47。不要与另一组 `.9→.8` 的不同硬件结果直接做单因素比较。

2026-11-29 11:09 北京时间：[Gemma 硬 Q128、stock IBS 结束协议，90题同卡三臂验收](../experiments/t2t/serving_slots/controls/paid-agreement/README.md#q128-with-stock-ibs-closing-frozen-90)。仅启用连续两次实测同意接收：正确数 78→79、TPF 15.349→17.952、TE 13.24%→16.27%；F 2495→2074，decoder Q 248692→210026；余84为72→73。观察但不应用的第三臂逐题与基线相同。质量有5救4丢，不宣称普遍改善；与历史 Live 88/90 仍有差距。原生结束协议与旧 paid-EOS 结果独立保存。

2026-11-29 11:01 北京时间：[LLaDA Q16 已付费 dirty 行参与编辑，90 题同卡对照](../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-paid-dirty-edit90.json)。刷新但不编辑→允许编辑：72→73，TPF 4.231→4.100，TE 28.13%→26.40%；独立84题 67→67。48个请求触发143次编辑，全程多用1,442次forward及17,789个decoder Q。这个开关不作默认。Q64 `.9/.8` 的84题确认按 H0/A1/A3 各28对预分；Gemma Q128 保留原生 IBS 结束逻辑的三个臂在 A0/A2 各42题，不替换先导六题。A0 的 Q4 预检从未启动模型，先释放给 Gemma，没有 Q4 退出码。

2026-11-29 10:52 北京时间：[逐题核对 LLaDA Q32 两份 Flow W1 对照](../experiments/t2t/serving_slots/controls/frontier-window/llada-q32-flow-w1-sensitivity.json)。同一 A2 `.8` 候选 73/90、TPF 5.575、TE 21.83%；对历史 W1 少 2 题，对另一次 W1 多 1 题；两份 W1 的 TPF (7.111、7.152) 均明显更高。均不是 A2 上与候选同期的 W1，不据此归因硬件。Gemma Q128 保留 stock IBS 的 EOS，仅增加两票一致接收，A2 六题 control/apply 均 6/6，TPF 15.271→17.447、TE 12.87%→16.00%、F 103→83；stock/observer 逐题一致。已批准用其余84题确认，六题不能代表全量。

2026-11-29 10:33 北京时间：[LLaDA 硬 Q16，A0/A1/A3 三片与先导六题全部验收](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-q16-midpoint-frozen-90)。同卡 `.9→.85`：74→75 正确、TPF 3.665→4.044、TE 23.76%→26.28%。余84是69→69，不能称质量改善已在余84复现。较历史同档 capped IBS (72/90、3.375、20.54%) 三项均高，较 Live (75/90、3.356、25.60%) 同正确数但效率更高。该版本不让已解行编辑；单独的 Q16 `.8` 付费 dirty 行编辑 84 对在 H0/H4 分片扩测。A1 的下个六题先导是 Q8 `.9→.85`，只在原28对收齐并核验后接力。尚未冻结跨两模型十档的最终算法。

2026-11-29 10:24 北京时间：[LLaDA 硬 Q4，冻结 90 题内容复核](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-q4-admission-frozen-90-content-replay)。`.9→.8`：74→75 正确，TPF 1.567→1.637，TE 39.45%→41.89%；原30少1、新60多2。历史同档 capped IBS 为 69/90、1.395、35.66%，Live 为 72/90、1.504、37.68%。A1/A3 的两个 42 对分片原始退出码缺失，逐题原始内容、登记和 GPU 身份已独立回放通过；不标作原始流水线正常退出，不重跑或替换题目。新启动器固定脚本副本。Q16 `.85` 在 A0/A1/A3 各有实际新配对，A2 续 Q32、H4 续 Q8；A800 不占卡。H0 的 Q16 付费 dirty 行编辑 v1 在首题校验失败，不算结果；`results/llada-q16-frontier08-paid-dirty-edit-h0-six-reuse-v2` 实收六对、退出 0、holder 归还。5→6 正确但 TPF 4.554→4.492、TE 34.72%→34.48%，正式确认要报告这个取舍。

2026-11-29 10:08 北京时间：LLaDA Q16 中间阈值 `.85` 在 A0 同卡六题比 `.9` 为 5→6、TPF 3.935→4.162、TE 28.57%→31.74%；**不能跨卡与 H0 `.8` 做单因素归因**。余 84 已按题号升序三等分至 A0/A1/A3（各28对），A1/A3 等同卡 Q4 `verified-summary.json` 后启动。原始目录 `results/llada-q16-frontier-admission085-a0-six-v1/run` 和 `results/llada-q16-frontier-admission085-confirm84-v1/{A0,A1,A3}`。[规则、低档和双块验证](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-q16-admission-frozen-90)。H0 的 Q64 六题两臂均 5/6，实测近九成 forward 同跨两块；这版暂不扩 90。新 Q16 付费行编辑先导只由 H0 执行，不要在 A3 重复启动。

2026-11-29：[LLaDA Q16、90 题](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-q16-admission-frozen-90)：MASK 接受阈值 .9→.8，76→72 题、TPF 3.620→4.231、TE 23.99%→28.13%；独立余 84 净少四题。与同档 capped IBS（72/90）成绩相同、效率更高；不能称作优于同卡父版。[Gemma Q64、90 题](../experiments/t2t/serving_slots/controls/frontier-window/README.md#gemma-q64-move-a-single-admission-to-the-unresolved-prefix)：在需要付费验证 EOS 的 IBS 父版上交换一次采纳位置，76→78 题，所有净增来自刻意筛选过的六题；独立 84 为 73→73、TPF 12.584→12.666。标准 capped IBS 为 81/90。两项都不作为算法定版的单独依据。Q64=2B 的 LLaDA 后续测试必须让两个 B32 块实际参与跨块因果注意力，不能复用断言“后块行数为零”的小档验收器。

2026-11-29：[LLaDA Q4/8/16/32 同六题、实际 Q 分账与编辑资格](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-four-budget-screen-what-the-refresh-actually-does)。放宽 MASK 接受条件使四档 TPF 均上升。但 `.8` 的强制写回占实际 Q 的 46.37% / 41.59% / 36.41% / 28.91%，两臂却均无已解行进入采样；`T2T > 0.5` 只是配置，并未执行编辑。同题限额 IBS 有 5/3/8/10 次已解位置改写；旧事件格式无法区分目标是否 MASK。六题表、完整 90 题和后续允许写回行参与编辑的实验必须分开。本轮并行边界仍是 H0/H4 和 A0–A3，不能给 A800 启 holder。

2026-11-29 09:38 北京时间：[LLaDA Q4 全宽前沿：只调低 MASK 接受阈值](../experiments/t2t/serving_slots/controls/frontier-window/README.md#llada-q4-change-only-mask-admission-on-the-full-width-frontier)六题验过 6→6，TPF 1.572→1.673，TE 40.26%→42.98%。余 84 已在 A1、A3 并行，每片已实写首个配对。原始件在 `results/llada-q4-frontier-admission-a3-six-v1/attempt-9Qlf07yN` 和 `results/llada-q4-frontier-admission-confirm84-v1/{A1,A3}`；三片未全部验收前不定版。此处的 90 是固定 Q、不是混合档位的结果。

2026-11-29 09:32 北京时间：Gemma [头块未全驻留也允许在已付费写回行采样，三档完整 90 题](../experiments/t2t/serving_slots/controls/frontier-window/README.md#partial-head-residency-frozen-90)验收完毕。Q32/64/128 正确数 76/82/82，相对同卡父版 −5/−2/0，三档 TPF 均升但均不及 capped IBS。不作为统一默认，下一项应从强对照做单因素。输入分片、每片双端退出码、原始两臂物理计数及历史 IBS 的题号、种子、提示词哈希均核对过。LLaDA 在固定全宽前沿上单改 MASK 接受阈值 0.9→0.8（T2T 为 0.5），H0/Q16 正式补集、H4/Q8 修复先导与 A3/Q4 先导分别记录，不并入此 Gemma 结论。A3 在 Q32 分片退出后接力，Q4 结果在 `n164:results/llada-q4-frontier-admission-a3-six-v1`。

2026-11-29 09:12 北京时间：放宽头块驻留门槛的 Q32/64/128 [六题筛查](../experiments/t2t/serving_slots/controls/frontier-window/README.md#removing-only-the-full-head-residency-condition)已有全账本。正式确认的 A0–A3 均已写回真实配对。原六题在 `results/gemma-paid-residency-three-six-v2`；余 84 在 `results/gemma-paid-residency-confirm84-{main,assist}-v1`。A0/A3 分别取 Q64 的偶数/奇数序位，之后分别取 Q32 的 `L[1::4]`、`L[3::4]`；A1 取 Q32 的 `L[::2]`，A2 取 Q128 全部余 84。L 是余 84 的升序列表，切分的是列表序位、不是题号。每档用 `tools/residency_confirmation.py <screen> --confirm <main> --assist <assist> --offers <Q>` 验收后才能发布完整数字。H0/Q16、H4/Q8 的 LLaDA 接受阈值消融是独立实验，不属于上述方法。A800 不启 holder。

2026-11-29 09:04 北京时间：[Gemma 同一规则 Q32、64、128 的固定 90 题](../experiments/t2t/serving_slots/controls/frontier-window/README.md#diffusiongemma-sample-paid-unresolved-rows-at-three-fixed-budgets)已核。复用纯写回中未接受行提高三档 TPF，但均低于同档 IBS，质量相对父版为 −1、−1、0；不定版。Q64 A0 缺原传输退出证明，已由原接收器逐字节重建 129 个文件，不能声称原传输退出已验证。下一项仅放宽头块全驻留门槛，固定六题同卡配对，运行目录 `n164:results/gemma-paid-residency-three-six-v2`，A1/Q32、A0/Q64、A2/Q128。A3 恢复 Q256 原分片；H800 只用 0、4，A800 只用 0–3、任务结束不占卡。仍不启动混合预算或响应曲线拟合。

**2026-11-29：[LLaDA 在前沿选择上固定预留 1/4 余量刷新前缀](../experiments/t2t/serving_slots/controls/frontier-window/README.md#does-reserving-a-quarter-of-the-remaining-seats-for-prefix-refresh-help)。** Q8 六题正确数持平，Q16 只有 #55 由错转对；两档 TPF 和 TE 均下降。不作为统一默认，也不使用这六题外推 90 题质量。逐层 Q 已核实。

**2026-11-29：[Gemma 稀疏预算 32/64/128，隔离旧噪声 KV 的 90 题确认](../experiments/t2t/serving_slots/controls/frontier-window/README.md#frozen-90-delayed-noise-only-writes)。** 每档都比父版提高 TPF，但质量分别少 5、少 3、持平；相对各自限额 IBS，三档 TPF 都低，Q128 高 3 题但 TPF 为 14.708 对 16.408。Q32 原 30 题从父版 30/30 跌到 24/30。不能设为默认；区分同卡消融和历史 IBS 对照。

**2026-11-29：[Gemma Q512 暂缓无用后块，冻结 90 题](../experiments/t2t/serving_slots/controls/fixed-step-endpoints/README.md#gemma-q512-defer-opening-on-an-accepted-head-eos)。** 当前头块草稿已经接纳 EOS 时，暂缓这一次可选开块。同卡 85/90 持平、TPF 26.250→26.339、TE 8.74%→9.39%，实算 decoder Q 少 6.98%，但 forward 多了 3 次、4 题输出 ID 改变。按质量与成本归档，不满足逐 token 等价，也不能当作十档统一定版。

**2026-11-29：[Gemma Q512 双块逐步接口冻结 90 题](../experiments/t2t/serving_slots/controls/fixed-step-endpoints/README.md)。** 对照是紧凑 `active_w2`；与逐步接口同卡输出、注意力掩码与实算账全等，85/90、TPF 26.250、TE 8.74%。提前算的 99 个后块中 43 个最终交付，56 个作废；不能把作废的后块投影算成可省去整个 forward。

**2026-11-29：[DiffusionGemma 固定 Q64 前沿窗口，冻结 90 题](../experiments/t2t/serving_slots/controls/frontier-window/README.md#diffusiongemma-fixed-q64-90-paired-requests)。** 对同卡父版，82→85 题，TPF 6.468→7.192，TE 11.11%→12.10%；历史同档 capped IBS 为 81/90、11.050、17.65%。新增60题净质量持平。2,055 次纯写回中，没有一次只写未接纳的噪声行。保留选位发现，不作为十档统一算法定版，不启动混合预算或曲线拟合。

**2026-11-29：[两个噪声行实验分别验收，均不进入统一默认路径](../experiments/t2t/serving_slots/controls/gemma-factors/one-row-noise/README.md)。** 延迟一行写回在 Q32/Q64/Q128 对各自同卡父版分别净少 9 题、多 2 题、持平；三档 TPF 均没有超过限额 IBS。保留旧噪声 ID 是不同的干预：Q128 完整 90 题从 88 降至 83，TPF 13.047→12.344，TE 11.97%→10.95%；不可与前一种干预的 83/90 父版直接比。LLaDA 的[实算硬 Q4 验收](../experiments/t2t/serving_slots/controls/llada-q4-strict-fixed90/README.md)为 72/90、1.504 TPF、37.68% TE。

**2026-11-29：[LLaDA hard Q64，当前头块生成过且仍保有 EOS 时暂不开后块](../experiments/t2t/serving_slots/controls/llada-flow-eos-open-veto/README.md)。** 同卡配对覆盖冻结 90 题（两张 H800 各跑 42 对，另有已封存六对）。相对紧凑 Flow W2，90/90 交付 token 序列完全相同，正确数 78、TPF 9.9885、生成 F 5,558 不变；70 题少投影，合计少 3,136 Q，TE 16.730%→16.950%。这是行数节省，不是实测延迟提升，也不是统一方法已定版。

**2026-11-29：[Gemma 三个硬预算的 90 题刷新账目](../experiments/t2t/serving_slots/controls/gemma-factors/README.md#which-writes-buy-a-forward)。** Q32/64/128 中，未采纳且只有噪声 ID 改变的行分别占全部 decoder Q 的 25.29% / 29.38% / 35.04%（只计后续偿还）。但 1,576 / 865 / 486 次纯刷新 forward 没有一次只为噪声行服务。少算噪声行不等于直接省一次 forward；不改变真实解码、T2T 或撤销的写回义务。

**2026-11-29：[等到当前块连续解出一半再开后块，两模型同组六题](../experiments/t2t/serving_slots/controls/prefix-open-gate/README.md)。** 两个实算上限分别为 LLaDA Q64、Gemma Q512。对各自同卡父方法，LLaDA 多 4 F、多 32 Q；Gemma 少 2,816 Q、却多 5 F；两边 TPF 都下降。六题都答对不能说明质量等价。这条开块限制不扩到 90 题，不作为统一算法的硬条件。

**2026-11-29 03:33（UTC+8）：**[LLaDA Q8 三种首次开块宽度，同 90 题附图](../experiments/t2t/serving_slots/controls/llada-small-admission-width/README.md)。严格 Q8 为 72/90、2.300 TPF；开块放宽到 16/32 后分别为 71/90、2.434/2.868。IBS 同硬预算为 72/90、2.364。没有哪一组在同一硬上限下同时胜出。[Gemma Q64/Q128 同组 6 题三次确认对照](../experiments/t2t/serving_slots/controls/gemma-live-reject-three/README.md)：Q64 变慢；Q128 未少一次 forward，付费 Q 增加，不扩大。正式请求可用[预登记的历史 F 均衡分片](physical-q-batching.md)并行，不改变单请求算法或已运行的作业。

**2026-11-29 03:23（UTC+8）：**[LLaDA 硬 Q64 后块重复提案确认，完整 90 题](../experiments/t2t/serving_slots/controls/llada-successor-confirmation/README.md)。六题正收益大部分没有在另外 84 题上复现。90 题 strict→候选：68→71 正确，TPF 7.636→7.750，TE 10.01%→10.03%；Flow W2 仍为 74、10.006、11.61%。2059 次额外写入都在下一轮实算还账。不是未触发，也不是无损加速，不定版。

**2026-11-29 02:14（UTC+8）：**[Gemma 固定五档均完成 90 题，含基线与实际超额 Q](../experiments/t2t/serving_slots/controls/fixed-request-comparison/full-admission.md#gemma-completed-worker-results)。Q64 的两张 A800 按不重叠题号各跑 45 题。Q32/64/128 对限额 IBS 分别多对 5/1/2 题，但三档的 TPF 和 TE 都低。Q256 同卡父版逐题不变；Q512 未触发额外开块。Q128 的同卡结果提示需要区分“额外投影”与“额外行同时参与采样”。本条是运行完成记录，Gemma 独立证据验收另记。不要把固定档完成当成算法定版。

**2026-11-29 固定请求验收：**[LLaDA 五档完整 90 题、对照和带数值的图](../experiments/t2t/serving_slots/controls/fixed-request-comparison/full-admission.md)。Q16 是 73/90、TPF 3.642、TE 20.35%；严格 IBS 为 72/90、3.375、20.54%。Q16 峰值 32，含 21,303 个额外 Q，不是同硬上限。Q64 的质量与 TPF 均低于 Flow W2。五档完成不等于性能达标。Gemma 已注册[同一入场规则的执行源码](../experiments/t2t/serving_slots/gemma_full_admission.py)；只认可该修正版从 prompt 开始的 90 题，不混入父版、资格题或较早的失败尝试。生成期 encoder forward 计入 F，prefill 单列。[程序化验收](../experiments/t2t/serving_slots/fixed90_gate.py)区分齐全、逐对照点估计和实际硬上限。**没有定版，没有重启 TPF 轨迹建模。**

**优先顺序（2026-11-29 用户确认）：先固定优秀的单请求算法，再做 TPF 轨迹建模。** 暂停新增状态分叉、拟合和混合路径；下段既有结果仅归档。当前 Live v1 有十个固定 90 题参照点，未达到逐档对照目标，不是最终版。下一候选只改首次引入后续块的完整 KV 建立，其额外 decoder Q 需单列；不预设该改动一定有利，也不按档位选历史赢家。冻结时必须给出两个模型同一套执行逻辑与分别登记的参数、每档从 prompt 到终点的同一 90 题三指标（原 30 / 新 60 保留）；对比限额 IBS 和适用的 Flow W1/W2、原生，注明同名义预算与实付成本的差异。逐对照列胜、负、取舍，不用质量去抵消 TPF 劣势。若只能声称“持平”，须事先给出可接受差距并以同题不确定性检验，不因区间跨零就宣称等价。只有性能/质量、真实计费与跨档保留缓存的正确性同时过关后，才转入轨迹实验。

**2026-11-29 阶段定义：**单请求响应预测按决策前真实状态，不按请求 step、块内 step 或绝对块号。已删除旧数值 `epoch` 特征；就绪但实际阶段未知的五臂保留作参照，不能训练阶段模型。[状态、各档选行预演和留题评估协议](request-q-response.md#按当前块的实际工作建模不按步数分期)。LLaDA strict 六题与全块 admission 三题独立封存，默认留题支持分别是 0/6、0/3；有真实反事实标签但不能据此宣称预测有效。

**当前主线（2026-11-28）：**[用户的 TPF–Q 响应目标原文](request-q-response-target.original.md) 与[执行器冻结、同状态五向分叉及切换验收](request-q-response.md)。停止扩展零散特性，先以具名 Live 为固定参照，区分 strict 与允许完整入块超额的执行器。下文旧实验中“不转混合预算”是当时决定，不再作为当前优先级。

最新封存：[固定 Q 下的块内前缀刷新与后块首次构建](../experiments/t2t/serving_slots/controls/prefix-coverage/README.md)，标签 `fixed-q-prefix-and-tail-20261128`。内含五组同卡六题、三项指标、实际账单及对照，不把历史 90 题轨迹的选位回放计为处理组成绩。上一版[固定预算下的额外采纳](../experiments/t2t/serving_slots/controls/paid-agreement/admission-checkpoint.md)仍由 `paid-agreement-admission-20261128` 独立定位。两者均非十档默认策略。

标签之后：[按前缀进展调整可选刷新配额](../experiments/t2t/serving_slots/controls/frontier-dose/README.md)。Gemma Live Q128 原算法 90 题的全部 1,567 个普通采样计划复现；在同一输入状态改用新规则，86 题、507 步改变行，多数被移出的前缀名额留空而非变成 MASK。仅是可执行机会，未作处理组 90 题收益。

**归档后的独立试验：[固定刷新数量时如何选前缀位置](../experiments/t2t/serving_slots/controls/prefix-coverage/README.md)。** 历史 LLaDA Q8 右端策略 90 题中，分散选择会在 88 题、2,486 步改变行，尚不是新策略的 90 题结果；此前 Gemma Q512 用当轮 EOS 推测可省 1,280 Q 不成立，改用上轮已知信号后六题零机会。另外，[Gemma Q64 满额时用一个前缀换出暖 MASK](../experiments/t2t/serving_slots/controls/prefix-clamp/fixed-budget-checkpoint.md)六题均真实换位，仍 5/6，TPF 14.455→11.586，TE 24.18%→12.86%，不扩 90。[LLaDA Flow W1 完整基线图表](../experiments/t2t/serving_slots/controls/fixed-request-comparison/README.md)已从逐调用账单补上 17.30% TE。

**2026-11-28 22:42，新决定：不采用两个额外采纳限制。** [LLaDA Q16 同卡 90 题](../experiments/t2t/serving_slots/controls/paid-agreement/allowance.md)：IBS / 不限额连续两票 / 每步限额分别 72 / 72 / 67；TPF 3.406 / 3.833 / 3.644，TE 20.65% / 23.39% / 23.06%。限额又少用 489 F，却新增 2 道不收敛，六题正例在其余 84 题上翻转。另一项[不越过本轮实测缺口的四组六题实跑](../experiments/t2t/serving_slots/controls/paid-agreement/measured-hole.md)在 LLaDA Q8 少对 1 题；Gemma Q64（IBS 父算法）、Q128（保留原生 T2T 的 Live 父算法）均不提速。本轮不据此转混合预算。

**四档快照之后，只测一个因素：** [不跨过本轮实测而仍未被采纳的 MASK 去做额外写入](../experiments/t2t/serving_slots/controls/paid-agreement/measured-hole.md)。六题原始路径的回放中，LLaDA Q16 留下 131/221 个额外候选，Gemma Q128 留下 23/81。只证明规则改变选择，不证明质量提升。此项和限制每步额外采纳总量互为独立消融，不叠加；付费 IBS 的 Gemma 适配不能代替支持原生 T2T 的 Live 验证。

**Gemma Q64，首批真实处理结果：** 同一 A2 的 IBS / 不限额额外采纳 / 只在缺口前额外采纳均 5/6；宏 TPF 为 14.455 / 14.173 / 13.657。缺口规则相对不限额多 5 F、287 Q，不扩 90。另在 A3 的 T2T-capable Live Q128 仅观察到缺口前 28 个合格候选，均已欠写回且下一轮实际重算，但其 ID 与原生重加噪后的输入全都不同，不可推断免费复用。

**2026-11-28 四档快照：[连续两轮提案一致的 90 题结果与图](../experiments/t2t/serving_slots/controls/paid-agreement/four-slot-checkpoint.md)**（`paid-agreement-four-slot-20261128`）。在原三档外补入 LLaDA Q8，不修改旧标签。LLaDA Q16 总分持平且少算；Gemma Q64 多算且少对 6 题；不升为默认算法。同一份额外采纳限额另做六题：LLaDA Q16 可扩 90，Gemma Q64 不扩。与独立的前缀换位、零触发观察分开记账。

**已归档版本：[Paid Agreement v1](../experiments/t2t/serving_slots/controls/paid-agreement/v1.md)**（标签 `paid-agreement-v1`）。只含 LLaDA 2.1 Q16、DiffusionGemma Q64/Q128 三档作为正式结论，附同卡对照和独立标注的诊断。不升为默认；后续结果另行登记，不改这个快照。

**阶段补充：[固定预算下，哪些 KV 值得再算](../experiments/t2t/serving_slots/controls/prefix-clamp/fixed-budget-checkpoint.md)**。LLaDA Q16 每块用一个已付清前缀行替代一个暖 MASK，六题正确数不变，但多 50 F、795 Q；Q64 跳过后块已付清行且禁用旧 logits，少 27 Q、多 7 F。Gemma 上分别记录精确复用后块 KV 的零次机会，以及 Q128 纯写回步的零空位。两项 LLaDA 配对、Gemma 观察和已有 90 题正式分数分开读。

**11 月 28 日后续注册：** [限制每一步的额外采纳量](../experiments/t2t/serving_slots/controls/paid-agreement/allowance.md)，在 LLaDA Q16、Gemma Q64 上先做实测配对，不作为新版本成绩。该规则只用相邻两轮同位置的实测概率，不改变哪些行参与本次计算；要验证它能否改善整条请求的正确数和 TPF，而不是只看少采纳了几行。

**2026-11-28 21:33 后续决策（不属于 v1）：** [只刷新已支付生成前缀的真实 GPU 诊断和下一项生产选择](../experiments/t2t/serving_slots/controls/prefix-clamp/README.md)。Gemma Q64 在原 64 行投影上逐位复现控制后，232 个 MASK 中 7 个改变采纳（2 增 5 减）；LLaDA Q16 在等宽旁路中 60 个里 2 个由接受变拒绝。它证明前缀会影响决定，并不证明更正确。两个模型下一步共用 `choose_prefix_seat`，每块至多一席换位，实际预算不增加，先看原生采纳、配对 F/Q 和质量。LLaDA Q64 只省后块已付清行但重用旧 logits 的六题不扩；无本轮 logits 就不给对应行新提案的版本须分开。

**11 月 28 日 20:49 更新：不把连续同提案提前采纳定为统一算法。** [三项正式 90 题、原 30 / 新 60、图和物理账单](../experiments/t2t/serving_slots/controls/paid-agreement/README.md)。Gemma Q64 在同卡从 83 降至 77，7 改错、1 改对，全部在新增 60；TPF 升但 F、Q 均增加。Gemma Q128 是效率收益而不是已证实的质量提升；LLaDA Q16 同卡 72→72，F 少 1,257、新增 60 少对两题。三档不能拼成预算策略。A0 三档的 9,693 个采样步均未截掉已建右侧 K，暂不试扩张右侧可见范围。继续按固定预算做单请求，保留已有强基线；先验证后块开启时头块实际编辑是否值得短暂延迟开块。对同设备 Live 的复核是为了区分设备与方法，不用于宣称采样器的单因素效应。

**21:04 复核：** Gemma Q128 的 Live 已在候选所用的同一 A3 上复现 **88/90、13.047 TPF、11.97% TE**，对候选 79/90 的质量差距成立；切勿归因到特定算子。LLaDA Q64 把发生过 T2T 的头块延迟一轮再开后块，六题全部触发但 6→6、TPF 11.937→10.377、F 121→154，不扩 90。下一轮诊断对比**同一输入、同一采样步**的稀疏与重新构建的 KV，上报诊断额外 F/Q，不并入生产指标。混合预算仍不启动。

**11 月 28 日 19:35 决策：** [LLaDA Q64 提前开块的完整 90 题](../experiments/t2t/serving_slots/controls/flow-admission-lead/README.md)质量 78→75，额外 669 F、32,928 Q，拒绝这条提前开块规则。[同一块内重复候选的六题](../experiments/t2t/serving_slots/controls/paid-agreement/README.md)在 LLaDA Q16 和 Gemma Q128 都真正降低了 F、Q；两边对照也都是 6/6，只够支持分别扩到 90，不能认定质量不降。先固定该唯一变化，不混预算、不拼档位。

目前另有 [基于 SGLang 的 Mixed-Q 运行时开发分支与 H800 实测](mixedq/README.md)。它测试固定预算输入的实际执行时间，历史 TPF/质量成绩不因此改变。

2026-12-02：[原版 Optimus 单层与整模型精度对照](mixedq/optimus-model-error.md)已完成。单层 BF16 的最差行相对 FP32 为 0.2304%；两组真实权重的混合输入，回放原生 MoE 专家与权重使最终 logits 误差从 20.36% / 49.12% 降至 4.13% / 4.86%。路由回放不是生产修复，未改变冻结策略或报告任务质量。另有 n164 的 `request-to-stop-1796139743/request.json`：两个 LLaDA 请求用 Q8、Q16 实际运行至 EOS，两次共用 decoder forward，最终 KV 欠账为零且回收两种池；非 HTTP/连续批处理吞吐测试。

## 1. 用户定下的目标与边界

| 模型 | 物理块宽 B | 正式实验：整条请求保持不变的 decoder Q 档位 |
|---|---:|---|
| LLaDA 2.1 | 32 | 4、8、16、32、64 |
| DiffusionGemma | 256 | 32、64、128、256、512 |

- 先解决**一个请求在给定 Q 下怎样解码**，同时看质量和 TPF。先对齐同档外部基线，再看增加预算是否带来收益；不能把高 TPF、低质量称为胜出。这个阶段不做 Serving 排布，不把混合预算结果冒充固定档性能。
- 统一的是决策逻辑与约束，不是两模型用相同超参、走相同轨迹或选相同位置。允许对两模型分别搜索。先试每模型一套跨五档的常数；有可重复证据再引入随 `q/B` 变化的简单函数。交付应是一套可解释的算法，不是把十个格子的冠军拼起来。
- “前缀”是当前正在处理的**严格物理块内**、首个未解位置之前的连续已解部分。没被选为 Q 不等于删除其驻留 KV。不以预测 T2T 为目标，不假设上一轮有全位置 logits；考察的是重访哪一段前缀、花多少行、是否值得挤占 MASK 的位置。
- 固定档完成后再探索无损切档和随状态变化的 `Q → TPF` 曲线。外层给预算，单请求不能预知下一档。先大后小只是待测路径，不能要求 Gemma 从 Q256 起步。Triton/FA 的墙钟对齐不是当前验收目标。

## 2. 当前候选与实验顺序（待验证）

普通轮先按预算偿还仍有效的 token 写入或 T2T 造成的 KV 欠账，再给未解位置和已解前缀分 Q。前缀份额 `α` 是**剩余预算**的上限，不是总 Q 的实测比例。块内双向；前块不能读后块，后块可读前块。当前块充分建立且未解比例降到 `τ` 时可给相邻后块分配位置；`Q=2B` 可以从首轮覆盖两块。允许空位，不为填满预算重复投影干净位置。切换 Q 不丢欠账、不重置 KV、不追加隐形 forward。模型必要的验证、重建和 encoder 要如实记账。[精确执行顺序与模型差异](shared-request-planner.md) · [选行源码](../bdlm_serving/methods/t2t/unified_rows.py)。

1. 先核实物理选行、因果方向、终止与计费，再建立两模型的共同参照点 `α=1/8, τ=1/4`。这是工程对照，不是最优结论。
2. 各模型独立搜索 `α, τ ∈ {0, 1/8, 1/4, 1/2}`，一次只变一项。比较基础规则（欠账 + MASK）、只加前缀、只加后块、两者都加；在 `2B` 要另设真正的单块对照：`τ=0` 不关闭 `2B` 的后块。记录欠账、前缀、MASK 的实际份额，后块哪些工作进入最终输出、哪些作废。[搜索登记](../experiments/t2t/serving_slots/controls/shared-request/search-space.json)。
3. 候选值得继续迭代时，冻结源码、两套参数、权重、题单、种子、评分器、2048 生成上限。每次应有 **2 模型 × 5 档 × 90 题 = 900 条**。同一题单、不换难例、不删超时题、不拼不同注册号。算法不收敛记错、保留 F/Q；基础设施、选行或计费错误不计成绩，修复后复验同一输入。原 30 与新增 60 单列；用来调过参的题不是独立泛化证据。

## 3. 怎样读结果

[单次跨块合并能解释多少 TPF，以及块内下一项单因子](../experiments/t2t/serving_slots/controls/flow-writeback/boundary-sensitivity.md)：旧八档冻结轨迹逐请求保持输出不变，给每个可晋升的干净边界免费减一次 F，Gemma Q32 也仅 6.840→6.918。该数是收益敏感性估算，不是新实测或对所有跨块算法的上界。两模型下一项配对先测半块预算：原位连续两次实际投影的候选相同是否值得提前接受，不增加 Q，新增写入不免还账。仅是候选。

| 指标 | 本轮统一口径 |
|---|---|
| 质量 | 冻结 90 题答对数；同时列原 30、新 60、与同题对照相比的改对/改错。 |
| TPF | 逐请求 `N/F` 的算术平均。`N` 为最终输出的非特殊 token；`F` 为生成阶段实际 forward，包括验证、重建及 Gemma 的生成期 encoder，不含纯 prompt prefill。T2T 不直接多算一个最终 token，其开销不能免计。 |
| Token efficiency | `ΣN / Σ实际选中读取历史 KV 的 decoder Q`，百分数展示。分母不是 `B×F`，不是名义槽位、padding 或注意力 FLOP；encoder 行另报。 |

优先比较同实算上限的 Optimus IBS；原生在 `B`、FlowBlock W1/W2 在对应物理预算作为参照。原版未限实算 Q 的 IBS、30 题旧档和其它名义窗口可以展示，但必须标明口径。图中标具体数值、基线虚线；逐档指出胜、负或取舍。先看实际 N、F、Q，再解释 TPF 上涨是少算了 forward，还是输出变长。

保留的对照：[Live Profile v1 十档数值、实现与参数](live-profile-v1.md) · [冻结 90 题外部基线与差值](../experiments/t2t/serving_slots/controls/fixed-request-comparison/README.md) · [原 30 题基线](../experiments/baselines/README.md) · [FlowBlock PrefixCache](../experiments/flowblock-prefix/README.md) · [Optimus OBS 跨块掩码](../experiments/optimus-masked-obs/README.md)。Live Profile 是可复现的历史方法，不是本候选的成绩。

## 4. 集群交接与发布

| 位置 | 允许事项与红线 |
|---|---|
| n164 H800 物理 0、4 | 实验结束或异常退出后恢复**同一张卡**的 holder 并验证。交接前核对物理 UUID、holder 归属/PID、进程启动身份和设备实际进程；发现其他进程不停止、不挤占。使用 `/data1/project_data/gx-megrez-20261122/gpu-holders/gpu-hold` 的单卡 `status / stop / start`。不要 `stop all`。 |
| A800 物理 2、3 | 只跑真任务，**不占卡**；0、1 及其他卡不使用。`/gs` 持久盘仅权重、源码和必要依赖。新结果与日志增量归档到 `n32:/data1/gx/BDLM_Serving/results/<run>/`；临时文件用私有、有界 tmpfs。每次开跑登记转存目录，正式题分片封口即搬，n32 校验通过后才清理未被占用的源文件。 |
| n164 持久盘 | `/data1/project_data/gx-erqw-20261123` 保存 H800 结果及历史 A800 归档 `archive/a800-gs-20261128/{snapshot,delta-final}`；不是新 A800 分片的默认目的地。 |
| Mac / Git | Mac 不留权重、原始输出、大日志；Git 只归档必要源码、配置、脱敏指标、数值图与绘图脚本。密码、私钥、访问令牌不入库。 |

历史正式比较用 **2H + 4A 共六卡**，每张固定 15 题（每数据集 5 题，其中原 30 合计 5 题）。新实验按上表授权卡登记分片；各档、各对照复用相同分配。支持真正合批时按每批实算 Q 约 512 选 batch，显存不够降低；batch-one 执行器不要报成已经合批。禁止 CPU 模型推理。约 20 分钟检查一次 PID、递增记录、退出状态与回执；不把 holder 的 util 当作正在推理。发现异常只处置本任务，保留现场和已付成本。

正式启动和验收分别见[注册与 worker 命令](../experiments/t2t/serving_slots/controls/shared-request/README.md)、[六卡分片和存储规则](cluster-storage.md)、[计费核对](../experiments/t2t/serving_slots/shared_point_metrics.py)。正常归档继续推送 `T2T_experiments`；**仅**忽略 `Verify frozen results` 失败引发的自动重试、修复及相应提交/推送，不扩大成停掉正常维护。按 11 月 28 日修订的目标，多模型设计评议分别使用 `glm-5.3-flash`、`deepseek-flash`、`gpt-6.2-sol`，独立回答同一个问题。原 GLM-5.4 的集群交接不算新模型评议；不要因变更评议模型而重启 GPU。建议需用同题实验验证。

## 5. 交接记录（北京时间，不代替实时检查）

| 核实时间 | 阶段 | 证据及不可外推的边界 |
|---|---|---|
| 2026-11-28 15:30 | 已封存，旧方案 | LLaDA `covered` 在 Q4/8/16/32/64 的质量相对 Live 为 `72→64、72→65、75→67、75→63、75→63`（各 90 题）。虽然 TPF 上升，质量失败，不替换 Live。[完整记录](../experiments/t2t/serving_slots/controls/coverage-span/README.md) |
| 2026-11-28 15:30 | 资格复验，新方案 | H4 同一题 `gsm8k/167`、seed 17000：EOS 修复后 Q32 答对（N/F/Q=265/45/1181），Q4 跑完但答错（233/199/785）。n164 `runtime/h4-q32-dcaa10b/results-qualify/`。不能当成正式点。 |
| 2026-11-28 15:30 | 参数筛选，新方案 | H0 Gemma 有 60 条回执：3 道题 × 5 档 × 4 个前缀份额，固定 `τ=1/4`。n164 `results/shared-h0-screen-1128-1521/receipts.ndjson` 及 `returned`；是筛选，**不是 60 道独立题**。此时新候选没有已封存的 90 题档。 |
| 2026-11-28 15:38 | 正式参照已启动，尚无封存点 | 冻结[双模型参照配置与源码指纹](../experiments/t2t/serving_slots/controls/shared-request/formal90-anchor.json)，执行源码 `7a38ffc`，注册号 `a18f108aef1dbc607f3b21b2a4d169b04f5ae5dab01be400d015d07249d406f3`。n164 `results/formal90-7a38ffc/H0/gemma.ndjson` 已有 4 条，第一条为 Q32、`complete`。源目录 `runtime/formal90-7a38ffc/src`，A800 代码在 `/gs/code/formal90-7a38ffc/src`。继续按同一注册号核对两边回执。 |
| 2026-11-28 15:45 | 六卡实际出数 | `tools.shared_anchor_report` 核验同一注册的 224/900 条，当时六卡分别为 H0 79、H4 15、A0 57、A1 11、A2 50、A3 12。H0 的 Gemma 15 题 × 5 档全部落盘，不等于 Gemma 全 90 完成。 |
| 2026-11-28 | 下一步：独立筛选 `α` | H0 三题小样本 Q32：`α=0→1/8`，质量均 3/3，TPF `3.60→4.46`，TE `11.17%→14.24%`，纯还账 forward 占 decoder 轮次 `41.1%→4.2%`。改变前缀份额也会改变 MASK 接受的节奏，因此不能把差异全归因于新鲜 KV。冻结[18题四份额面板](../experiments/t2t/serving_slots/controls/shared-request/screen18-prefix.json)，同模型跨五档比较，参照构建不变，单独存至 n164 `results/screen18-prefix-2404af23`；不得将旧三题账本拼入本轮。 |
| 2026-11-28 16:02 | 正式参照进行中 | n164 逐条审计 **460/900**：H0/H4/A0/A1/A2/A3 分别 `127/53/96/42/89/53`。LLaDA Q4/8/16/32/64 为 `48/47/47/46/47` 条；Gemma 五档各 45 条。没有完成的 90 题档位，不能给出胜负。 |
| 2026-11-28 16:13 | 正式与筛选分开计数 | 正式参照 **676/900**，H0、H4 各 150 条齐全。独立份额筛选的首个 H0 Gemma 分片 60 条经新审计器验收（3 题 × 5 档 × 4 份额）。H0 两模型机制消融已在集群通过不加载模型的预检；须等本卡两模型份额筛选各 60 条及归还凭证通过，才用同卡运行资格测试，不是正式结果。 |
| 2026-11-28 16:22 | H0 紧预算机制消融开始产生配对结果 | 只读 n164 `results/mechanism18-c6275852-H0/`。Gemma 首题 `gsm8k/167`、seed `17000` 三臂均答对；按全 MASK / 留空 / 计算可编辑前缀排序，Q32 的 F 为 `98/97/86`，Q64 为 `59/50/56`。只是一个输入，两档方向不一致；须继续同题配对，不能据此选参或称是 KV 新鲜度的因果收益。 |
| 2026-11-28 16:41 | 双模型固定档参照封存 | 同注册 900/900，[十档表、图、90/原30/新增60与18/72分表](../experiments/t2t/serving_slots/controls/shared-request/formal90/README.md)。共同参照两模型均未同时达到同档 IBS/Flow 的质量与 TPF，不能升为推荐版。LLaDA Q4 前缀 Q=0；与限额 IBS 比改对 1、改错 49。Gemma Q256 为 83/90、13.055，原生 85/90、25.510。 |
| 2026-11-28 16:42 | 2B 资格通过，开始紧预算 MASK 顺序检验 | n164 `results/successor18-785aead4/H0/qualified.json` 验收 12/12，6 个保持原算法的请求均复现正式账单，H0 已按 PID/UUID 归还。随后 H0 接[新登记](../experiments/t2t/serving_slots/controls/shared-request/mask-order18.json)，`results/mask-order18-2a754078-H0/`；只换物理块内 MASK 排序，不修改原生采样、写回、开块和前缀份额。继续逐项验证，不转混合档。 |

当前计算授权窗口为 **2026-11-28 15:20 至 2026-11-29 09:20（UTC+8）**，是本轮资源保护时间，不是宣布研究完成的期限。恢复时：先读本页和设计协议，核对远端分支、注册 ID 与 n164 账本，再查两边实际进程，按缺失的 `(版本, 模型, Q, task_id)` 续跑。后续登记、资源变化和封存点要附时间与证据，不覆盖旧的否决结论。

## 6. 压缩上下文后怎样接手

1. **先查账本，不从零启动。** 仓库首页链接本页，`T2T_experiments` 是项目分支；聊天所在的 `BlockKernel` 不是实验源码。下面是本轮参照的只读核验命令，不会领取 GPU。若更换注册，先查该注册对应的源码和账本，不混用。最终比较还需提供同版本的[基线 CSV](../experiments/t2t/serving_slots/controls/fixed-request-comparison/metrics.csv)；不得因干净部署缺少 CSV 而省略对照。

   ```bash
   ssh n164 'cd /data1/project_data/gx-erqw-20261123/runtime/formal90-7a38ffc && env PYTHONPATH=$PWD/src ../venv/bin/python shared_anchor_report.py ../../results/formal90-7a38ffc registration.json'
   ```

   同目录已备好 `metrics.csv`（SHA-256 `4f5bb4dfdb9065e60a4173551dc33cad20ab380222c94577e239266272fc6568`）；上条命令加 `--baselines metrics.csv` 可核对完整档位的差值。份额筛选从该目录运行 `env PYTHONPATH=$PWD/src ../venv/bin/python -Bm tools.shared_screen_report ../../results/screen18-prefix-2404af23 registration.json screen18-prefix.json`，未满 360 条的模型只显示计数。

2. **再查逐卡交接。** 这轮主任务核对 H0 和总账；H4、A0/A1、A2/A3 分别有独立负责人。正式分片每卡两模型各 75 条，接续筛选须核验这 150 条身份齐全。进程可能正在等待同卡锁；不能因某模型一段时间计数不动就再派一份。先确认谁在运行或排队、账本是否增长、是否仍在授权窗口，再做逐卡交接。H800 结束时恢复 holder，A800 结束时必须释放。
3. **按顺序推进，不让探索回执混入正式结果。** `screen18-prefix` 注册号 `2404af2390fb2fc96e6348f584691c071c77be8c4ee18da3016beec46e51d602`。每模型须收齐 18 题 × 5 档 × 4 份额 = 360 个唯一身份，核对物理 Q 计费后按[预先写定的规则](../experiments/t2t/serving_slots/controls/shared-request/README.md#paired-calibration-separate-from-formal90)选一个跨档 `α`，再登记 `τ` 筛选。筛选用的 18 题与其余 72 题分开报告；其余 72 题也不能自动视为从未参与过历史选模的盲测集。
4. **待验证的机制，不是已证实的结论。** 紧预算先分清两件事：是少选 MASK、减少下一轮还账有用，还是将腾出的座位真的用于计算前缀有用？[三组配对消融协议](../experiments/t2t/serving_slots/controls/shared-request/prefix-mechanism.md)只改变这一项；LLaDA Q4 因取整应完全不受干预，是负对照。协议归档不等于已部署或已取得成绩，不抢占正式参照和已登记筛选。后续再单独验证尾部跨块以及 2B 后块计算的有效产出；固定档结论具备后才开展预算切换和响应曲线实验。

## 7. 正式决策：淘汰本轮参照，不晋升

2026-11-28 16:50（UTC+8）。上述第 2、6 节记录的是原计划。正式参照 `7a38ffc` 已完整测完。与 Live Profile 同档相比，**十档 TPF 和 TE 全部下降，质量九降一平**。不再沿这版启动新一轮全面份额或开块阈值搜索，不以三题资格结果为它翻案。已经登记、在跑的消融保留为归因材料；不和下一版拼数据。

- LLaDA Q4：本次前缀 Q 为零，仍比限额 IBS 净少 48 题。[逐题配对汇总](../experiments/t2t/serving_slots/controls/shared-request/formal90/llada-q4-pairs.json)。优先查最左连续未解窗口、何时允许已投影的行采样、首次与基线发生分歧的那一步。不要把未证明的因果归给跨块或 T2T。
- Gemma Q256：90 题共 2,646 F，其中采样 2,031、纯写回 293、验证 169、重建 74、生成期 encoder 79；原生合计 1,397 F，输出 N 为 31,911 对 31,352。采样轮数本身已经超过原生总 F。即使把纯写回视为免费的，也解释不了差额。该分解是实测分类，不是删除必要工作的反事实性能。
- 下一版从强对照出发：小预算以同实算上限 IBS 的连续前沿为零改动对照，B 先复现原生完整块的一轮采样，2B 对齐 Flow W2。三者是检验点，不是按预算挑三种算法。拟验证的一条共用规则是：**先保留当前解码前沿及必需写回；只把不挤掉这些行的余量用于其他位置**。模型保留原生采样和停止语义。同一外层预算下先做零改动配对（输出 ID、N/F/Q、停止原因）；每次只加前缀重访或后块其中一项。先完成同题小组逐步回放，值得迭代再锁定双模型各五档、完整 90 题。没有这组证据不晋升、不转混合预算。

2026-11-28 17:06（UTC+8）。n164 H0 的 [Gemma 六题同卡检验](../experiments/t2t/serving_slots/controls/gemma-factors/ibs-prefix-bridge/replay-six-summary.json)已完成，36 次 GPU 请求，12 个原版 IBS/零改动配对全部一致。Q32 加余量前缀的 126 次 F 减少全部出自同一道仍然答错的题；Q64 输出和 F 完全不变。不能据此晋升。单独[冻结 Q32 全90复核](../experiments/t2t/serving_slots/controls/gemma-factors/ibs-prefix-bridge/q32-frozen90.json)，区分原30/新增60、参加过前两次筛选的15/其余75，以及剔除已知高影响题的敏感性分析（主表始终保留全部90）。这是 IBS 内部的 KV **及** self-conditioning 诊断，不是带原生 T2T 的新候选。

H4 的 [LLaDA Q4 逐轮回放](../experiments/t2t/serving_slots/controls/llada-q4-first-fork/README.md)定位了两例，不将选出的失败题用于估算准确率。在首块完全对齐的 index 67，第一次实际写入分歧在第 4 次 forward：两者均付 3 行欠账，IBS 将最后 1 行还给已投影但尚未解出的 135，本版却跳到冷 MASK 136。该步没有用前缀、没有开后块。首块不对齐的 index 1 在第一次 forward 已有一行 prefill/生成归属差，第二次 forward 首次写入不同 token。下一步优先隔离两个变量：已投影的未解前沿能否继续采样、已付写回的行是否允许原生编辑；不把这两个样本的错因外推到全部 90 题。

2026-11-28 17:31（UTC+8）。[Gemma Q32 余量前缀正式复核](../experiments/t2t/serving_slots/controls/gemma-factors/ibs-prefix-bridge/README.md#fixed-q32-confirmation)：同卡 90 个三臂配对全部验收，不保留为默认策略。相对硬上限 IBS，全 90：79→80，TPF 6.840→6.821，TE 19.33%→19.43%；两次筛选以外的 75 题：67→68，6.849→6.769，19.17%→18.60%，多花 211 F。#78 是唯一改对题，反而多花 22 F；全表节省的 139 F 中有 126 F 来自仍然答错的 #51。去掉 #51 仅作敏感性分析，TE 即由正转负。这不排除其他前缀选择规则有效，也不能说明 Gemini 系列或 DiffusionGemma 不支持 T2T；干预本身只刷新 KV 和 self-conditioning，不在新增行采样。报告的 TPF 区间为逐题差的**平均值**的 bootstrap，不是其和。

2026-11-28 17:40（UTC+8）。[LLaDA Q4，无选中 MASK 时对写回行保留/屏蔽原生 T2T](../experiments/t2t/serving_slots/controls/llada-ibs4-no-mask-write/README.md)：六题都是 5/6；保留/屏蔽为 1.5055/1.4432 TPF、38.02%/35.20% TE，88 F 差额全来自 #13。五个未命中题逐步相同。保留原生行为；不要把这六题的差值外推到全 90，或让模型纯写回轮额外推进采样时钟。

三方评议后，对跨块只保留一条可检验假设：保护当前块的必刷行与有效解码前沿，后块用真实余量推进，仍按物理块施加因果掩码。没有证据支持为凑满 `2B` 刷新已解干净行，也不采纳“一律禁止后块采样”。[Gemma Q512 控制轨迹的交集核验](../experiments/t2t/serving_slots/controls/gemma-factors/single512-stop/README.md#should-a-current-head-t2t-defer-an-active-successors-sample)显示 225 个暖后块采样轮中，只有 #51 的一个轮次同时发生前块 T2T 与后块写入；没过 10/90 请求的暴露门槛，不开该门控试验。不要在淘汰版继续扫跨块阈值。大档除原版 Flow W2，应**另标实算紧凑版**：Gemma 原版 84/90、25.390；只投影活跃块 85/90、26.250。后者并非原论文对照，也不是本次新测。

2026-11-28 17:51（UTC+8）。[限额 IBS 的首个 MASK 换位审计](../experiments/t2t/serving_slots/controls/llada-slot-allocation/ibs-frontier-exposure.md)在 LLaDA 固定 4、8、16、32 四档的冻结 90 题旧轨迹上，找到 1,402、622、245、0 轮不加 Q、不挤写回且不产生 KV 空洞的换位；拟让出的已解行在原轮发生编辑分别为 2、1、0、0 次。Q4 六条原触限请求末轮均可换，但 84 条正常完成请求也有 79 条会变。只证明值得做配对实验，不能据此报提速或质量恢复。Gemma 限额 IBS 已优先保留首 MASK，不能将它称为新增特性。

2026-11-28 18:00（UTC+8）。[Gemma `step(256)` 原生端点](../experiments/t2t/serving_slots/controls/gemma-factors/native-argmax-q256/README.md)已从真实 `generate` 进行全 90 题配对验收：交付 ID、171 个停判 argmax 和 81 次非末块编码输入都一致。原生与 step 均为 85/90、25.510 TPF、9.31% TE；额外付费 verify 为 85/90、21.976、8.26%。这是 Q256 的等价性，不是五档算法或取胜结果。

[两模型八个固定 IBS 档的块尾审计](../experiments/t2t/serving_slots/controls/ibs-frozen-eos/README.md)：第一枚已交付 EOS 进入不可改写的块内前缀以后，LLaDA Q4、Gemma Q32 的旧执行分别实际消耗了 556、1,036 次后续 decoder F；等到所有欠账自然清空，则分别只剩 394、42 次。已安排同卡实测“确认前缀＋真实后缀欠账写回＋停止”，不得把旧账本直接相减称为实测；原强基线也须使用相同停止规则，不能把共用端点收益记为 Q 选择的优势。

[Gemma 固定 Q32、64、128 的同卡 90 题结果和合图](../experiments/t2t/serving_slots/controls/paid-agreement/README.md#three-fixed-gemma-budgets-with-the-original-optimus-ibs-stopping-rule)：三档均保留 Optimus IBS 原结束规则。两次同提案且两次概率都超过 .5 后额外采纳，三档 TPF 和 decoder TE 都升高，但正确数分别是 75→74、83→77、78→79。Q32 新增 60 题为 49→48；单独排除六题先导后仍少 535 次 forward。Q64/.70、Q64/.85、Q128/.85 只做了六题筛选，不扩为 90。不能将三档推广为可发布的统一算法。

[两模型共用的停止函数与六题实测轨迹复核](../experiments/t2t/serving_slots/controls/ibs-frozen-eos/README.md#shared-stop-predicate-on-the-six-registered-gpu-pairs-per-model)：LLaDA Q4 的 1,814 个、Gemma Q32 的 289 个普通 decoder 轮均已复核；处理组实际额外偿还的后缀分别是 2 F / 3 Q、4 F / 20 Q。Gemma 一题是自然整块结束。此结果只限定在冻结前缀的 IBS，不能用于还可能编辑前缀的原生执行器；十档统一算法仍未通过。

[冻结 90 题的同卡停止基线](../experiments/t2t/serving_slots/controls/ibs-frozen-eos/README.md#same-device-frozen90-results-gemma-q32-q64-and-q128)已封存 Gemma Q32/Q64/Q128，并同图展示独立配对的 LLaDA Q4。Gemma 各档内四臂交付 ID、N 与正确性完全一致；实算后缀欠账后分别净省 1,067、508、238 F。图表仅用各档同卡 stock，不混历史对照，不把共同停止规则的收益计入候选。

[LLaDA Q64，同卡原版与紧凑 Flow W2](../experiments/t2t/serving_slots/controls/llada-flow-active-w2/README.md) 已完成冻结 90 题：74→78/90、TPF 10.006→9.988、TE 11.61%→16.73%，真实 Q 少 116,064。原30为23→27，新60为51→51，只有19题交付ID完全一致。六题的首轮探针：64宽不变而清零未开槽输入没有改变头块 logits；改32宽，192/192头块行有差异，其中3个首次采样决策不同。不能据此认定某个精度、算子或最终质量变化的原因。此紧凑版本是上档的强对照，不是跨档统一方法。

[只提前开后块的信号](../experiments/t2t/serving_slots/controls/flow-admission-lead/exposure.md) 在旧紧凑 W2 的 50/90 请求触发。194个不同头块首次触发，103个下一轮达到旧门槛，3个最终以EOS结束。这个信号不读未来；上档实测只改开块时机，不能用回放预测代替质量和TPF。若有效，还应与同开块频率的静态阈值作对比。

2026-11-28 18:52（UTC+8）。[跨块末轮与小档真实空位审计](../experiments/t2t/serving_slots/controls/flow-writeback/README.md)：LLaDA Q64 原版/紧凑 W2 的 1,389/1,357 个已提交块均无未重算的 ID 改写；紧凑版 1,292 次提交 forward 中，1,075 次还写了下一轮继续使用的后块，52 次后块写入因前块 EOS 同轮作废。Q8 限额 IBS 旧 90 题有 1,062 次无编辑晋升留下合计 5,294 个 Q 空位，均与后块实际首轮的部分位置吻合，但没有一个覆盖后块整个首轮。独立六题 GPU 原型只测是否值得提前做这部分工作；计入改写、后块作废和全部投影。Gemma 要额外验证 encoder 边界。以上是已有 GPU 轨迹回放，不是新质量/TPF 提升；旧统一方法仍未过关。

[A2 IBS4 换位只封存部分负结果](../experiments/t2t/serving_slots/controls/llada-ibs4-frontier-swap-partial19/README.md)：第二次独立流完成 19/90，原 16/30、新 3/60；同卡正确 18→17，输出 ID 不同 18/19，F 增 863、Q 增 3335。没有覆盖历史风险六题，不补齐、不续跑、不与首轮混算。[独立采样端点审读与两例回放](../experiments/t2t/serving_slots/controls/llada-sampler-endpoints/README.md)只提出同槽已有 T2T 时是否仍需强制 M2T，不涉及提交、写回或换位，未启动。

2026-11-28 19:49（UTC+8）。[LLaDA Q8 小档跨块](../experiments/t2t/serving_slots/controls/ibs-tail-overlap/README.md)六题同卡 18 个请求已复核：保留头块并在同一 forward 用剩余 Q 算后块，43 次全部成功继承，仍是 6→5/6、2.5355→2.5360 TPF、33.41%→28.70% TE。不扩 90，不删 #55。另一个[半块采样研究](../experiments/t2t/serving_slots/controls/paid-agreement/README.md)是独立因素；LLaDA Q16 与 Gemma Q128 的正式 90 题已实际启动。不要用六题筛选分数替代正式比较，或把共同停止规则的收益算进候选。对六题原始轨迹作同接受数比较，LLaDA 两种排序各独有的 47 个行次，分别有 38 和 39 次的提案与原执行稍后采纳的 token 一致；目前不能说连续一致比当前置信度更可靠。A1 后续试跑必须使用新建结果目录，不能覆盖失败或成功回执。

2026-11-28 20:20（UTC+8）。[Gemma 固定 Q128 正式 90 题](../experiments/t2t/serving_slots/controls/paid-agreement/README.md)：同 A3、相同实际 Q 上限与停止规则。两轮连续同提案额外采纳使正确数 78→79（5 改对、4 改错）、TPF 16.451→18.747、TE 14.63%→17.07%、F 2,234→1,991；新增 60 仍是 51→51。旧统一算法未过，新的仅是 IBS 采样变化，不能说质量更好。历史 Live 同题 88/90、TPF 13.047；[逐题核对](../experiments/t2t/serving_slots/controls/paid-agreement/q128-live-gap.json)表明候选没有纠正 Live 的两道错题，九道 Live 对而候选错中五道 IBS 本已错、四道额外采纳后才错。保留这一比较的设备与算法差异。Q64 于 A2 按相同参数启动；冻结结果仍以同卡实收回执为准。

2026-11-28 20:29（UTC+8）。Gemma Q128 [同数换位六题](../experiments/t2t/serving_slots/controls/paid-agreement/equal-dose.md)全部答对，两轮一致 / 当前置信度为 18.034 / 18.046 TPF，79 / 88 F，不证明两轮更善于选行。[首次真实写回观测](../experiments/t2t/serving_slots/controls/paid-agreement/payment-observer.md)：25 个额外接受写回中，4 个位置的 top-1 不同，其中 3 个普通替代 token 概率大于 0.9，涉及两道题；没有在这项观测里修改 token。下一项控制只准在额外接受的首付位置纠正一次，之后还须计算新 ID 的 KV，才可冻结前缀、结束或提交给 encoder。和原生 Gemma 全画布采样不是一回事。LLaDA 要先核实原生 T2T 是否已在同一行、同一轮完成，不叠加重复动作。
[固定 Request 搜参与结果](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md)：共同控制原则，但超参逐模型、逐预算在三臂各完整 90 题上独立选择。Gemma Q512 开块 `.80`；Q64 前缀比例 `1/4` 并开启收尾验证；Q32 暂不启用该收尾。选参集不是独立验证集，未完成的统一十档不得报告为定版。

2026-11-29：[固定预算搜参表](../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md)新增 LLaDA Q4/Q8 和 Gemma Q128。模型间不约束超参相同；Q4/Q8/Q16 的 MASK 阈值逐档为 `.85/.90/.85`，Gemma Q32/Q64/Q128 的暖态前缀份额为 `1/8、1/4、1/4`。公共普通轮选行经两档旧 GPU 轨迹回放：小于物理 B 的残块不因恰好装得下而取得整块采样资格。LLaDA Q32 同卡探针显示默认原生与 Flow W1 输出可以相同而 forward 不同；二者必须单列，正式阈值搜索按新的 stock W1 注册，不覆盖否决的原生等价注册。

2026-11-29：[Q32 三臂](../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q32.json)在 90/90 题完成，以 stock Flow W1 为同卡对照；`.45/.50/.55` 分别为 79/78/73，选 `.45`（原30=26、新60=53、TPF 7.176、TE 17.70%）。Gemma 稀疏普通轮新增可选 `AblationRequest.shared_ordinary`，普通采样直接使用公共 `ordinary_call` 给出的投影和采样位置；终止验证与提交保持模型原协议。代码接入不代表全十档 GPU 认证，历史表不当作新实测。

2026-11-29：第十个固定档是 [Gemma Q256 同卡原生等价实验](../experiments/t2t/serving_slots/controls/coverage-profile-search/gemma-q256.json)，不是搜参。90/90 对等价（两臂均 84/90），不能与历史 H800 原生的 85/90 混为同一测量。九档局部搜参加一档等价验证构成逐档参考，并非已经可以变档的同一执行器。

**固定 Request 的边界**：选定的是按已开物理块覆盖情况分配 Q 的机制，不是按预算在几个完整解码器之间切换。普通稀疏轮先写回失效的 KV，再处理需要独立采样的首次访问；暖态余量在首个 MASK 周围与同块连续已解前缀右端之间分配。整覆盖需要真实预算和已开块许可。块内双向，早块不能读后块，每轮实际投影、纯写回和收尾均记账。模型可以分别搜参，不改输入或按题设参。

**尚未固定的是端到端状态管理**：同一请求需要保留 prompt 边界、缓存版本、两块未写回位置、随机数状态、Gemma 自条件与验证进度；扩大预算只能改变可投影的行，不能重置块、重播种或凭旧 logits 交付。Gemma 同轮全量 argmax 与有序付费验证确实可能交付不同 token，不能默认为同一个采样器。LLaDA 的整块和稀疏参考对 prompt 尾块处理也不同。先在同一执行器上拿到全十档的固定 90 题对照，再测试切档；轨迹建模以可观测块状态而非步号为输入。

2026-11-29：[公共普通轮六档实跑](../experiments/t2t/serving_slots/controls/coverage-profile-search/ordinary-fixed90.json)已验收，共 540 个请求，各档相对所选旧实现的可比逐题轨迹与账单无差异。Gemma `open_strict_gemma(..., continuous_rng=True)` 可给整个请求一条私有随机序列；生成当前块、开后块都使用同一个实际 `torch.Generator`，原逐块播种保留为控制。A800 上验证初始化、后块继承、默认随机流隔离，属于构造测试，不计为模型质量证据。上述 540 份中 Gemma 仍用逐块播种。上大档前继续核实一次真实投影能否同时维持固定的收尾、KV 与缓存失效语义；不以端点开关冒充预算切换。
