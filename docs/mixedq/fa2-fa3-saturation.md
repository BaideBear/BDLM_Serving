# 短且不等长的 KV 下，完整前向吞吐怎样随总 Q 变化？

按 [Optimus 图 5 与 §5.2](https://arxiv.org/html/2605.24832v1#S5.SS2) 的方法，横轴用
一批实际计算的 Q 行数。这里每个请求的活跃预算可以不同，所以横轴是
`S = Σ actual_Q_i`。实测散点用来判断负载放大时发生了什么。
[总 Q 的预测误差](total-q-cost.md)另用持出数据评价。

## 实测形状和时间

LLaDA 2.1-mini 在 H800-4，DiffusionGemma 在 H800-0。每个同形状 FA2/FA3 配对共享
物理位置、输入、KV 快照和投影行，恢复待写槽后随机交错两臂。Gemma 只切换 sliding
attention，full 为 Triton，两个对照都用分 canvas 的 Transformers experts。

每个请求从实际 HTTP 路径已经执行的 Q/K、组和后块状态中抽取一个样本。保留较短且
不等长的上下文与请求内部 Q/K 组合。2B 只从有见证的合法双组状态抽取。更高并发
来自重组这些请求状态，使用真实权重建立 KV。每次测量用同一 CUDA 流的 event 记录
一次完整 `ModelRunner.forward()`，另量从开始建立物理计划到设备完成的墙钟。

图中的每个点是一轮预热后真实计时。吞吐是 `S / T_forward`，单位为千实际 Q 行/秒。
背景区间用来观察轻载、变化较快的过渡、较高负载。阴影只标实测特征出现的范围，
不同负载的形状、前缀和专家分派变化仍会让同一总 Q 的时间分散。
LLaDA 有 112 组形状、452 个计时对，实际总 Q3–16,023。Gemma 有 91 组形状、
365 个计时对，实际总 Q32–7,200。[逐次实测 CSV](fa2-fa3-saturation.csv)。

## LLaDA 2.1-mini

高端密集补采中，完整前向的吞吐在 Q6,000–8,000 已接近后续水平。
从该区间增加到 Q12,000 以上，两后端的中位吞吐只增加约 5%。表中先对每个形状的
forward 取中位，再在区间内对各形状的吞吐取中位。

| 实际总 Q | 新增形状数 | FA2（千行/s） | FA3（千行/s） |
| ---: | ---: | ---: | ---: |
| 2,001–6,000 | 5 | 73.71 | 73.37 |
| 6,001–8,000 | 5 | 78.56 | 78.38 |
| 8,001–12,000 | 12 | 81.27 | 81.11 |
| 12,001–16,023 | 6 | 82.50 | 82.51 |

最高实测形状是 704 个请求、Q16,023。FA2/FA3 的完整 CUDA forward 中位为
193.12 / 192.57 ms，同形状回放墙钟为 463.44 / 481.85 ms。
目前的吞吐增幅放缓区间约为 Q6,000–8,000。在测量范围内，两个后端的完整前向
高端吞吐接近。这里报告的是最后一个完成的混合形状。

低 Q 补采中，单请求实际 Q3 和 Q4 的完整 CUDA forward 中位都约 15 ms。
同图保留了少数回放墙钟长尾；低 Q 时延面板使用对数纵轴。

![LLaDA FA2 与 FA3 的完整前向时延和 Q 行吞吐](fa2-fa3-llada-saturation.png)

## DiffusionGemma

从 Q513 到 Q4,700，各区间的中位吞吐约 4.8 千行/s。增加到 Q4,700–6,000 时
中位吞吐降到约 3.8 千行/s。高端重复值更分散，两后端在这几个区间的同形状
完整前向中位比为 0.9957–1.0059。补采和先前配对都保留在图中。

| 实际总 Q | 形状数 | FA2（千行/s） | FA3（千行/s） |
| ---: | ---: | ---: | ---: |
| 513–1,200 | 26 | 4.81 | 4.80 |
| 1,201–3,000 | 11 | 4.82 | 4.81 |
| 3,001–4,700 | 15 | 4.79 | 4.86 |
| 4,701–6,000 | 12 | 3.79 | 3.78 |
| 6,001–7,200 | 14 | 4.02 | 4.01 |

最高实测形状是 40 个请求、Q7,200。FA2/FA3 的完整 CUDA forward 中位为
1,778.11 / 1,778.19 ms，同形状回放墙钟为 1,972.04 / 1,969.98 ms。
从约 Q4,500–5,500 开始出现吞吐下降和较大分散，图中标出该候选区间。
表格统计初次与密集补采，高端相同区间内的吞吐仍有交叠。
低 Q 补采中，单请求 Q32 的完整 CUDA forward 为 50.72 / 50.70 ms，Q64 为
50.33 / 50.34 ms。两组均取五次测量的中位，顺序均为 FA2 / FA3。

![Gemma FA2 与 FA3 的完整前向时延和 Q 行吞吐](fa2-fa3-gemma-saturation.png)

## 能判定的硬件瓶颈

当前 n164 上 `RmProfilingAdminOnly=1`。本次执行账户 UID 1018 无有效 capability，
此前实跑 `ncu` 的 `capacity-roof-1796141677/ncu-copy.csv` 返回
`ERR_NVGPUCTRPERM`。未获得主要 GEMM 与 attention 的 Tensor Core 吞吐或实际 HBM
带宽。图中把 compute-bound 标为未确认。已有的 [GPU 标定参考](decoder-grid.md#gpu-算子的有用吞吐参考)
用实测 GEMM 和顺序复制构建设备参照，有用 FLOP 和逻辑 KV 字节无法替代运行时硬件计数。

## 原始回执与复算

路径相对于 n164 的 `/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201`。
静态图由 [绘图脚本](../../tools/mixedq_plot_q_saturation.py) 生成。先用 `extract` 读取以下
原始 JSONL，再用 `draw` 从 compact CSV 画图。新补采选用种子 20261203 与 20261219，
各两组抽样。前者补密集区间，后者覆盖两个最小预算附近。每形状两次预热，五次随机交错复测。

| 原始文件 | 完成形状 | SHA-256 |
| --- | ---: | --- |
| `llada-paired-q-profile-h4-1796222611/llada21.jsonl` | 54 | `6a1fd434d48ec719dfb407571e34d7c88a9eee048e83e333de0235688e2ec46e` |
| `llada-saturation-dense-h4-1203/llada21.jsonl` | 50 | `5547391b755b111488c094a9b8afbd9895d7f328cbc15d72a6b97b620bd62626` |
| `llada-saturation-low-h4-1203/llada21.jsonl` | 8 | `d7d5b60445617ad7817997f29786ec3025d7b18b6335d3f560757ea0d401410e` |
| `gemma-paired-q-profile-h0-1796222702/gemma.jsonl` | 45 | `8e07680fe3c92519bbcd83059d3b8fdf08538b90f2edd40110dbd2524830c8cd` |
| `gemma-saturation-dense-h0-1203/gemma.jsonl` | 38 | `0f2b2d33155280d12e74ba772a0e783babf768a378128f27f1521061c3464f63` |
| `gemma-saturation-low-h0-1203/gemma.jsonl` | 8 | `cf7d6be33848cdcfb7707cb45e8ad75fcde74a3fd831df2238e84729630c2f69` |
