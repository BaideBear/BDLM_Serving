# Gemma 异形 Batch 的首次执行长尾

2026 年 12 月 4 日，n164 H800。P256 TimeDB 的部分预算形状在首次执行时停顿几十秒，随后重复恢复。原始采样保存在 `timedb-per-batch200-gemma-p256-recovery-h4-1796308490`，定点回放保存在 `gemma-timedb-tail-h0-1204-*`。逐轮记录和 trace 留在集群。

## 已定位到采样结算和前向里的设备内存分配压力

原始长尾集中在 `repeat_id=0`。同一形状的后续 CUDA 前向接近 0.24–0.32 秒。发生停顿时观察到 GPU 利用率一度为 0%，Gemma 进程等待 `rwsem_down_write_slowpath`，同主机的 NVIDIA 设备查询也观察到驱动读锁等待。Nsight 两次在模型开始前超时。CUDA event 记录的是事件之间经过的时间，其中可能包含执行流等待。[CUDA event 计时说明](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

H800-0 的轻量回放使用相同 P256 输入、预算向量、每请求实算 Q 与冻结初态。关闭 `expandable_segments` 后，四个代表配置的实际选行与逐步状态指纹均匹配 H800-4 原测。两卡及历史分配状态不同，下表用于定位等待阶段。

| 配置 | 实算 Q | H800-4 原始首轮（秒） | H800-0 关闭 expandable 后首轮（秒） | 其中模型提交（秒） | 其中采样结算（秒） | 首轮设备分配 / 释放 / 重试 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S-450 | 1,474 | 0.553 | 42.694 | 0.285 | 42.004 | 1,030 / 0 / 0 |
| S-488 | 2,589 | 63.094 | 8.168 | 0.813 | 6.990 | 281 / 0 / 0 |
| S-503 | 3,150 | 117.698 | 18.130 | 1.096 | 16.657 | 142 / 0 / 0 |
| S-516 | 3,721 | 128.622 | 150.700 | 74.026 | 76.266 | 932 / 795 / 1 |

H800-0 把 S-450 放在回放窗口的第一个形状，原测的该形状前已执行同一 Batch 的其他形状。最大的 S-516 两次热重复为 0.905 和 1.200 秒，分配、释放和重试均为 0。PyTorch 的 allocator 回执指出冷形状在申请设备内存，重试时回收大量缓存。具体耗时的 CUDA API 仍未得到时间轴确认。[PyTorch 分配器源码](https://github.com/pytorch/pytorch/blob/v2.9.1/c10/cuda/CUDACachingAllocator.cpp)

Gemma 的采样器原来将每个更新位置的 self-conditioning 信号单独 `clone`。定点验证同时考察固定 logits 工作区与复用一个 BF16 self-conditioning 缓冲区。后者把一次更新的若干行合并为一次拷贝，回放分支销毁后再复用地址。该作用域适用于短命的 TimeDB 回放分支，持续在线请求需要单独验收缓冲所有权。纯数值对照已核对 token、接受位图、RNG 和 BF16 缓存内容一致。

复测用 `tools.mixedq_timedb_tail_targets` 从原始样本生成清单，保留首轮至少 5 秒的形状、OOM、慢轮边界和被边界跳过的形状。再用 `tools.mixedq_timedb_profile --shape-manifest` 按原顺序和固定输入重放。修复验证记录首轮与热轮时延、物理行数、状态指纹、分配设备次数和是否触发重试。
