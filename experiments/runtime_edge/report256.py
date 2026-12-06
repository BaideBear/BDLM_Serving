"""Render the transport/kernel attribution tables from aggregated counters only."""
import json
from pathlib import Path


root = Path(__file__).parent
d = json.loads((root/"profile256.json").read_text())
out = []


def line(s=""):
    out.append(s)


def table(headers, rows):
    line("|"+"|".join(headers)+"|")
    line("|"+"|".join("---" for _ in headers)+"|")
    for row in rows:
        line("|"+"|".join(f"{v:,.2f}" if isinstance(v, float) else str(v) for v in row)+"|")
    line()


groups = ("all","full","full_after8","tail")
m,o,ms,os = ("mixed_light","opt_agent","mixed_sync","opt_sync")


def v(run, group, field, kind="mean"):
    return d[run]["groups"][group][field][kind]


line("# 并发 256：Mixed-Q 与 Optimus 的时间花在哪里")
line()
line("模型 LLaDA 2.1-mini，n164 H800 0，同序 2,048 个请求、长度上限 512，另用 512 个请求预热。"
     "算法为冻结的 Mixed-Q +10%（允许零预测收益升档），对照是冻结的 Optimus IBS + T2T。"
     "完整计时包括首批、补位、排空和收尾。GPU4 未参与本次阶段对照。")
line()
line("## 整个队列，而不是只截取一个满载窗口")
table(["运行","decoder F","满批 F","实际 Q","M2T","交付 token","TPF","总秒数","交付 token/s"],[
    [k,d[k]["groups"]["all"]["F"],d[k]["groups"]["full"]["F"],
     *[int(v(k,"all",f,"sum")) for f in ("q","m2t","committed")], d[k]["tpf"],d[k]["wall"]/1000,d[k]["tps"]]
    for k in d])
line("`control` 是未加本轮探针的对照。`light`、`agent` 只用单调时钟，不添加 CUDA 同步；"
     "`sync` 用于辨别 GPU 等待，不用来代表常规吞吐。相同方法所有运行逐轮的 "
     "(实际请求数、实际 Q、M2T、交付数) 哈希一致。不要用两种不同算法的交付/M2T 比率直接推断 T2T 或丢弃原因。")
line()
line("## 每轮的时间分布")
table(["运行","范围","轮数","实际 Q/F","TPF","交付/F","墙钟均值 ms","P50","P95"],[
    [k,g,d[k]["groups"][g]["F"],v(k,g,"q"),v(k,g,"m2t"),v(k,g,"committed"),v(k,g,"cycle"),
     v(k,g,"cycle","p50"),v(k,g,"cycle","p95")] for k in (m,o) for g in groups])
line("`full` 只包括实际有 256 个请求的 decoder 轮；`tail` 是其余轮，不表示每条请求都在收尾。"
     "`full_after8` 排除每次测量最初的 8 轮（Mixed-Q 此处有额外布局交叉校验）。"
     "轮间隔从上一轮输出到本轮输出；第一次从队列计时开始。最后一个输出之后关闭队列的时间另计。")
line()
line("## 两个引擎的对照：每轮墙钟分为四部分")
line("前三项按功能对齐，不是相同指令或相同工作量。第四项是从真实轮间隔减去前三项的余数，包含 prompt 准备、补位和其余框架工作。单位 ms/轮，差值为 Mixed-Q 减 Optimus。")
line()
keys = ("pre_input","ready_model","finish_output","other","cycle")
names = ("预算和输入准备","模型开始到结果可采样附近","采样、状态提交及输出","首填、补位及其余","整轮")


def val(k,g,p):
    return v(k,g,p) if p!="other" else v(k,g,"cycle")-sum(v(k,g,j) for j in keys[:3])


for g in groups:
    line("### "+g); line()
    table(["成本","Mixed-Q","Optimus","差"],[
        [l,val(m,g,p),val(o,g,p),val(m,g,p)-val(o,g,p)] for l,p in zip(names,keys)])
line("Mixed-Q 准备包括预算选择、物化 Q 行、预留、布局回执与绑定；模型段从绑定结束到 logits 校验与 KV 行账本更新完毕；"
     "输出段包含采分、控制器提交、释放与本轮 decoder 收尾。Optimus 准备从 create_model_inputs 进入到实际模型入口，"
     "模型段到 async_sampling_logits 进入（其前已有原生 `.item()`）；输出段到输出回调结束含观测取数。"
     "若输入构造提前覆盖上一轮，不应把各项解释为互斥墙钟；本次可通过 `negative_input_gaps` 检查。"
     "两个模型段都不是纯 GPU kernel 时间，不能用这张表定位单个算子。")
line()
line("## 分解 Mixed-Q")
table(["计时段（ms/F）","全队列","满载","满载去前8","排空"],[
    [label,*[v(k,g,p) for g in groups]] for k,p,label in [
        (m,"initial","首批 prompt 摊销"),(m,"refill","后续补位"),
        (m,"planner","预算计划，含 10% 升档"),(m,"selected_grants","预算变为请求执行行"),
        (m,"selection_and_reserve","预留槽位"),(m,"receipt_and_validation_plan","布局、回执与校验计划"),
        (m,"worker_and_bind","worker 输入与 KV 绑定"),(m,"ready_model","模型至可采样（无新同步）"),
        (m,"sample_and_commit","采样与提交"),(m,"outer_other","外层未单列项"),
        (m,"cuda","另列：模型 CUDA events，不可相加"),(ms,"model_submit","同步诊断：发射"),
        (ms,"model_wait","同步诊断：等模型结束"),(ms,"finite_check","同步诊断：logits 检查"),
        (ms,"logit_checks_and_kv_ledger","同步诊断：校验后 KV 行记录"),(ms,"scores_ms","采样子项：收集分数"),
        (ms,"controller_ms","采样子项：逐请求控制器提交"),(ms,"ledger_audit_ms","采样子项：账本验证"),
        (ms,"bookkeeping_ms","采样子项：其他及释放")]])
line("## 分解 Optimus")
table(["计时段（ms/F）","全队列","满载","满载去前8","排空"],[
    [label,*[v(k,g,p) for g in groups]] for k,p,label in [
        (o,"before_inputs","上轮输出结束到本轮输入开始（含 prefill）"),
        (o,"model_inputs_wall_ms","构造 decoder 输入"),(o,"chunk_selection_ms","其中：选 chunk"),
        (o,"physical_rows_ms","其中：填实际行"),(o,"native_submit","原生模型调用至异步返回"),
        (o,"native_after_submit","模型返回至采样入口（含等待）"),(o,"native_sample_return","采样函数主机返回"),
        (o,"native_post","采样返回至输出回调进入（含 post_sampling、异步等待）"),
        (o,"outputs","原生主机输出回调，含观测前置 token 计数"),(os,"sync_forward","同步诊断：decoder 模型"),
        (os,"prefill_sync","同步诊断：两轮之间的 prefill 模型总计")]])
line("## 解读与复现")
line("稳定满载窗口中，输入准备多 14.59 ms，采样提交多 16.34 ms，模型至可采样没有更慢，补位及其余少 12.50 ms。"
     "对应的是不同策略的在线真实负载，不宜把以上差额全算作可消除的实现开销。建议先优化逐请求控制器与输入布局构造；"
     "不改变升档决策、行选择、提交验证或终止条件。满载最初 8 轮的额外布局审计也值得和服务热路径分开核算。")
line()
line("交付吞吐 = (M2T/F) × (交付/M2T) × (F/秒)。单轮解开的 MASK 不等于当轮交付量。"
     "先比较满载的输入准备和采样提交，再看相同 Q、KV 形状下的模型。"
     "[已有同形状重放](../../docs/mixedq/scheduler32/optimus-recheck-h800.json)覆盖 BS256、Q 2,072–2,491，"
     "SGLang FA2 的同步模型调用 40.95–44.69 ms，Optimus 46.37–53.12 ms；不是当前所有在线轮的等形状对照。")
line()
line("完整聚合（含各项 P50、P95、轮数、队列和逐轮计数哈希）：[profile256.json](profile256.json)。"
     "原始逐轮记录仅在 n164 的 `mixedq-srt-1201/<lane>` 下。")
line()
line("在独立运行副本上用 `instrument_mixed.py COPY [--timeline-only]` 和 "
     "`instrument_fifo.py COPY [--timeline|--agent-stamps]` 安装计时；不写入冻结的原生引擎。"
     "所有 Mixed-Q 测量继承 [run.sh](run.sh) 的 fast2 配置，只有 control 关闭阶段保留；"
     "Optimus control 不开探针，sync 开原生 forward + planner 计时，另两组仅开 planner。"
     "用 `python3 profile256.py $ROOT` 在集群生成聚合，`python3 report256.py` 重建本报告。")
(root/"PROFILE256.md").write_text("\n".join(out)+"\n")
