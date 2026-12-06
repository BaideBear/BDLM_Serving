"""Enable the stock Optimus observers on a *private harness copy*, never on the engine."""
import hashlib
from pathlib import Path
import sys

p = Path(sys.argv[1]) / "integrations/optimus/fifo.py"
s = p.read_text()
if "rt_observe_epoch" in s:
    raise ValueError("already instrumented")

def patch(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)

patch("or trace_admission or profile_forward or profile_planner", "or trace_admission")
patch("if is_prefill or cutoff.is_set():", "if is_prefill or cutoff.is_set() or (request_count is not None and not finite_capture):")
patch("    completions = []", "    completions = []\n    rt_observe_epoch = 0\n    pending_prefill = []")
patch("        before = [msg.num_new_tokens", "        output_begin = perf_counter_ns()\n        before = [msg.num_new_tokens")
patch("        forward_ms = None", "        output_ms = (perf_counter_ns()-output_begin)/1e6\n        forward_ms = None")
patch("                prefill_forward_ms.append(forward_ms)", "                prefill_forward_ms.append(forward_ms)\n                pending_prefill.append(forward_ms)")
patch("                             submitted=submitted))", """                             submitted=submitted, forward_profile_ms=forward_ms,
                             planner=planner, outputs_ms=output_ms, prefill_times=list(pending_prefill),
                             end_ms=(perf_counter_ns()-rt_observe_epoch)/1e6))
            pending_prefill.clear()""")
patch("            start = perf_counter_ns()\n            tasks = [asyncio.create_task(supply(request_count", "            start = rt_observe_epoch = perf_counter_ns()\n            tasks = [asyncio.create_task(supply(request_count")
if "--timeline" in sys.argv[2:] or "--agent-stamps" in sys.argv[2:]:
    # Timestamps on the same monotonic clock; no changes to CUDA streams.
    patch("            result = original_inputs(maker, messages, is_prefill)",
          "            current_plan['begin_ms'] = (timestamp-rt_observe_epoch)/1e6\n"
          "            result = original_inputs(maker, messages, is_prefill)")
    patch("planner=planner, outputs_ms=output_ms, prefill_times=list(pending_prefill),",
          "planner=planner, outputs_ms=output_ms, output_begin_ms=(output_begin-rt_observe_epoch)/1e6,\n"
          "                             prefill_times=list(pending_prefill),")
if "--agent-stamps" in sys.argv[2:]:
    patch("    engine = None\n", """    from lmdeploy.pytorch.engine.model_agent import BaseModelAgent
    native_model = BaseModelAgent._async_model_forward
    native_sample = BaseModelAgent.async_sampling_logits
    agent_events = deque()
    def stamp():
        return (perf_counter_ns()-rt_observe_epoch)/1e6
    async def model(agent, inputs, *args, **kwargs):
        measure = inputs.is_decoding and finite_capture and not cutoff.is_set()
        if measure:
            row = dict(model_begin=stamp(), n_model=inputs.seq_length.size(0))
            agent_events.append(row)
        value = await native_model(agent, inputs, *args, **kwargs)
        if measure:
            row['model_return'] = stamp()
        return value
    async def sampling(agent, logits, sampling_inputs, inputs):
        measure = inputs.is_decoding and finite_capture and not cutoff.is_set()
        if measure:
            row = agent_events[-1]
            row['sample_begin'] = stamp()
        value = await native_sample(agent, logits, sampling_inputs, inputs)
        if measure:
            row['sample_return'] = stamp()
        return value
    BaseModelAgent._async_model_forward = model
    BaseModelAgent.async_sampling_logits = sampling
    engine = None
""")
    patch("            pending_prefill.clear()", """            event = agent_events.popleft()
            assert event['n_model'] == n and event['sample_return'] <= (output_begin-rt_observe_epoch)/1e6
            rows[-1]['agent_event'] = event
            pending_prefill.clear()""")
    patch("            EngineLoop._make_infer_outputs = original_outputs",
          "            BaseModelAgent._async_model_forward = native_model\n"
          "            BaseModelAgent.async_sampling_logits = native_sample\n"
          "            EngineLoop._make_infer_outputs = original_outputs")
print("observer input SHA256", hashlib.sha256(p.read_bytes()).hexdigest())
# Atomically replace; benchmark snapshots may use hard-linked immutable inputs.
tmp = p.with_suffix(".tmp")
tmp.write_text(s)
tmp.replace(p)
