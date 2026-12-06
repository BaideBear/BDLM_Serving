"""Run the pinned Optimus engine's own forward estimator on the target checkpoint."""

from argparse import ArgumentParser
import asyncio
from collections import defaultdict
import json
import os
from pathlib import Path
import runpy
import sys


UPSTREAM = "7343a37b2a69337caa452f17b59727dc6665f039"


async def qualify(checkpoint, chunk, out):
    from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
    from lmdeploy.pytorch.engine import Engine
    from lmdeploy.pytorch.engine.engine_loop import EngineLoop
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    mask_id = tokenizer.convert_tokens_to_ids("<|mask|>")
    text = ("Write a short explanation of why ice floats.",
            "List the first six triangular numbers and briefly explain the pattern.",
            "Name two practical uses of a pendulum. Use one sentence per example.",
            "Which is larger, seven eighths or five sixths? Give a short explanation.")
    prompts = {}
    for i, content in enumerate(text):
        prompts[i] = tokenizer.apply_chat_template([dict(role="user", content=content)],
                                                   tokenize=True, add_generation_prompt=True)
    limits = (48, 48, 64, 32)
    audit = []
    deliveries = defaultdict(list)
    owed = defaultdict(set)
    original = EngineLoop._make_infer_outputs

    def observed(loop, batched_outputs, running, model_inputs):
        decode = bool(model_inputs.is_decoding)
        trace = batched_outputs.dllm_step_trace
        flags = batched_outputs.extra_outputs
        edits = flags.t2t_written.view(len(running), -1).tolist() if decode else None
        confirmed = flags.t2t_confirmed.tolist()
        prior = [msg.num_history_ids for msg in running]
        result = original(loop, batched_outputs, running, model_inputs)
        rows = []
        for i, msg in enumerate(running):
            ids = prompts[msg.session_id]
            generated = tuple(msg.generated_ids.tolist())
            if msg.valid_ids[:len(ids)].tolist() != ids:
                raise RuntimeError("Optimus changed a prompt token")
            prefix = deliveries[msg.session_id]
            if generated[:len(prefix)] != tuple(prefix):
                raise RuntimeError("Optimus changed an already committed token")
            delta = generated[len(prefix):]
            if delta and not confirmed[i]:
                raise RuntimeError("Optimus delivered before T2T confirmation")
            if mask_id in delta or len(generated) > limits[msg.session_id]:
                raise RuntimeError("Optimus delivered an invalid token or exceeded the cap")
            prefix.extend(delta)
            record = dict(session=msg.session_id, start=prior[i], confirmed=confirmed[i],
                          delivered=len(delta), advanced=msg.num_history_ids-prior[i])
            if decode:
                step = trace.sequences[i]
                selected = set(step.forward_positions_local)
                changed = {j for j, yes in enumerate(edits[i]) if yes}
                if not changed <= selected or any(prior[i]+j < len(ids) for j in changed):
                    raise RuntimeError("Optimus edited a row outside the original eligible query set")
                if changed and (record["confirmed"] or record["advanced"]):
                    raise RuntimeError("Optimus retired an edited block before its KV was refreshed")
                encoded = {prior[i]+j for j in selected}
                if not owed[msg.session_id] <= encoded:
                    raise RuntimeError("Optimus' original query planner omitted an unpaid T2T write")
                refreshed = len(owed[msg.session_id])
                owed[msg.session_id] = {prior[i]+j for j in changed if step.sampled_token_ids[j] != mask_id}
                record.update(q=len(selected), selected=sorted(selected), edited=sorted(changed),
                              t2t_refreshed=refreshed,
                              m2t=sum(step.row_token_ids[j] == mask_id
                                      and step.sampled_token_ids[j] != mask_id for j in selected))
            rows.append(record)
        audit.append(dict(decode=decode, rows=rows))
        return result

    engine = Engine.from_pretrained(str(checkpoint), engine_config=PytorchEngineConfig(
        tp=1, max_batch_size=2, eager_mode=True, cache_max_entry_count=.7, enable_prefix_caching=False,
        dllm_block_length=32, dllm_denoising_steps=32, dllm_confidence_threshold=.9,
        dllm_enable_delayed_cache=True, dllm_chunked_decode_enabled=True, dllm_chunk_size=chunk, dllm_trace=True))
    EngineLoop._make_infer_outputs = observed

    async def generate(sid):
        client = engine.create_instance()
        stream = client.async_stream_infer(
            sid, input_ids=prompts[sid], gen_config=GenerationConfig(
                max_new_tokens=limits[sid], stop_token_ids=[tokenizer.eos_token_id],
                temperature=1., top_k=1, top_p=1.), sequence_start=True, sequence_end=True, stream_output=True)
        try:
            result = []
            async for output in stream:
                result.extend(output.token_ids)
            return result
        finally:
            await stream.aclose()
            await client.async_end(sid)

    try:
        one = await generate(0)
        batch = await asyncio.gather(*(generate(i) for i in (1, 2, 3)))
        actual = [one, *batch]
        for sid, ids in enumerate(actual):
            if not ids or ids != deliveries[sid]:
                raise RuntimeError("Optimus client stream differs from the confirmed ledger")
    finally:
        (out/"waves.json").write_text(json.dumps(audit, indent=2) + "\n")
        EngineLoop._make_infer_outputs = original
        engine.close()

    decoder = [x["rows"] for x in audit if x["decode"]]
    edited = sum(len(r["edited"]) for wave in decoder for r in wave)
    if not edited or not any(len(wave) == 2 for wave in decoder):
        raise RuntimeError("qualification did not capture both a T2T edit and real two-request decode")
    result = dict(status="complete", chunk=chunk, forwards=len(decoder), edited=edited,
                  t2t_refreshed=sum(r["t2t_refreshed"] for wave in decoder for r in wave),
                  two_request_waves=sum(len(wave) == 2 for wave in decoder),
                  mixed_q_waves=sum(len({r["q"] for r in wave}) > 1 for wave in decoder),
                  delivered=[len(ids) for ids in actual], prompt_lengths=[len(ids) for ids in prompts.values()])
    (out/"summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int)
    parser.add_argument("--chunks", nargs="+", type=int)
    parser.add_argument("--qualify-t2t", type=int, metavar="CHUNK")
    parser.add_argument("--profile-t2t", action="store_true", help="profile with the qualified T2T engine")
    parser.add_argument("--unmask-dataset", type=Path, help="local ShareGPT-format calibration inputs")
    parser.add_argument("--unmask-count", type=int, default=90)
    parser.add_argument("--unmask-concurrency", type=int, default=32)
    parser.add_argument("--elastic-corpus", type=Path, help="run the original elastic scheduler on the frozen FIFO")
    parser.add_argument("--elastic-concurrency", type=int)
    parser.add_argument("--elastic-prefill-rows", type=int, default=8192)
    parser.add_argument("--elastic-backlog", type=int, help="client sessions queued beyond the engine cap")
    parser.add_argument("--elastic-admission-trace", action="store_true")
    parser.add_argument("--elastic-forward-profile", action="store_true",
                        help="use native synchronized forward attribution in an independent diagnostic window")
    parser.add_argument("--elastic-planner-profile", action="store_true",
                        help="time the original chunk choice, physical row fill, and complete model inputs")
    parser.add_argument("--elastic-steady-windows", type=int, default=1,
                        help="measure this many contiguous blocks of 32 decoder waves after warmup")
    parser.add_argument("--elastic-request-count", type=int,
                        help="measure this many requests to terminal completion after a separate warmup")
    parser.add_argument("--framework-shape-rounds", nargs="+", type=int, default=(),
                        help="archive exact inputs of selected native IBS decoder shapes for framework replay")
    parser.add_argument("--cohort", choices=("frozen90", "extension90"), default="extension90")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output-length", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if (args.framework_shape_rounds or args.elastic_planner_profile) and args.elastic_corpus is None:
        parser.error("framework or planner diagnostics require the elastic benchmark")
    if args.elastic_request_count is not None and args.elastic_corpus is None:
        parser.error("a fixed elastic request count requires a corpus")
    if args.elastic_steady_windows < 1 or (args.elastic_steady_windows > 1 and not args.elastic_corpus):
        parser.error("steady windows require a positive count and the elastic benchmark")

    source = args.source.resolve(strict=True)
    if (source/"upstream.commit").read_text().strip() != UPSTREAM:
        raise ValueError("Optimus source snapshot does not match the experiment pin")
    checkpoint = args.checkpoint.resolve(strict=True)
    out = args.out.resolve()
    run = source/"scheduler/build_fwd_estimator.py"
    out.mkdir()
    (out/"upstream.commit").write_text(UPSTREAM + "\n")
    os.chdir(source)
    sys.path.insert(0, str(source))
    if args.elastic_corpus is not None:
        from tools.mixedq_scheduler32 import MEASURED

        if not args.elastic_concurrency or min(args.elastic_concurrency, args.elastic_prefill_rows) < 1:
            parser.error("elastic evaluation needs positive concurrency and prefill capacity")
        if args.elastic_backlog is not None and args.elastic_backlog < 0:
            parser.error("elastic backlog must be nonnegative")
        if args.framework_shape_rounds and (not args.elastic_forward_profile
                or len(set(args.framework_shape_rounds)) != len(args.framework_shape_rounds)
                or not all(1 <= r <= MEASURED for r in args.framework_shape_rounds)):
            parser.error("framework shapes require distinct profiled elastic decoder rounds")
        from integrations.optimus.fifo import run
        os.environ["OPTIMUS_LLADA21_T2T"] = "1"
        asyncio.run(run(checkpoint, source, args.elastic_corpus.resolve(strict=True), args.seed,
                        args.cohort, args.elastic_concurrency, out, prefill_rows=args.elastic_prefill_rows,
                        backlog=args.elastic_backlog, trace_admission=args.elastic_admission_trace,
                        profile_forward=args.elastic_forward_profile,
                        framework_shape_rounds=args.framework_shape_rounds,
                        profile_planner=args.elastic_planner_profile, steady_windows=args.elastic_steady_windows,
                        request_count=args.elastic_request_count))
        return
    if args.qualify_t2t is not None:
        os.environ["OPTIMUS_LLADA21_T2T"] = "1"
        asyncio.run(qualify(checkpoint, args.qualify_t2t, out))
        return
    if args.profile_t2t:
        os.environ["OPTIMUS_LLADA21_T2T"] = "1"
    if args.unmask_dataset is not None:
        if not args.chunks:
            parser.error("unmask calibration needs --chunks")
        run = source/"scheduler/build_unmask_estimator.py"
        sys.argv = [str(run), str(checkpoint), "--dataset", str(args.unmask_dataset.resolve(strict=True)),
                    "--chunk-sizes", *map(str, args.chunks), "--num-prompts", str(args.unmask_count),
                    "--concurrency", str(args.unmask_concurrency), "--block-length", "32",
                    "--tp", "1", "--output-dir", str(out)]
        runpy.run_path(str(run), run_name="__main__")
        return
    if not args.batches or not args.chunks:
        parser.error("forward calibration needs both --batches and --chunks")
    print(f"Original Optimus forward estimator. T2T adapter {'on' if args.profile_t2t else 'off'}.", flush=True)
    sys.argv = [str(run), str(checkpoint), "--batch-sizes", *map(str, args.batches),
                "--chunk-sizes", *map(str, args.chunks), "--fixed-input-len", "32",
                "--fixed-output-len", str(args.output_length), "--block-length", "32",
                "--tp", "1", "--num-repeats", str(args.repeats), "--output-dir", str(out)]
    runpy.run_path(str(run), run_name="__main__")


if __name__ == "__main__":
    main()
