"""Run a registered quality cohort with the existing decoder entry point."""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import sys

from protocol import checked_manifest, digest
from importlib.util import find_spec, module_from_spec


def long_context_module(name, replacements):
    spec = find_spec(name)
    source = Path(spec.origin).read_text()
    for original, updated in replacements.items():
        if source.count(original) != 1:
            raise ValueError((name, original, source.count(original)))
        source = source.replace(original, updated)
    module = module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)
    parent, _, attr = name.rpartition(".")
    setattr(sys.modules[parent], attr, module)
    return module


def run_module(name, arguments):
    sys.argv = [name, *map(str, arguments)]
    result = import_module(name).main()
    if result not in (None, 0):
        raise SystemExit(result)


def export_text(output, manifest, tokenizer):
    task_ids = [r["task_id"] for r in manifest["samples"]]
    rows = [json.loads(line) for line in (output / "outputs.jsonl").read_text().splitlines() if line.strip()]
    by_task = {}
    for row in rows:
        if not row.get("first_pass", True):
            continue
        key = str(row["task_id"])
        assert key not in by_task, key
        ids = row.get("output_ids", row.get("generated_ids"))
        assert isinstance(ids,list) and all(type(token) is int for token in ids), row.keys()
        assert len(ids) <= manifest["max_new_tokens"]
        assert row.get("max_new_tokens",2048) == 2048
        text = tokenizer.decode(ids, skip_special_tokens=True)
        by_task[key] = dict(task_id=key, text=text, output_ids=ids,
                            stop=row.get("stop",row.get("finish_reason","")),first_pass=True)
    assert by_task.keys() == set(task_ids), (len(by_task),len(task_ids))
    target = output / "first-pass.jsonl"
    with target.open("x") as writer:
        for task_id in task_ids:
            writer.write(json.dumps(by_task[task_id],ensure_ascii=False,separators=(",",":"))+"\n")
    return target


def load_scheduler():
    # Keep the original calibration metadata while extending generation.
    return long_context_module("tools.mixedq_scheduler32", {
        "B, CAP, WARMUP, MEASURED = 32, 512, 8, 32":
            "B, CAP, WARMUP, MEASURED = 32, 2048, 8, 32",
        'expected_db = dict(model="llada21", cap=CAP,':
            'expected_db = dict(model="llada21", cap=512,',
    })


def run(args):
    manifest=checked_manifest(args.manifest,args.manifest_sha)
    if args.smoke:
        assert len(manifest["samples"]) <= args.batch
    else:
        from protocol import COUNTS
        assert len(manifest["samples"]) == COUNTS[manifest["task"]]
    import torch
    assert torch.cuda.device_count()==1
    visible=str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    assert visible==args.gpu_uuid.lower().removeprefix("gpu-")
    family = "sdar" if args.profile == "sdar" else "llada"
    if manifest["task"] in ("humaneval", "mbpp", "ifeval") and args.method in ("flowblock", "mixedq"):
        assert all(isinstance(row["reference"], dict) and row["reference"] for row in manifest["samples"])
        core = long_context_module("release.sdar_gsm.workload", {
            "if not other and (not isinstance(reference, str) or not reference.strip()):":
                "if not isinstance(reference, dict) or not reference:",
        })
    else:
        core=import_module("release.sdar_gsm.workload")
    core.CAP = manifest["max_new_tokens"]
    old_load=core.load_workload

    def load_extra(path,**kwargs):
        assert Path(path).resolve()==args.manifest.resolve()
        workload=old_load(path,expected_unique=len(manifest["samples"]))
        assert workload.task_ids == tuple(r["task_id"] for r in manifest["samples"])
        return workload

    core.load_workload=load_extra
    if args.method=="mixedq" and family=="llada":
        llada=long_context_module("release.quality_recovery_20261211.llada", {
            "import tools.mixedq_scheduler32 as scheduler": "scheduler = load_scheduler()",
            '"max_new_tokens": 512': '"max_new_tokens": 2048',
        })
        llada.load_scheduler=load_scheduler
        options=["--manifest",args.manifest,"--checkpoint",args.checkpoint,"--sglang-checkout",args.checkout,
                 "--gpu",args.gpu_uuid,"--batch",args.batch,"--fixed-arm",args.budget,"--output",args.output,
                 "--price-library",args.code/"compiled-cpu/libmixedq_price.so",
                 "--quote-extension",args.code/"compiled-cpu/_mixedq_quote_state.so"]
        if args.profile=="llada20":
            options+=["--llada-profile","llada20","--tpf-inputs",args.atlas]
        run_module("release.quality_recovery_20261211.llada",options)
    elif args.method=="mixedq":
        long_context_module("experiments.sdar-serving.srt_wave", {
            "not spec.prompt_ids or spec.max_new_tokens != 512 or":
                "not spec.prompt_ids or spec.max_new_tokens != 2048 or",
            "expected a nonempty SDAR prompt and cap512":
                "expected a nonempty SDAR prompt and cap2048",
        })
        timing=args.code/"release/inputs/sdar/time.json"
        gains=args.code/"release/inputs/sdar/gains.npz"
        os.environ["BDLM_FIXED_Q_ARM"]=args.budget
        os.environ["MIXEDQ_WARMUP_COUNT"]="0"
        pool_options = []
        if manifest["task"] == "mbpp":
            long_context_module("release.sdar_gsm.capacity", {
                "        lengths = [len(item.input_ids) for item in items]":
                    '        if name == "warmup" and not items:\n'
                    '            continue\n'
                    '        lengths = [len(item.input_ids) for item in items]',
            })
            pool_options.append("--paired-fifo-kv-pool")
        run_module("release.sdar_gsm.cli",["--mode","run","--arm","mixedq","--allow-gpu","--gpu",args.gpu,
            *pool_options,
            "--cap",2048,"--workload",args.manifest,"--checkpoint",args.checkpoint,"--checkout",args.checkout,"--batch",args.batch,
            "--warmup-count",0,"--output",args.output,"--timing",timing,"--timing-sha256",digest(timing),
            "--gains",gains,"--gains-sha256",digest(gains),
            "--atlas-sha256","766e9d4969d4b42e52c5ba3a036e9e616de8c96b4dfa89064d32bad49b873947",
            "--expected-workload-sha256",load_extra(args.manifest).payload_sha256])
    elif args.method=="flowblock":
        os.environ["BDLM_QUALITY_SPEED_QUEUE"]="1"
        options=["--model",family,"--checkpoint",args.checkpoint,"--checkout",args.checkout,
                 "--corpus",args.manifest,"--batch-size",args.batch,"--warmup-count",args.batch*4,"--out",args.output]
        if args.profile=="llada20":
            options+=["--llada20"]
        run_module("tools.mixedq_flowblock_srt",options)
    elif args.method=="native" or args.method=="focus":
        from baseline_engine import generate
        generate(args,manifest,family)
    else:
        raise ValueError(args.method)

    from release.sharegpt_main_20261210.focus.focus_native_runner import load_tokenizer
    first=export_text(args.output,manifest,load_tokenizer(args.checkpoint,family))
    evidence=dict(model=args.profile,method=args.method,budget=args.budget,batch=args.batch,cap=manifest["max_new_tokens"],
                  gpu_uuid=args.gpu_uuid,manifest_sha256=args.manifest_sha,outputs_sha256=digest(first),
                  raw_sha256=digest(args.output/"outputs.jsonl"),count=len(manifest["samples"]),smoke=args.smoke)
    (args.output/"quality-evidence.json").write_text(json.dumps(evidence,sort_keys=True)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","checkpoint","checkout","code","output","atlas","focus-root","native-source"):
        parser.add_argument("--"+name,type=Path,required=name not in ("atlas","focus-root","native-source"))
    parser.add_argument("--manifest-sha",required=True)
    parser.add_argument("--gpu",type=int,required=True)
    parser.add_argument("--gpu-uuid",required=True)
    parser.add_argument("--profile",choices=("llada20","llada21","llada21-quality","sdar"),required=True)
    parser.add_argument("--method",choices=("mixedq","native","flowblock","focus"),required=True)
    parser.add_argument("--batch",type=int,choices=(1,16,64),required=True)
    parser.add_argument("--budget",required=True)
    parser.add_argument("--smoke",action="store_true")
    run(parser.parse_args())
