"""Run the archived LLaDA Mixed-Q scheduler with a clocked admission queue."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys

import online_llada


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected scheduler source for {old!r}")
    return source.replace(old, new)


def patched_scheduler(source):
    source = change(source, "    finite = request_count is not None\n",
                    "    online = online_hooks.WINDOW\n    finite = request_count is not None\n")
    source = change(source, "    if finite and (request_count < 2*n or complete_first_cycle",
                    "    if finite and ((request_count < 2*n and online_hooks.PANEL is None) or complete_first_cycle")
    source = change(source, "        for offset, (index, prompt) in islice(queue, gap):\n",
                    "        entries = islice(queue, gap) if online is None else online.due_prompts(\n"
                    "            gap, live=driver.live)\n"
                    "        for offset, (index, prompt) in entries:\n")
    source = change(source, "            admitted.append((rid, prompt_q))\n",
                    "            if online is not None:\n                online.admit(rid, offset)\n"
                    "            admitted.append((rid, prompt_q))\n")
    source = change(source, "        fifo_start = tick\n        initial, initial_prefill_q, initial_prefill_profile, _ = fill(wave=0)\n",
                    "        fifo_start = tick\n        if online is not None:\n            online.start()\n"
                    "        initial, initial_prefill_q, initial_prefill_profile, _ = fill(wave=0)\n")
    source = change(source, "        for i in count():\n            if finite and len(finite_completed) == request_count:\n",
                    "        for i in count():\n            if online is not None and online.expired():\n                break\n"
                    "            if finite and len(finite_completed) == request_count:\n")
    source = change(source, "            ready = tuple(driver.live) if previous is None else previous\n",
                    "            ready = tuple(driver.live) if previous is None else previous\n"
                    "            if online is not None and (not ready or online.expired()):\n"
                    "                break\n"
                    "            decoder_subset = online.decoder_group(ready) if online is not None else None\n"
                    "            if decoder_subset is not None:\n"
                    "                ready = decoder_subset\n")
    source = change(source, "                                     eligible=previous,\n",
                    "                                     eligible=previous if decoder_subset is None else decoder_subset,\n")
    source = change(source, "            retired, new_tokens = 0, 0\n            finished = []\n",
                    "            if online is not None:\n                online.settle(ready, inputs)\n"
                    "            retired, new_tokens = 0, 0\n            finished = []\n")
    source = change(source, "                if len(ready) != min(n, remaining):\n",
                    "                if online is None and len(ready) != min(n, remaining):\n")
    source = change(source, "    finally:\n        for live in driver.live:\n            driver.release(live)\n",
                    "    finally:\n        if online is not None:\n            online.stop()\n"
                    "        for live in driver.live:\n            driver.release(live)\n")
    source = change(source, "    if finite:\n        expected = {f\"fifo-",
                    "    if online is not None:\n        return rounds, {\"allocator_restored\": True}\n"
                    "    if finite:\n        expected = {f\"fifo-")
    source = change(source, "                if args.fixed_request_count is not None:\n                    run_options[\"warmup_policy\"] = None\n",
                    "                if online_hooks.PANEL is not None:\n"
                    "                    run_options[\"warmup_policy\"] = None\n"
                    "                    rounds, summary = online_hooks.run_panel(\n"
                    "                        run_window, runner, cfg, bind, prompts, special, args.count, policy, run_options)\n"
                    "                elif args.fixed_request_count is not None:\n"
                    "                    run_options[\"warmup_policy\"] = None\n")
    source = change(source, "                driver.pay_prompt_jobs(jobs, defer_prompt_check=defer)\n",
                    "                if online is None:\n"
                    "                    online_hooks.note_static_prefill(defer)\n"
                    "                    driver.pay_prompt_jobs(jobs, defer_prompt_check=defer)\n"
                    "                else:\n"
                    "                    online.pay_prefill(driver, jobs, defer_prompt_check=defer)\n")
    source = change(source, "                driver.pay_prompt_jobs(deferred)\n",
                    "                if online is None:\n"
                    "                    driver.pay_prompt_jobs(deferred)\n"
                    "                else:\n"
                    "                    online.pay_prefill(driver, deferred)\n")
    source = change(source, "        initial, initial_prefill_q, initial_prefill_profile, _ = fill(wave=0)\n",
                    "        initial, initial_prefill_q, initial_prefill_profile, _ = fill(\n"
                    "            wave=0, defer_last_check=defer_last_prompt_check and online_hooks.static_audit_active())\n")
    return source


def run(args):
    name = "tools.mixedq_scheduler32"
    entry = importlib.util.find_spec(name)
    if entry is None or not entry.origin:
        raise ValueError("the archived Mixed-Q scheduler checkout is missing")
    original = Path(entry.origin).read_text()
    patched = patched_scheduler(original)
    if args.check:
        compile(patched, entry.origin, "exec")
        print(json.dumps({"scheduler_sha256": sha256(original.encode()).hexdigest(),
                          "online_scheduler_sha256": sha256(patched.encode()).hexdigest()}))
        return
    import torch

    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != (
            args.gpu_uuid.lower().removeprefix("gpu-")):
        raise ValueError("CUDA visibility differs from the selected physical GPU")
    if args.output.exists():
        raise ValueError("select a fresh output directory")
    for path in args.trace:
        if not path.is_file():
            raise ValueError(f"trace file is missing: {path}")
    manifest = json.loads(args.manifest.read_bytes())
    online_llada.configure(args.model, args.manifest, manifest["samples"], args.trace, args.output,
                           args.gpu_uuid, args.policy, args.active_watermark)
    module = importlib.util.module_from_spec(entry)
    module.online_hooks = online_llada
    sys.modules[name] = module
    exec(compile(patched, entry.origin, "exec"), module.__dict__)
    checkpoint = args.checkpoint.resolve()
    # The TP1 historical retest uses the same zero-headroom policy for both
    # LLaDA 2.0 and LLaDA 2.1.  The archived HTML run recorded 10% for
    # LLaDA 2.1 SLO, which is intentionally not carried into the new sweep.
    os.environ.update(BDLM_ABLATION_2B_GATE="0", BDLM_ABLATION_HEADROOM_PERCENT="0")
    sys.argv = ["llada-online", "--batch", "256", "--manifest", str(args.manifest), "--checkpoint", str(checkpoint),
                "--sglang-checkout", str(args.checkout), "--gpu", args.gpu_uuid, "--output", str(args.output),
                "--price-library", str(args.price_library), "--quote-extension", str(args.quote_extension)]
    if args.model == "llada20":
        sys.argv.extend(["--llada-profile", "llada20", "--tpf-inputs", str(args.llada20_tpf)])
    runpy.run_module("release.quality_recovery_20261211.llada", run_name="__main__")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("llada20", "llada21"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--trace", type=Path, nargs="+")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--checkout", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--gpu-uuid")
    p.add_argument("--price-library", type=Path)
    p.add_argument("--quote-extension", type=Path)
    p.add_argument("--llada20-tpf", type=Path)
    p.add_argument("--policy", choices=("fifo", "tpot-priority", "slo-pd", "slo-pd-burst", "slo-pd-cohort", "slo-pd-cohort-drain", "slo-pd-cost", "slo-pd-backlog", "slo-pd-relief", "slo-pd-occupancy6", "slo-pd-occupancy7", "slo-pd-slot-cohort", "slo-pd-first-block"), default="fifo")
    p.add_argument("--active-watermark", type=int)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not args.check and (not all((args.model, args.manifest, args.trace, args.checkpoint, args.checkout, args.output,
                                    args.gpu_uuid, args.price_library, args.quote_extension))
                           or (args.model == "llada20" and args.llada20_tpf is None)):
        p.error("online serving requires the registered model, trace, GPU, and runtime inputs")
    run(args)
