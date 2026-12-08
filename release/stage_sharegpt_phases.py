"""Install timing hooks into the isolated ShareGPT copies, with a source receipt."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

RUNTIME = "bdlm_serving/runtime/mixedq_request_srt.py"
SHADOW = "llada/release/llada_gsm/tools/mixedq_scheduler32.py"
LLADA_NATIVE = "llada/release/llada_gsm/runner_native.py"
SDAR_NATIVE = "sdar/release/sdar_gsm/runner_native.py"
SDAR_OBSERVER = "sdar/experiments/sdar-serving/native_sdar_sglang.py"
SDAR_MIXED = "sdar/release/sdar_gsm/runner_mixedq.py"


def patch(source, edits, name):
    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError(f"expected one timing anchor in {name}: {old!r}")
        source = source.replace(old, new, 1)
    return source


def mixed_forward(indent, anchor):
    return (indent + anchor, "\n".join(indent + line for line in (
        "from release import sharegpt_phase",
        "if sharegpt_phase.enabled():",
        "    raw_forward = model_forward",
        "    prompt_q = sum(len(job[1]) for job in (jobs if selected is None else prompt_jobs))",
        "    decode_q = 0 if selected is None else sum(len(job[1]) for job in jobs)",
        "    if batch.input_ids.numel() != prompt_q + decode_q:",
        '        raise RuntimeError("Mixed-Q phase rows differ from actual query rows")',
        "    def model_forward(batch):",
        "        return sharegpt_phase.wrap_mixedq(raw_forward, batch, prompt_q, decode_q)",
        anchor,
    )))


EDITS = {
    f"llada-runtime/{RUNTIME}": [mixed_forward("        ", "if timing:\n            outputs, graph_used = timing.call(model_forward, batch)")],
    f"sdar/{RUNTIME}": [mixed_forward("            ", "if timing:\n                outputs, graph_used = timing.call(model_forward, batch)")],
    SHADOW: [
        ("            result = historical_run_window(*args, request_count=request_count, **kwargs)",
         "            from release import sharegpt_phase\n"
         "            if sharegpt_phase.enabled():\n"
         "                sharegpt_phase.begin_mixedq()\n"
         "            result = historical_run_window(*args, request_count=request_count, **kwargs)\n"
         "            if sharegpt_phase.enabled():\n"
         "                result[1]['forward_cuda'] = sharegpt_phase.end_mixedq()\n"
         "                phases = result[1]['forward_cuda']['phases']\n"
         "                if phases['decode']['forwards'] + phases['mixed']['forwards'] != result[1]['decoder_F']:\n"
         "                    raise RuntimeError('LLaDA Mixed-Q decode forward timing count differs from FIFO')"),
    ],
    LLADA_NATIVE: [
        ("        engine = sglang.Engine(**kwargs)",
         "        from release import sharegpt_phase\n"
         "        if sharegpt_phase.enabled():\n"
         "            import os\n"
         "            os.environ['BDLM_SHAREGPT_NATIVE_PHASE_DIR'] = str(output.resolve())\n"
         "        engine_type = sharegpt_phase.llada_engine() if sharegpt_phase.enabled() else sglang.Engine\n"
         "        engine = engine_type(**kwargs)"),
        ("        measurement = generate_phase(",
         "        if sharegpt_phase.enabled():\n"
         "            warm_cuda = sharegpt_phase.finish_native(output, 'warmup')\n"
         "        measurement = generate_phase("),
        ('        write_json(output / "summary.json", summary)',
         "        if sharegpt_phase.enabled():\n"
         "            summary['warmup']['forward_cuda'] = warm_cuda\n"
         "            summary['measurement']['forward_cuda'] = sharegpt_phase.finish_native(output, 'measurement')\n"
         '        write_json(output / "summary.json", summary)'),
    ],
    SDAR_OBSERVER: [
        ("    _install_observers()\n    from sglang.srt.managers.scheduler import run_scheduler_process",
         "    from release import sharegpt_phase\n"
         "    if sharegpt_phase.enabled():\n"
         "        sharegpt_phase.install_native()\n"
         "    _install_observers()\n    from sglang.srt.managers.scheduler import run_scheduler_process"),
    ],
    SDAR_NATIVE: [
        ('    os.environ["SDAR_NATIVE_LEDGER"]',
         "    from release import sharegpt_phase\n"
         "    if sharegpt_phase.enabled():\n"
         "        os.environ['BDLM_SHAREGPT_NATIVE_PHASE_DIR'] = str(output.resolve())\n"
         '    os.environ["SDAR_NATIVE_LEDGER"]'),
        ("        measurement = native.run_fifo(",
         "        if sharegpt_phase.enabled():\n"
         "            warm_cuda = sharegpt_phase.finish_native(output, 'warmup')\n"
         "        measurement = native.run_fifo("),
        ("        summary = combine_phases(warmup, measurement)",
         "        summary = combine_phases(warmup, measurement)\n"
         "        if sharegpt_phase.enabled():\n"
         "            summary['warmup']['forward_cuda'] = warm_cuda\n"
         "            summary['measurement']['forward_cuda'] = sharegpt_phase.finish_native(output, 'measurement')"),
    ],
    SDAR_MIXED: [
        ("        warmup = fifo.run_fifo(",
         "        from release import sharegpt_phase\n"
         "        if sharegpt_phase.enabled():\n"
         "            sharegpt_phase.begin_mixedq()\n"
         "        warmup = fifo.run_fifo("),
        ("        fixed_warmup = backend.fixed_quality_receipt()",
         "        if sharegpt_phase.enabled():\n"
         "            warmup['forward_cuda'] = sharegpt_phase.end_mixedq()\n"
         "            sharegpt_phase.begin_mixedq()\n"
         "        fixed_warmup = backend.fixed_quality_receipt()"),
        ("        if (fixed := backend.fixed_quality_receipt()) is not None:",
         "        if sharegpt_phase.enabled():\n"
         "            measurement['forward_cuda'] = sharegpt_phase.end_mixedq()\n"
         "            phases = measurement['forward_cuda']['phases']\n"
         "            if phases['decode']['forwards'] + phases['mixed']['forwards'] != measurement['decoder_forwards']:\n"
         "                raise RuntimeError('SDAR Mixed-Q decode forward timing count differs from FIFO')\n"
         "        if (fixed := backend.fixed_quality_receipt()) is not None:"),
        ('        outputs = output_rows(',
         "        if 'forward_cuda' in captured['measurement']:\n"
         "            for window in ('warmup', 'measurement'):\n"
         "                summary[window]['forward_cuda'] = captured[window]['forward_cuda']\n"
         '        outputs = output_rows('),
    ],
}


def stage(root, check_only):
    marker = root / "control" / "phase-sources.json"
    if marker.exists():
        raise RuntimeError("timing already staged")
    receipt, changes = {}, {}
    for name, edits in EDITS.items():
        path = root / name
        before = path.read_text(encoding="utf-8")
        after = patch(before, edits, name)
        compile(after, str(path), "exec")
        changes[path] = after
        receipt[name] = {"base": sha256(before.encode()).hexdigest(),
                         "timing": sha256(after.encode()).hexdigest()}
    if not check_only:
        for path, after in changes.items():
            path.write_text(after, encoding="utf-8")
        marker.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    stage(args.root.resolve(), args.check_only)
