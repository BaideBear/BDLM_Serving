"""Wire common standalone-prefill metadata packing into the isolated online replays."""

import argparse
from pathlib import Path


def edit(path, changes):
    source = path.read_text()
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"unexpected {path.name} anchor: {old!r}")
        source = source.replace(old, new)
    if path.suffix == ".py":
        compile(source, str(path), "exec")
    path.write_text(source)


def sdar(stage):
    edit(stage / "run-online-sdar-slo.py", [
        ('    overlap_policies = (overlap_policy, packed_policy)',
         '''    pinned_policy = "slo-pd-overlap-packed-pinned-prefill"
    packed_policies = (packed_policy, pinned_policy)
    overlap_policies = (overlap_policy, *packed_policies)'''),
        ('        if packed_policy in policies:',
         '        if any(name in packed_policies for name in policies):'),
        ('        def measure_prompt_jobs(jobs, **kwargs):',
         '''        prompt_upload = None
        if pinned_policy in policies:
            from prompt_metadata_upload import PromptMetadataUpload
            prompt_upload = PromptMetadataUpload(wrap_driver=False)

        def measure_prompt_jobs(jobs, **kwargs):'''),
        ('''                if overlap is not None:
                    return overlap.pay(pay_prompt_jobs, jobs, **kwargs)
                return pay_prompt_jobs(jobs, **kwargs)''',
         '''                group = prompt_upload.group(jobs) if prompt_upload is not None else nullcontext()
                with group:
                    if overlap is not None:
                        return overlap.pay(pay_prompt_jobs, jobs, **kwargs)
                    return pay_prompt_jobs(jobs, **kwargs)'''),
        ('        overlap_proof = None', '        overlap_proof = prompt_proof = None'),
        ('''            for defer, packed in variants:''',
         '''            variants = tuple((*variant, False) for variant in variants)
            if prompt_upload is not None:
                variants += ((True, True, True),)
            prompt_counts = []
            for defer, packed, pinned in variants:'''),
        ('''                with packed_upload.scope(packed) if packed_upload else nullcontext():
                    verified = fifo.run_fifo(audit_prompts, backend, max_active=len(audit_prompts))''',
         '''                prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
                with prompt_scope, packed_upload.scope(packed) if packed_upload else nullcontext():
                    verified = fifo.run_fifo(audit_prompts, backend, max_active=len(audit_prompts))
                if prompt_upload is not None:
                    tally = prompt_upload.receipt(pinned, {})
                    prompt_counts.append((tally["prompt_batches"], tally["prompt_rows"]))'''),
        ('''            overlap_proof = {"requests": len(audit_prompts), "same_output_and_work": True}''',
         '''            overlap_proof = {"requests": len(audit_prompts), "same_output_and_work": True}
            if prompt_counts:
                if len(set(prompt_counts)) != 1:
                    raise RuntimeError("packed SDAR prompt changed prompt grouping or work")
                prompt_proof = {**overlap_proof, "static_prompt_batches": prompt_counts[0][0],
                                "static_prompt_rows": prompt_counts[0][1]}'''),
        ('            packed = window_policy == packed_policy',
         '            packed = window_policy in packed_policies'),
        ('            with free_pages as appender, upload_scope:',
         '''            pinned = window_policy == pinned_policy
            prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
            with free_pages as appender, upload_scope, prompt_scope:'''),
        ('            if appender is not None:',
         '''            if prompt_upload is not None:
                result = prompt_upload.receipt(pinned, prompt_proof)
                if (result["prompt_batches"] != prefill_accounting["batches"]
                        or result["prompt_rows"] != prefill_accounting["query_rows"]):
                    raise RuntimeError("SDAR prompt upload did not account for all standalone groups")
                answer["pinned_prompt_metadata"] = result
            if appender is not None:'''),
    ])


def llada(stage):
    edit(stage / "online_llada.py", [
        ('from online_window_plan import window_label, window_plan',
         '''from online_window_plan import window_label, window_plan
from prompt_metadata_upload import POLICY as PINNED, PromptMetadataUpload, prove_llada'''),
        ('extra_policies=(OVERLAP,)', 'extra_policies=(OVERLAP, PINNED)'),
        ('''    overlap_proof = None
    if OVERLAP in policies:
        sample_ids = [row["sample_id"] for row in traces[0][1]["requests"][:8]]
        cases = [prompts[indices[sample_id]] for sample_id in sample_ids]
        overlap_proof = prove_overlap(lambda: run_window(
            runner, config, bind, cases, special, cap, policy, request_count=len(cases), **options))''',
         '''    overlap_proof = prompt_proof = prompt_upload = None
    if any(name in policies for name in (OVERLAP, PINNED)):
        sample_ids = [row["sample_id"] for row in traces[0][1]["requests"][:8]]
        cases = [prompts[indices[sample_id]] for sample_id in sample_ids]

        def replay():
            return run_window(runner, config, bind, cases, special, cap, policy, request_count=len(cases), **options)

        if OVERLAP in policies:
            overlap_proof = prove_overlap(replay)
        if PINNED in policies:
            prompt_upload = PromptMetadataUpload(wrap_driver=True)
            prompt_proof = prove_llada(prompt_upload, replay)'''),
        ('        admission_name = "slo-pd-burst" if overlap else window_policy',
         '''        pinned = window_policy == PINNED
        admission_name = "slo-pd-burst" if overlap or pinned else window_policy'''),
        ('            with scope:',
         '''            prompt_scope = prompt_upload.scope(pinned) if prompt_upload else nullcontext()
            with scope, prompt_scope:'''),
        ('            if overlap_proof is not None:',
         '''            if prompt_upload is not None:
                window_settings["pinned_prompt_metadata"] = prompt_upload.receipt(pinned, prompt_proof)
            if overlap_proof is not None:'''),
    ])


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", type=Path)
parser.add_argument("runners", nargs="+", choices=("sdar", "llada"))
args = parser.parse_args()
changes = [
    ("burst|adaptive-occupancy|slot-cohort|overlap-prefill)",
     "burst|adaptive-occupancy|slot-cohort|overlap-prefill|pinned-prefill)"),
]
if "sdar" in args.runners:
    sdar(args.stage)
    changes.append(('overlap-packed) [[ "$model" == sdar ]];',
                    'overlap-packed|overlap-packed-pinned-prefill) [[ "$model" == sdar ]];'))
if "llada" in args.runners:
    llada(args.stage)
edit(args.stage / "run-interleaved.sh", changes)
