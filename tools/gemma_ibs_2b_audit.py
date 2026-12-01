"""CPU audit of H0 historical C512 IBS and the nonbinding 512 decoder cap."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch


H0 = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
B, OFFER, CAP = 256, 512, 2048
POLICY = "ibs_512"
RUNTIME = "a09d04477361cb2a260dac85ce2195c0bfee9218306b7cfb96d7ddf4f1dba9af"
LIMITS = "842f078e06b5f79b336165b060d1212e947e01182e167379a1d1dbb9f62b5376"
UPSTREAM = "7343a37b2a69337caa452f17b59727dc6665f039"
CONTROLS = {
    "sequence.py": "99c80047d517113579e04fd57443471a759a738dc30b206ba1342e0d4f9b3da2",
    "unmasking.py": "bbc3c3328e5497aa08aed6e04150ab0383f95dc06b4ff570a69adaed4a769746",
}
RECEIPTS = {
    "run.json": "bace4339dc5d141d2a0df52b976e1172ab04782fe24f76c84af3a92f802e4c1a",
    "qualified-logits.json": "b00df48ed0c08df5407b7263d99811975ea425d035b1ce1533939cbc3d99334f",
    "complete-ibs_512.json": "63a6d546aae18bd32566d332237491b648a2fa022110e62e75eaf22fb73ffb6e",
}
SCRIPT = "d6a2bfd18a095ff6f43a1956d04fec06ea8bdcd703b2d97db7fc9bccb82466e8"
CKPT_META = {
    "generation_config.json": "99334f763c3dbe8b161aeaca1c150a05344299fda2d2e4a0e1d342c744461200",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json": "a284d1243b62be31faa9c13e1c28cece940c4abaa7bd9ad87b94f61b40687200",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "chat_template.jinja": "9aeb7eac68ad87bba7567e9d4597ff203e5609f1b427d9e823437d0142cc61bf",
}
SCORER = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def audit_row(row, task, prompt_len, decode, eos, special, vocab):
    index = task["index"]
    need(all(row[k] == task[k] for k in ("index", "seed", "task_id", "dataset"))
         and (row["policy"], row["model"], row["status"]) == (POLICY, "gemma", "success"),
         f"{index}: identity")
    seq = row["output_ids"]
    need(0 < len(seq) <= CAP and all(type(t) is int and 0 <= t < vocab for t in seq),
         f"{index}: token IDs")
    hits = [j for j, token in enumerate(seq) if token in eos]
    stopped = bool(hits)
    need((hits == [len(seq)-1] if stopped else len(seq) == CAP)
         and row["eos"] is stopped and row["truncated"] is (not stopped),
         f"{index}: first EOS or exact cap")
    n = sum(t not in special for t in seq)
    need(n == row["output_tokens"] and decode(seq) == row["output_text"], f"{index}: output")
    blocks = math.ceil(len(seq) / B)
    expected = [["encoder", prompt_len]]
    widths, block, step, ready, written = [], 0, 0, 0, 0
    for tick, s in enumerate(row["trace"]):
        at = f"{index}:{tick}"
        q, accepted, next_ready = (s[k] for k in ("q", "accepted", "ready"))
        unresolved = B - written
        need(block < blocks and s["block"] == block and s["step"] == step
             and s["cross"] == 0 and s["visible_end"] == (block+1)*B,
             f"{at}: actual ordered canvas")
        need(type(q) is int and 0 < q == B-ready <= B < OFFER, f"{at}: actual suffix Q")
        need(type(accepted) is int and (1 <= accepted <= unresolved if unresolved else accepted == 0)
             and type(next_ready) is int and ready <= next_ready <= written
             and (next_ready == B) == (unresolved == 0), f"{at}: pre-step frontier/retire")
        widths.append(q)
        expected.append(["decoder", q])
        ready, written, step = next_ready, written + accepted, step+1
        if ready == B:
            block, step, ready, written = block+1, 0, 0, 0
            if block < blocks:
                expected.append(["encoder", B])
    need(block == blocks and row["events"] == expected, f"{index}: physical forward sequence")
    f = len(expected)-1
    dq, eq = sum(widths), (blocks-1)*B
    gq = dq+eq
    need(row["generation_forwards"] == f
         and row["generation_query_rows"] == row["generation_physical_padded_rows"] == gq
         and row["max_decoder_q"] == max(widths) == row["max_q"]
         and row["tpf"] == n/f and row["token_efficiency"] == n/gq, f"{index}: billing")
    return dict(N=n, F=f, decoder_F=len(widths), decoder_Q=dq, generation_Q=gq, eos=stopped,
                length_cap=not stopped, encoder_F=blocks-1, encoder_Q=eq, prefill_Q=prompt_len,
                min_decoder_Q=min(widths), max_decoder_Q=max(widths),
                width_256=widths.count(B), width_512=widths.count(OFFER),
                width_over_512=sum(q > OFFER for q in widths))


def proof_probe(ibs, controls, limited_rows):
    """Exercise pinned branches on artificial admissions; not a model run."""
    import numpy as np

    rng = np.random.default_rng(512)
    count = 0
    with patch.object(ibs, "CHUNKS", (*ibs.CHUNKS, OFFER)):
        for batch in (1, 2, 7, 31, B):
            plain, capped = [ibs.controller(controls, "ibs", OFFER, 0, None)[0] for _ in range(2)]
            prior = np.zeros(B, dtype=np.uint8)
            dirty = np.zeros(B, dtype=bool)
            while capped.cached_prefix_len < B:
                projected = []
                for ctl in (plain, capped):
                    buf = np.empty(B, dtype=np.int64)
                    n, _ = ctl.fill_processing_buffers(buf, 0, prior, chunk_size_override=OFFER)
                    projected.append(buf[:n])
                cols = projected[0]
                need(np.array_equal(cols, np.arange(B)[plain.cached_prefix_len:])
                     and np.array_equal(cols, projected[1]), "probe: not full suffix")
                paid = limited_rows(projected[1], prior, dirty, OFFER)
                need(np.array_equal(cols, paid), "probe: limiter transformed plan")
                dirty[paid] = False
                capped_prior = prior.copy()
                capped_prior[dirty] = 0
                need(not dirty.any() and np.array_equal(prior, capped_prior), "probe: debt unpaid")
                new = prior.copy()
                masks = cols[prior[cols] == 0]
                new[rng.choice(masks, min(batch, len(masks)), replace=False)] = 1
                for ctl, frontier_prior in zip((plain, capped), (prior, capped_prior)):
                    ctl.update_from_mask(frontier_prior, mark_ready_if_all_left_non_mask=True,
                                         dllm_mask_cur=new)
                dirty = new != prior
                need(plain.cached_prefix_len == capped.cached_prefix_len
                     and not dirty[:capped.cached_prefix_len].any(), "probe: early frontier")
                prior = new
                count += 1
    return count


def summarize(rows):
    total = {k: sum(r[k] for r in rows) for k in (
        "correct", "N", "F", "decoder_F", "decoder_Q", "generation_Q", "encoder_F", "encoder_Q",
        "prefill_Q", "eos", "length_cap", "width_256", "width_512", "width_over_512")}
    return dict(total, requests=len(rows), macro_tpf=mean(r["N"]/r["F"] for r in rows),
                pooled_decoder_te=total["N"]/total["decoder_Q"],
                pooled_generation_te=total["N"]/total["generation_Q"],
                min_decoder_Q=min(r["min_decoder_Q"] for r in rows),
                max_decoder_Q=max(r["max_decoder_Q"] for r in rows))


def audit(args):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only audit")
    import transformers
    from importlib.metadata import version
    from transformers import AutoProcessor
    from bdlm_serving.evaluation import frozen90, scoring
    from bdlm_serving.evaluation.frozen import ROOT, sha
    from bdlm_serving.runtime import diffusiongemma_optimus as ibs, optimus_limits

    sources = {}
    for file, digest in ((ibs.__file__, RUNTIME), (optimus_limits.__file__, LIMITS),
                         (scoring.__file__, SCORER), (args.run.parent / "gemma_ibs512_frozen90.py", SCRIPT)):
        sources[Path(file).name] = sha(Path(file))
        need(sources[Path(file).name] == digest, f"source: {file}")
    need(ibs.COMMIT == UPSTREAM and (ibs.B, ibs.CAP) == (B, CAP), "candidate runtime")
    controls, _, hashes = ibs.load_controls()
    need(hashes == CONTROLS, "upstream source bytes")
    for filename, digest in RECEIPTS.items():
        need(sha(args.run / filename) == digest, f"historical receipt: {filename}")
    for filename, digest in CKPT_META.items():
        need(sha(args.checkpoint / filename) == digest, f"checkpoint metadata: {filename}")
    read = lambda path: json.loads(path.read_bytes())
    meta = read(args.run / "run.json")
    settings = dict(model="gemma", policies=[POLICY], seed_offset=0, suite="frozen90",
                    gpu="NVIDIA H800 PCIe", gpu_uuid=H0, host="amax", chunk=OFFER, canvas=B,
                    block=B, cap=CAP, batch_size=1, hard_q_cap=False, extended_window_enabled=False,
                    acceptance="optimus_dynamic_sparse_argmax_0.9", upstream=UPSTREAM, hashes=CONTROLS,
                    revision="cd40195554d3cfcb56f34b9adfb66efc790ed5b6", attention="sdpa",
                    experts="grouped_mm", dtype="bfloat16", qualification_excluded=True,
                    source_sha256=RUNTIME, script_sha256=SCRIPT, samples_sha256=sha(args.samples),
                    transformers="5.12.0", torch="2.9.0+cu128")
    need(all(meta[k] == v for k, v in settings.items()) and not meta["hard_q_cap"]
         and transformers.__version__ == settings["transformers"]
         and version("math_verify") == "0.8.0", "historical registration/environment")
    tasks = frozen90.load_tasks(args.samples)
    need(read(args.run / f"complete-{POLICY}.json") == dict(policy=POLICY, requests=len(tasks)),
         "completion")
    qual = read(args.run / "qualified-logits.json")
    need((qual["index"], qual["chunk"], qual["first_step_logits"]) == (0, OFFER, "bit_identical"),
         "historical qualification")
    probe_steps = proof_probe(ibs, controls, optimus_limits.limited_rows)
    tok_proc = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    gen_cfg = read(args.checkpoint / "generation_config.json")
    eos = set(gen_cfg["eos_token_id"])
    special = set(tok_proc.tokenizer.all_special_ids) | eos | {gen_cfg["pad_token_id"]}
    vocab = read(args.checkpoint / "config.json")["text_config"]["vocab_size"]
    paths = [args.run / f"{t['index']:02d}-{POLICY}.json" for t in tasks]
    need(set(paths) == set(args.run.glob(f"[0-9][0-9]-{POLICY}.json")), "raw row coverage")
    ledger, widths = [], Counter()
    for task, path in zip(tasks, paths, strict=True):
        raw = path.read_bytes()
        row = json.loads(raw)
        ids = tok_proc.apply_chat_template([{"role": "user", "content": task["prompt"]}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt")["input_ids"]
        bill = audit_row(row, task, ids.shape[1],
                         lambda seq: tok_proc.tokenizer.decode(seq, skip_special_tokens=True),
                         eos, special, vocab)
        widths.update(s["q"] for s in row["trace"])
        ledger.append(dict(bill, index=task["index"], sha256=hashlib.sha256(raw).hexdigest(),
                           correct=int(scoring.score(row["output_text"], task)["correct"])))
    return dict(schema="gemma-ibs-512-nonbinding-cap-audit-v1", newly_measured=False,
                historical_run=str(args.run), historical_registration=meta, historical_receipts=RECEIPTS,
                launcher_log_sha256=sha(Path(f"{args.run}.launch.log")),
                source_sha256=sources, checkpoint_metadata_sha256=CKPT_META,
                checkpoint_manifest_sha256=sha(ROOT / "benchmarks/checkpoints/diffusiongemma.json"),
                frozen90_manifest_sha256=sha(frozen90.MANIFEST), scorer_math_verify=version("math_verify"),
                audit_source_sha256=sha(Path(__file__)),
                verified_equivalent_offer=[OFFER], proof_probe_cpu_steps=probe_steps,
                fixed_canvas=B, actual_decoder_width_histogram=dict(sorted(widths.items())),
                cross_canvas_rows=0, eos_token_ids=sorted(eos), special_ids=sorted(special),
                cohorts={label: summarize(rows) for label, rows in
                         (("frozen90", ledger), ("original30", ledger[:30]), ("new60", ledger[30:]))},
                per_request=ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "samples", "checkpoint", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = audit(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps(result["cohorts"], indent=2))
