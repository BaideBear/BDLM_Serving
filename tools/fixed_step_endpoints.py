"""Reduce current same-card B endpoints. Does not load a GPU model or export answers."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def summary(rows):
    return {label: dict(cases=len(c), correct=sum(r["correct"] for r in c),
                        N=sum(r["N"] for r in c), F=sum(r["F"] for r in c),
                        decoder_Q=sum(r["decoder_Q"] for r in c),
                        macro_TPF=mean(r["N"]/r["F"] for r in c),
                        pooled_TE=sum(r["N"] for r in c)/sum(r["decoder_Q"] for r in c))
            for label, c in (("all90", rows), ("original30", rows[:30]), ("additional60", rows[30:]))}


def collect_w2(root):
    folders = [root/("gemma-q512-flow-w2-step-h0-" + s + "-v1") for s in ("six","formal84")]
    audit = read(folders[1]/"compact-verified.json")
    rows = {}
    for folder in folders:
        for p in folder.glob("[0-9][0-9]-pair.json"):
            r = read(p)
            i, m = r["index"], r["metrics"]
            assert i not in rows and r["exact"] and all(r["checks"].values())
            assert r["archived_ids"] and r["archived_trace"]
            for arm in ("stock","step"):
                assert digest(folder/f"{i:02d}-{arm}.json") == r["raw_sha"][arm]
            assert m["F"] == m["D"]+m["E"] and m["D"] == m["single"]+m["dual"]
            assert m["D_Q"] == 256*m["single"] + 512*m["dual"]
            assert m["E_Q"] == 256*m["E"] and m["Q"] == m["D_Q"]+m["E_Q"]
            rows[i] = dict(index=i, N=m["N"], F=m["F"], correct=m["correct"], decoder_Q=m["D_Q"],
                           encoder_F=m["E"], dual_F=m["dual"], pair_sha256=digest(p))
    assert sorted(rows) == list(range(90))
    ordered = [rows[i] for i in range(90)]
    cohorts = summary(ordered)
    for k, c in cohorts.items():
        ref = audit["cohorts"]["frozen90" if k=="all90" else k]
        assert ref["n"] == ref["exact"] == c["cases"]
        for ck, rk in (("correct","correct"),("F","F"),("N","N"),("decoder_Q","D_Q")):
            assert c[ck] == ref["per_arm"][rk]
    return dict(gemma_q512=cohorts, per_case=ordered, audit_sha256=digest(folders[1]/"compact-verified.json"),
                endpoint_sha256=audit["wrapper_sha"], successors=audit["cohorts"]["frozen90"]["successors"])


LLADA_Q64_SIX = frozenset((7, 13, 25, 33, 55, 71))
LLADA_Q64_STOCK5 = frozenset((13, 25, 33, 55, 71))
LLADA_Q64_LAYERS = 20


def _same_board(reg):
    return (reg["board"], reg["card"], reg["uuid"], reg["offer"],
            reg["physical_B"], reg["phase1_window_size"], reg["cap"]) == (
        "n164:H4", 4, "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e", 64, 32, 2, 2048)


def _layer_audit(archive_calls):
    """All model layers saw the same per-call physical width, including prefill."""
    layers = archive_calls["layers"]
    calls = [c["physical_rows"] for c in archive_calls["calls"]]
    assert len(layers) == LLADA_Q64_LAYERS and all(layer == calls for layer in layers)
    return len(calls), calls[1:]


def _decode_widths(widths):
    assert widths and all(type(q) is int and q in (32, 64) for q in widths)
    return len(widths), sum(widths), widths.count(32), widths.count(64)


def _score_llada_ids(ids, task, tokenizer=None, score=None):
    if score is not None:
        return bool(score(ids, task))
    assert tokenizer is not None
    from bdlm_serving.evaluation import scoring
    text = tokenizer.decode(ids, skip_special_tokens=True)
    return bool(scoring.score(text, task)["correct"])


def _delivered_n(ids, ignored):
    return sum(token not in ignored for token in ids)


def collect_llada_q64(args, tasks=None, score=None):
    """Combine the frozen LLaDA Q64 step six, comp84 and stock topups (CPU only)."""
    from bdlm_serving.evaluation.frozen90 import load_tasks

    root = args.root
    six_dir = root/"llada-two-block-step-h4-v1"
    comp_dir = root/"llada-two-block-step-h4-comp84-v1"
    stock_dir = root/"llada-two-block-stock6-h4-v1"
    five_dir = root/"llada-q64-stock5-ledger-schema-h4-v1"
    archive_dir = root/"llada-flow-active-w2-h4-v1"
    if tasks is None:
        tasks = load_tasks(args.samples)
    sample_digest = digest(args.samples)
    if score is None:
        from bdlm_serving.evaluation import scoring
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                                  trust_remote_code=True)
        ignored = (set(tokenizer.all_special_ids) | {tokenizer.convert_tokens_to_ids("<|mask|>"),
                                                     tokenizer.eos_token_id})
        scorer_sha = digest(Path(scoring.__file__))
    else:
        tokenizer = ignored = None
        scorer_sha = None

    names = ("llada-two-block-step-h4-v1", "llada-two-block-step-h4-comp84-v1",
             "llada-two-block-stock6-h4-v1", "llada-q64-stock5-ledger-schema-h4-v1")
    registrations = {name: read(root/name/"registration.json") for name in names}
    for name, reg in registrations.items():
        assert reg["id"] == name and _same_board(reg) and reg["samples"] == sample_digest
    assert registrations[names[0]]["indices"] == sorted(LLADA_Q64_SIX)
    assert registrations[names[0]]["archive_index"] == "07-active_w2.json"
    assert registrations[names[1]]["indices"] == sorted(set(range(90))-LLADA_Q64_SIX)
    assert registrations[names[2]]["indices"] == sorted(LLADA_Q64_SIX)
    assert registrations[names[2]]["reuses_step"].endswith("/"+names[0])
    assert registrations[names[3]]["indices"] == sorted(LLADA_Q64_SIX)
    assert registrations[names[3]]["fresh"] == sorted(LLADA_Q64_STOCK5)
    assert registrations[names[3]]["reuses_step"].endswith("/"+names[0])

    comp = read(comp_dir/"complete.json")
    assert comp["finished"] == 84 and comp["indices"] == sorted(set(range(90))-LLADA_Q64_SIX)
    stock_complete = read(five_dir/"complete-stock.json")
    preflight = read(five_dir/"ledger-preflight.json")
    assert stock_complete == {"fresh": sorted(LLADA_Q64_STOCK5), "pairs_matched": 5,
                              "reused_7": preflight["reuse7"]}
    assert sorted(preflight["sources"]) == sorted(map(str, LLADA_Q64_SIX))
    stock7 = read(stock_dir/"stock-07.json")
    assert stock7["index"] == 7 and stock7["pair_equal"] is True
    assert stock7["ids_equal"] is True

    rows = {}
    for i in LLADA_Q64_SIX:
        r = read(six_dir/f"case-{i:02d}.json")
        a = read(archive_dir/f"{i:02d}-active_w2.json")
        assert i not in rows and (r["index"], r["task_id"], r["seed"]) == (
            i, tasks[i]["task_id"], tasks[i]["seed"]) == (a["index"], a["task_id"], a["seed"])
        assert r["ids_equal_archive"] is True and r["widths_equal_archive"] is True
        assert r["layers_ok"] is True and (r.get("gate_ok", True) is True)
        assert r.get("ledger_matches_steps", True) is True
        assert r["prompt_ids"] == a["prompt_ids"] and r["output_ids"] == a["output_ids"]
        calls = r.get("calls", r.get("calls_widths"))
        n_calls, widths = _layer_audit(a)
        assert calls == [call["physical_rows"] for call in a["calls"]] and n_calls == r["F"] + 1
        f, q, single, double = _decode_widths(widths)
        assert (f, q, single, double) == (r["F"], r["Q"], r["single_block_F"],
                                          r["double_block_F"])
        n = r["N"]
        if ignored is not None:
            assert n == _delivered_n(a["output_ids"], ignored)
        correct = _score_llada_ids(a["output_ids"], tasks[i], tokenizer, score)
        rows[i] = dict(index=i, source="step-six", task_id=tasks[i]["task_id"], seed=tasks[i]["seed"],
                       N=n, F=f, decoder_Q=q, correct=correct, prefill_Q=calls[0],
                       decoder_widths=widths, projection_layers=LLADA_Q64_LAYERS,
                       ids_equal_archive=True, layers_equal=True)

    for i in set(range(90)) - LLADA_Q64_SIX:
        r = read(comp_dir/f"case-{i:02d}.json")
        a = read(archive_dir/f"{i:02d}-active_w2.json")
        assert i not in rows and (r["index"], r["task_id"], r["seed"]) == (
            i, tasks[i]["task_id"], tasks[i]["seed"]) == (a["index"], a["task_id"], a["seed"])
        assert r["ids_equal"] is True and r["archive_ids_equal"] is True
        assert r["widths_equal"] is True and r["stock_F"] == r["step_F"]
        n_calls, widths = _layer_audit(a)
        receipt_calls = r["widths"]
        assert receipt_calls == [call["physical_rows"] for call in a["calls"]]
        assert widths == receipt_calls[1:] and n_calls == r["step_F"] + 1
        f, q, single, double = _decode_widths(widths)
        assert (f, q, single, double) == (r["step_F"], r["step_Q"], r["single_block_F"],
                                          r["double_block_F"])
        if ignored is not None:
            assert r["N"] == _delivered_n(a["output_ids"], ignored) == a["N"]
        correct = _score_llada_ids(a["output_ids"], tasks[i], tokenizer, score)
        rows[i] = dict(index=i, source="comp84", task_id=tasks[i]["task_id"], seed=tasks[i]["seed"],
                       N=r["N"], F=f, decoder_Q=q, correct=correct, prefill_Q=a["calls"][0],
                       decoder_widths=widths, projection_layers=LLADA_Q64_LAYERS,
                       ids_equal_archive=True, layers_equal=True)

    for i in LLADA_Q64_STOCK5:
        c = read(five_dir/f"stock-{i:02d}.json")
        raw = read(five_dir/f"stock-{i:02d}.raw.json")
        a = read(archive_dir/f"{i:02d}-active_w2.json")
        assert (raw["index"], raw["task_id"], raw["seed"]) == (
            i, tasks[i]["task_id"], tasks[i]["seed"]) == (a["index"], a["task_id"], a["seed"])
        assert raw["arm"] == "active_w2" and raw["cap"] == 2048 and raw["eos"] is True
        assert raw["remaining_masks"] == 0 and raw["prompt_ids"] == a["prompt_ids"]
        assert raw["output_ids"] == a["output_ids"] and raw["N"] == a["N"]
        if ignored is not None:
            assert raw["N"] == _delivered_n(raw["output_ids"], ignored)
        calls = [call["physical_rows"] for call in raw["calls"]]
        layers = raw["layers"]
        assert len(layers) == LLADA_Q64_LAYERS and all(layer == calls for layer in layers)
        assert calls == [call["physical_rows"] for call in a["calls"]]
        assert c["widths"] == calls
        assert c["index"] == i and c["ids_equal"] is True and c["layers_equal"] is True
        assert c["widths_equal"] is True and c["F"] == len(calls)-1 and c["Q"] == sum(calls[1:])
        f, q, single, double = _decode_widths(calls[1:])
        assert (f, q) == (c["F"], c["Q"]) and single+double == f
        # The stock arm must match the reused step receipt and archived IDs.
        step = rows[i]
        assert (f, q) == (step["F"], step["decoder_Q"]) and raw["output_ids"] == a["output_ids"]

    stock7_widths = stock7["widths"]
    stock7_f, stock7_q, stock7_single, stock7_double = _decode_widths(stock7_widths[1:])
    assert len(stock7_widths) == stock7_f + 1 and stock7_widths[0] in (32, 64)
    step7 = rows[7]
    assert stock7_widths[1:] == step7["decoder_widths"]
    assert (stock7_f, stock7_q, stock7_single, stock7_double) == (
        stock7["stock_F"], stock7["stock_Q"], stock7["stock_single"], stock7["stock_double"])

    assert sorted(rows) == list(range(90))
    ordered = [rows[i] for i in range(90)]
    cohorts = summary(ordered)
    assert cohorts["all90"]["F"] == comp["F"] + sum(rows[i]["F"] for i in LLADA_Q64_SIX)
    assert cohorts["all90"]["decoder_Q"] == comp["Q"] + sum(rows[i]["decoder_Q"] for i in LLADA_Q64_SIX)
    return {
        "llada_q64": cohorts,
        "per_case": ordered,
        "five_raw": {"fresh": sorted(LLADA_Q64_STOCK5), "reused_7": preflight["reuse7"],
                     "sources": preflight["sources"]},
        "evidence": {
            "samples": sample_digest,
            "step": digest(six_dir/"registration.json"),
            "comp84": digest(comp_dir/"registration.json"),
            "stock7": digest(stock_dir/"registration.json"),
            "stock5": digest(five_dir/"registration.json"),
            "complete_stock": digest(five_dir/"complete-stock.json"),
            "scorer": scorer_sha,
        },
    }


def collect(args):
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.evaluation.frozen90 import load_tasks
    root = args.root
    tasks = load_tasks(args.samples)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=True)
    mask_id = tok.convert_tokens_to_ids("<|mask|>")
    ignored = set(tok.all_special_ids) | {mask_id, tok.eos_token_id}
    ll = root/"llada-q32-step-formal-allocation-v1"
    allocation = read(ll/"combined90.json")
    assert allocation["unique_cases"] == allocation["total_cases"] == 90
    gem = root/"gemma-q256-native-one-forward-h0-formal84-v1"
    complete = read(gem/"complete.json")
    assert complete["exact"] == complete["completed"] == 90 and not complete["mismatches"]
    a, b = {}, {}
    drift = Counter()
    for card, shard in allocation["cards"].items():
        for ix in shard["rows"]:
            i = ix["index"]
            r = read(Path(shard["path"])/f"case-{i:02d}.json")
            old = read(args.historical/f"{i:02d}-flow_w1.json")
            assert i not in a and r["index"] == i and r["seed"] == tasks[i]["seed"]
            assert r["task_id"] == tasks[i]["task_id"] == old["task_id"] and r["seed"] == old["seed"]
            ck = r["check"]
            assert ck["ids_equal"] is True and r["step_F"] == r["stock_F"] == ck["F"] == ck["ticks"]
            assert ck["calls"] == ck["F"]+1 and 32*ck["F"] == r["step_Q"] == r["stock_Q"] == ck["Q"]
            ids = r["correct_ids"]
            assert sum(x not in ignored for x in ids) == r["N"]
            correct = scoring.score(tok.decode(ids, skip_special_tokens=True),tasks[i])["correct"]
            same = ids == old["output_ids"]
            drift[card] += not same
            a[i] = dict(index=i, card=card, N=r["N"], F=ck["F"], decoder_Q=ck["Q"],
                        correct=bool(correct), historical_ids_equal=same)
    for r in complete["rows"]:
        i = r["index"]
        assert i not in b and (r["seed"], r["task_id"]) == (tasks[i]["seed"], tasks[i]["task_id"])
        assert r["exact"] and all(r["checks"].values()) and r["ids_sha"]["native"] == r["ids_sha"]["step"]
        native, step = r["arms"]["native"], r["arms"]["step"]
        for key in ("N","F","D","E","D_Q","E_Q","correct"):
            assert native[key] == step[key]
        assert r["physical_steps"] == step["F"] == step["D"]+step["E"]
        assert step["D_Q"] == step["D"]*256
        b[i] = dict(index=i, N=step["N"], F=step["F"], decoder_Q=step["D_Q"],
                    encoder_F=step["E"], correct=step["correct"])
    assert sorted(a) == sorted(b) == list(range(90))
    la, ge = [a[i] for i in range(90)], [b[i] for i in range(90)]
    ls = summary(la)
    prior = read(ll/"combined90.scored.json")["total"]
    assert [ls["all90"][k] for k in ("N","F","decoder_Q","correct")] == [prior[k] for k in ("N","F","Q","correct")]
    return {"gemma_q256":summary(ge), "llada_q32":ls, "llada_hist_id_mismatches_by_board":dict(drift),
            "gemma_gen_encoder_F":sum(r["encoder_F"] for r in ge), "evidence":{
                "gemma_complete":digest(gem/"complete.json"),
                "llada_allocation":digest(ll/"combined90.json"),
                "llada_rescore":digest(ll/"combined90.scored.json"),
                "samples":digest(args.samples), "scorer":digest(Path(scoring.__file__))},
            "per_case":{"llada_q32":la, "gemma_q256":ge}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--w2-only", action="store_true")
    p.add_argument("--llada-q64", action="store_true")
    for key in ("samples","tokenizer","historical"):
        p.add_argument("--"+key, type=Path)
    args = p.parse_args()
    if args.llada_q64:
        if not all([args.samples, args.tokenizer]):
            p.error("--llada-q64 requires --samples and --tokenizer")
    elif not args.w2_only and not all([args.samples, args.tokenizer, args.historical]):
        p.error("the B-sized endpoints require --samples, --tokenizer and --historical")
    if args.llada_q64:
        result = collect_llada_q64(args)
    elif args.w2_only:
        result = collect_w2(args.root)
    else:
        result = collect(args)
    print(json.dumps(result, sort_keys=True, ensure_ascii=True, separators=(",", ":")))
