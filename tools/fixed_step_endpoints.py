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
    for key in ("root","samples","tokenizer","historical"):
        p.add_argument("--"+key, type=Path, required=True)
    print(json.dumps(collect(p.parse_args()), sort_keys=True, ensure_ascii=True, separators=(",", ":")))
