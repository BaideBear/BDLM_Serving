"""Register reproducible SDAR full-forward timing inputs; does not run the model."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

from tools.mixedq_timedb_profile import emit, fixed_input_pools, read_fixed_inputs


def register(checkpoint, directory):
    from transformers import AutoTokenizer

    config = json.loads((checkpoint / "config.json").read_bytes())
    if config["architectures"] != ["SDARForCausalLM"]:
        raise ValueError("expected SDAR dense checkpoint")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
    if tok.mask_token_id != 151669:
        raise ValueError("incorrect SDAR tokenizer")
    seed, length, count = 20261203, 32, 256
    pools = fixed_input_pools(tok, seed, length, count)
    for pool in pools.values():
        if any(not 0 <= i < config["vocab_size"] for p in pool for i in p["token_ids"]):
            raise ValueError("profiling token outside checkpoint vocabulary")
    directory.mkdir(exist_ok=False, parents=True)
    path = directory / "input_manifest.jsonl"
    with path.open("x") as out:
        for pool in pools.values():
            for p in pool:
                emit(out, p)
    cases = [dict(split=s, target_n=count) for s in pools]
    if read_fixed_inputs(path, cases, length) != pools:
        raise ValueError("TimeDB input manifest does not round-trip")
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != "cca1d4bf7e0305f91bcac4936d2b003d7b2d0bb291b25698967e34f2f66ee2ef":
        raise ValueError("SDAR TimeDB inputs differ from the registered n164 manifest")
    return dict(schema="sdar-timedb-inputs-v1", seed=seed, prompt_length=length, cap=512,
                bos_id=tok.bos_token_id, vocab_size=config["vocab_size"], count_per_split=count,
                sha256=digest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("directory", type=Path)
    print(json.dumps(register(**vars(p.parse_args())), sort_keys=True))
