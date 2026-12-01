"""Stream a six-case historical S replay; write no answers/logs to A2."""
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch
import transformers
from bdlm_serving.evaluation import frozen90, scoring
from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
from bdlm_serving.runtime.diffusiongemma import observe
from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
from experiments.t2t.serving_slots.gemma_unified_audit import projectors
from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor(t):
    return None if t is None else sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main():
    h0 = sys.argv[1:] == ["same-source-h0"]
    assert h0 or not sys.argv[1:]
    base = Path("/data1/project_data/gx-erqw-20261123")
    old = Path.cwd()/"runner" if h0 else Path("/gs/work/gemma-live-q128-a3-7iDh2EqM")
    gpu = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb" if h0 else "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"
    samples = base/"runtime/t2t-native-1125/prefix90/samples.json" if h0 else Path("/gs/code/samples.json")
    assert sha256((old/"run.py").read_bytes()).hexdigest() == "9244a6d1efbf89e5ad9142bc32435deb568b69592ecc736db44da478255c1a9f"
    assert sha256((old/"live-runtime.sha256").read_bytes()).hexdigest() == "5a1e9c122d5c9b4c850d896b6608554c1ce85e7c729d6686d0a44be4fc19b2b1"
    subprocess.run(["sha256sum", "--quiet", "-c", str(old/"live-runtime.sha256")], check=True)
    assert sha256(samples.read_bytes()).hexdigest() == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
    assert sha256(Path(scoring.__file__).read_bytes()).hexdigest() == "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
    assert torch.__version__ == ("2.9.0+cu128" if h0 else "2.6.0+cu124") and transformers.__version__ == "5.12.0"
    assert Path(open_strict_gemma.__code__.co_filename).resolve().is_relative_to(Path.cwd().resolve())
    impl = inspect.unwrap(SelectedRowSampler.consume)
    assert Path(impl.__code__.co_filename).resolve().is_relative_to(Path.cwd().resolve())
    sys.path.insert(1, str(old))
    spec = importlib.util.spec_from_file_location("old_live", old/"run.py")
    live = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(live)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
    def apps():
        return subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                         "--format=csv,noheader,nounits"], text=True).strip()
    assert not apps()
    torch.zeros(1, device="cuda:0")
    assert apps() == str(os.getpid())
    modelpath = base/"models/diffusiongemma-cd40195" if h0 else "/gs/models/diffusiongemma-cd40195"
    proc = AutoProcessor.from_pretrained(modelpath, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(modelpath, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
            device_map={"": "cuda:0"}).eval()
    tasks = frozen90.load_tasks(samples)
    for i in (16, 24, 25, 29, 41, 86):
        assert apps() == str(os.getpid())
        t = tasks[i]
        data = live.prompt(proc, t).to("cuda:0")
        tape, count = [], 0
        def begin(_, args, kw):
            nonlocal count
            count += 1
            if count <= 3:
                tape.append(dict(input=dict(ids=kw["decoder_input_ids"][0].tolist(),
                                            sc=tensor(kw.get("self_conditioning_logits")))))
        def end(_, args, out):
            if count <= 3:
                tape[-1]["top"] = out.logits[0].argmax(-1).tolist()
        consume = SelectedRowSampler.consume
        def sample(s, rows, logits, **kw):
            if count <= 3:
                tape[-1]["rng_before"] = tensor(s.rng.get_state())
            return consume(s, rows, logits, **kw)
        with ExitStack() as st:
            st.callback(model.register_forward_pre_hook(begin, with_kwargs=True).remove)
            st.callback(model.register_forward_hook(end).remove)
            st.enter_context(patch.object(SelectedRowSampler, "consume", sample))
            x = live.run(model, data, t, torch, observe, projectors, encoder_tape, open_strict_gemma, True)
        assert x["error"] is None and x["projection_widths_verified"] == 85
        score = scoring.score(proc.tokenizer.decode(x["ids"], skip_special_tokens=True), t)
        print(json.dumps(dict(index=i, task_id=t["task_id"], seed=t["seed"], input_sha256=input_digest(data),
                              correct=score["correct"], ids=digest(x["ids"]), steps=digest(x["events"]),
                              first3=tape, gpu=gpu, torch=str(torch.__version__))), flush=True)


if __name__ == "__main__":
    main()
