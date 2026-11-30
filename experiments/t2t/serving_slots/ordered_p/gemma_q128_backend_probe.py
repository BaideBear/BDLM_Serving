"""Same original S code and first physical forward, two independently fixed backends."""
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def isolate_projection(torch, model, data, seed, open_request, fingerprint, gpu):
    import base64
    import zlib

    layer = model.get_submodule("model.encoder.language_model.layers.0.self_attn.q_proj")
    assert type(layer) is torch.nn.Linear and layer.bias is None
    result = dict(gpu=gpu, torch=str(torch.__version__), case=24)

    def intervene(module, args, out):
        x, = args
        w = module.weight
        assert all(t.dtype == torch.bfloat16 for t in (x, w, out))
        ref = torch.nn.functional.linear(x.double(), w.double())
        rounded = ref.bfloat16()
        result.update(x=fingerprint(x), w=fingerprint(w), actual=fingerprint(out),
                      ref64=fingerprint(ref), rounded=fingerprint(rounded),
                      x_shape=list(x.shape), w_shape=list(w.shape), x_stride=list(x.stride()),
                      w_stride=list(w.stride()), n=out.numel())
        # Store just the isolated projection, never the input or the weights.
        result["bf16_bytes_zlib"] = base64.b64encode(zlib.compress(
            out.contiguous().view(torch.uint8).cpu().numpy().tobytes())).decode("ascii")
        result["native_diff_from_reference"] = int((out != rounded).sum())
        result["max_abs_native_minus_rounded"] = float((out.float() - rounded.float()).abs().max())
        result["native_repeats"] = fingerprint(module.forward(x)) == result["actual"]
        old = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            no_reduced = module.forward(x)
            result.update(reduced_allowed=old, no_reduced=fingerprint(no_reduced),
                          no_reduced_changed=int((out != no_reduced).sum()))
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old
        try:
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as prof:
                module.forward(x)
                torch.cuda.synchronize()
            result["profile_cuda"] = sorted({e.name for e in prof.events()
                                             if str(e.device_type).endswith("CUDA")})
        except RuntimeError as exc:
            result["profiler_error"] = str(exc)
        return rounded

    for replace in (False, True):
        torch.manual_seed(seed)
        top = []
        def record(module, args, out):
            top.append(out.logits[0].argmax(-1).tolist())
        with torch.inference_mode(), ExitStack() as stack:
            stack.callback(model.register_forward_hook(record).remove)
            if replace:
                stack.callback(layer.register_forward_hook(intervene).remove)
            h = open_request(model, data, seed=seed, initial_offer=128, max_new_tokens=2048,
                             profile="dense_stop_joint_verified_eos")
            stack.callback(h.close)
            step = h.step(128)
            assert len(top) == 1 and len(top[0]) == step["q"] == 128
            result["fixed_q" if replace else "default"] = dict(top=top[0], pos=step["positions"])
    print(json.dumps(result), flush=True)


def run(h0):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from transformers.integrations import moe
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from bdlm_serving.evaluation import frozen90
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    base = Path("/data1/project_data/gx-erqw-20261123")
    gpu = ("GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb" if h0 else "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5")
    manifest = Path("runner/live-runtime.sha256" if h0 else "/gs/work/gemma-live-q128-a3-7iDh2EqM/live-runtime.sha256")
    assert sha256(manifest.read_bytes()).hexdigest() == "5a1e9c122d5c9b4c850d896b6608554c1ce85e7c729d6686d0a44be4fc19b2b1"
    subprocess.run(["sha256sum", "--quiet", "-c", str(manifest)], check=True)
    def apps():
        return subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-compute-apps=pid",
                                        "--format=csv,noheader,nounits"], text=True).strip()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count()==1 and not apps()
    torch.zeros(1, device="cuda:0")
    assert apps() == str(os.getpid())
    w = base/"models/diffusiongemma-cd40195" if h0 else "/gs/models/diffusiongemma-cd40195"
    proc = AutoProcessor.from_pretrained(w, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(w, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    tasks = frozen90.load_tasks(base/"runtime/t2t-native-1125/prefix90/samples.json" if h0 else Path("/gs/code/samples.json"))
    modules = [(n,m) for n,m in model.named_modules() if n.endswith((".embed_tokens", ".layers.0.input_layernorm",
        ".layers.0.self_attn.q_proj", ".layers.0.self_attn.k_proj", ".layers.0.self_attn.v_proj",
        ".layers.0.self_attn", ".layers.0.mlp", ".layers.0.experts", ".layers.0", ".layers.29"))]
    def fingerprint(t):
        return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    for i in (24, 16, 25, 29, 41, 86):
        t=tasks[i]
        data=proc.apply_chat_template([{"role":"user","content":t["prompt"]}],tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors="pt").to("cuda:0")
        if os.environ.get("GEMMA_QPROJ") == "1":
            assert i == 24
            return isolate_projection(torch, model, data, t["seed"], open_strict_gemma, fingerprint, gpu)
        for label in ("default", "math", "fallback", "both"):
            assert apps() == str(os.getpid())
            torch.manual_seed(t["seed"])
            actual=Counter()
            checkpoints={}
            output={}
            can=moe._can_use_grouped_mm
            def gate(*args, **kw):
                yes=can(*args,**kw) and label not in ("fallback","both")
                actual["native" if yes else "fallback"]+=1
                return yes
            def collect(name):
                def hook(m,args,out):
                    checkpoints[name]=fingerprint(out[0] if isinstance(out,tuple) else out)
                return hook
            def logits(m,args,out):
                output["top"]=out.logits[0].argmax(-1).tolist()
            with torch.inference_mode(), ExitStack() as stack:
                if label in ("math","both"):
                    stack.enter_context(sdpa_kernel(SDPBackend.MATH))
                stack.enter_context(patch.object(moe,"_can_use_grouped_mm",gate))
                if i==24:
                    for n,m in modules:
                        stack.callback(m.register_forward_hook(collect(n)).remove)
                stack.callback(model.register_forward_hook(logits).remove)
                profiler = None
                if i==24 and label in ("default","both"):
                    profiler=stack.enter_context(torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]))
                h=open_strict_gemma(model,data,seed=t["seed"],initial_offer=128,max_new_tokens=2048,
                                    profile="dense_stop_joint_verified_eos")
                stack.callback(h.close)
                step=h.step(128)
            ops={} if profiler is None else {e.key:e.count for e in profiler.key_averages()
                if ("attention" in e.key or "grouped_mm" in e.key) and "::" in e.key}
            assert len(output["top"])==step["q"]==128 and sum(actual.values())>0
            print(json.dumps(dict(index=i,arm=label,gpu=gpu,torch=str(torch.__version__),seed=t["seed"],
                input=input_digest(data),positions=step["positions"],admitted=step["parts"][0]["admitted"],
                top=output["top"],ops=ops,experts_calls=actual,stage=checkpoints)),flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "preflight":
        import gemma_q32_closing_run as formal
        print(json.dumps(formal.preflight("H0")[-1],sort_keys=True))
    elif sys.argv[1] == "run":
        src=Path(__file__).resolve()
        branch=src.parent/"old-a800"
        os.chdir(branch)
        os.environ["PYTHONPATH"]=str(branch)+":"+os.environ["PYTHONPATH"]
        os.execv(sys.executable,[sys.executable,"-Bu",str(branch/src.name),"H0"])
    elif sys.argv[1] in ("A2","H0"):
        run(sys.argv[1]=="H0")
    else:
        raise ValueError("bad lane")
