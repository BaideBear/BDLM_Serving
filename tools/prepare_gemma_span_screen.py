"""Stage a stock-EOS screen from the hash-pinned six-case harness on n164."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


def prepare(args):
    old, new = args.harness, args.output
    new.mkdir(mode=0o700)
    root = Path(__file__).resolve().parents[1]
    manifest = {name: digest for digest, name in
                (line.split() for line in (old / "SHA256SUMS").read_text().splitlines())}
    for name in ("stock_agreement.py", "paid_eval_parent.py", "scorer_fixture_parent.py",
                 "floor_six.py", "frozen90-manifest.json", "launch.sh", "dispatch.sh", "verify.py"):
        assert sha256((old / name).read_bytes()).hexdigest() == manifest[name]
        shutil.copy(old / name, new / name)
    for path in (root / "bdlm_serving/methods/t2t/native_span.py",
                 root / "tools/gemma_native_span_screen.py"):
        shutil.copy(path, new / path.name)
    launcher = new / "launch.sh"
    launcher.write_text(launcher.read_text().replace('"$here/floor_six.py"', '"$here/gemma_native_span_screen.py"'))
    reg = json.loads((old / "registration.json").read_bytes())
    reg = {k: reg[k] for k in ("cases", "arm_order", "manifest_sha256", "samples_sha256",
                               "model_manifest_sha256", "stock_runtime_sha256", "agreement_sha256", "scorer_sha256")}
    reg.update(id=new.name, board=args.board, q=args.q, floor=.5, gpu_uuid={
        "A1": "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
        "A3": "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c"}[args.board],
        change="On already paid two-vote extra rows, keep only positions <= rightmost newly native admission, else none.",
        arms="stock, observer of capped extra, apply capped extra in alternating order; rerun unrestricted apply last, reset seed for every arm.",
        native_span_sha256=sha256((new/"native_span.py").read_bytes()).hexdigest(),
        gate="Scope: six only. Require same-device stock/observer identity and first-fork proof versus unrestricted, then examine correctness, macro TPF and pooled decoder TE.")
    (new / "registration.json").write_text(json.dumps(reg, indent=2)+"\n")
    sums = [f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(new.iterdir())]
    (new / "SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("harness", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--q", type=int, choices=(32, 64, 128), required=True)
    p.add_argument("--board", choices=("A1", "A3"), required=True)
    prepare(p.parse_args())
