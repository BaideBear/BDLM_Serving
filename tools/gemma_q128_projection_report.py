"""Validate one first-layer intervention against the original two first-forward traces."""
import base64
import json
from pathlib import Path
import struct
import sys
import zlib
from hashlib import sha256

from gemma_q128_flip_report import require, stream


def report(stage, previous):
    lanes = []
    outputs = []
    layer = "model.encoder.language_model.layers.0.self_attn.q_proj"
    for now, before in (("a2.ndjson", "a2-retry.ndjson"), ("H0/events.ndjson", "H0/events.ndjson")):
        item, = stream(stage/now)
        ref, = (r for r in stream(previous/before) if r["index"] == 24 and r["arm"] == "default")
        require(ref["stage"][layer] == item["actual"] and item["native_repeats"], "wrong projection")
        require(ref["top"] == item["default"]["top"] and
                ref["positions"] == item["default"]["pos"] == item["fixed_q"]["pos"], "wrong decoder step")
        raw = zlib.decompress(base64.b64decode(item.pop("bf16_bytes_zlib"), validate=True))
        require(len(raw) == item["n"]*2 and sha256(raw).hexdigest() == item["actual"], "corrupt output")
        outputs.append([p for p, in struct.iter_unpack("<H", raw)])
        lanes.append(item)
    a, h = lanes
    require(all(a[k] == h[k] for k in ("x", "w", "rounded", "n", "x_shape", "w_shape", "x_stride", "w_stride")),
            "not the same inputs/weights or rounded reference")
    def diff(x, y):
        require(len(x) == len(y), "wrong width")
        return sum(u != v for u, v in zip(x, y))
    def ordered(x):
        return 0x8000 - (x & 0x7fff) if x & 0x8000 else 0x8000 + x
    def fp(x):
        return struct.unpack("<f", struct.pack("<I", x << 16))[0]
    changed = [(x,y) for x,y in zip(*outputs) if x != y]
    return dict(shape={"input": a["x_shape"], "weight": a["w_shape"]},
        n=a["n"], unequal_native=len(changed), same_fp64=a["ref64"] == h["ref64"],
        max_native_abs_diff=max((abs(fp(x)-fp(y)) for x,y in changed), default=0),
        one_bf16_step=sum(abs(ordered(x)-ordered(y)) == 1 for x,y in changed),
        pair_top1_diff={arm: diff(a[arm]["top"], h[arm]["top"]) for arm in ("default","fixed_q")},
        lanes={name: {**{k:r.get(k) for k in ("native_diff_from_reference","reduced_allowed",
                  "no_reduced_changed","profile_cuda","profiler_error")},
                  "within_lane_changed_top1":diff(r["default"]["top"],r["fixed_q"]["top"])}
               for name,r in zip(("A800","H800"),lanes)})


if __name__ == "__main__":
    print(json.dumps(report(*map(Path,sys.argv[1:])), indent=2))
