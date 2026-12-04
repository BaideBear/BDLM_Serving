"""Materialize the frozen LLaDA M2T estimator before continuous decoding."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from bdlm_serving.methods.t2t.mud_response import MUDResponse


class GainTable:
    def __init__(self, path, *, atlas_sha256, block_size, offers):
        with np.load(path, allow_pickle=False) as data:
            gains = data["gains"]
            identity = str(data["atlas_sha256"])
            stored_offers = tuple(data["offers"])
        if (identity != atlas_sha256 or stored_offers != offers
                or gains.dtype != np.float64 or not gains.flags.c_contiguous
                or gains.shape != (block_size+1,)*3+(len(offers),)
                or not np.isfinite(gains).all()):
            raise ValueError("M2T gain table does not match the frozen atlas")
        gains.flags.writeable = False
        self.flat = memoryview(gains.reshape(-1))
        self.width = block_size+1
        self.lanes = {q: lane for lane, q in enumerate(offers)}
        self.stride = len(offers)

    def get(self, m, u, d, offer):
        if not 0 <= m < self.width or min(u, d) < 0 or u+d >= self.width:
            raise ValueError("invalid head-block state")
        key = ((m*self.width+u)*self.width+d)*self.stride+self.lanes[offer]
        value = self.flat[key]
        return value if value >= 0 else None


def build_gain_table(atlas_path, output, *, index_sha256):
    raw = atlas_path.read_bytes()
    atlas = MUDResponse(json.loads(raw), model="llada21", index_sha256=index_sha256)
    width = atlas.B+1
    gains = np.full((width, width, width, len(atlas.offers)), -1., dtype=np.float64)
    for m in range(width):
        for u in range(width):
            for d in range(width-u):
                for lane, q in enumerate(atlas.offers):
                    prediction = atlas.estimate(m, u, d, q)
                    if prediction is not None:
                        gains[m, u, d, lane] = prediction["m2t"]
    np.savez_compressed(output, gains=gains, atlas_sha256=sha256(raw).hexdigest(), offers=atlas.offers)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("atlas", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    build_gain_table(args.atlas, args.out, index_sha256=args.index_sha256)
