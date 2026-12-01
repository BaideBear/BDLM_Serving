"""Block-tape adapter: the shared relative codec, no fallback (fail closed)."""
from .block_tape import BlockTape, VERSION

SOURCE = "block_tape"


def load_tape(mask_id):
    return BlockTape(mask_id), VERSION
