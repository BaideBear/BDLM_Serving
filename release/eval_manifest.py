"""Validate the pinned non-GSM manifests before they enter either serving arm."""
from hashlib import sha256
from pathlib import Path

from release.other_scoring.adapters import SCHEMA, validate_manifest
from release.sharegpt_workload import SCHEMA as SHAREGPT_SCHEMA, verified as verify_sharegpt

SERVING_MANIFESTS = (SCHEMA, SHAREGPT_SCHEMA)

PINNED = {
    "humaneval": "4f4ab2c0b81f07a052e48020d7afb9402df89cae337d83786e92ac5a50bb331f",
    "mbpp": "3a5982a2f4308b392eae4336006b3611c296303b9dc026f7335e7ae603a8d621",
    "ifeval": "dfee736950f4e5193ce6b5db3968ef9d2949a92c5179c1b9c935074937c70f11",
}


def checked(path, raw):
    if raw.get("schema") == SHAREGPT_SCHEMA:
        return verify_sharegpt(path, raw)
    if raw.get("schema") != SCHEMA:
        return False
    if sha256(Path(path).read_bytes()).hexdigest() != PINNED.get(raw.get("task")):
        raise ValueError("benchmark manifest is not the registered frozen file")
    validate_manifest(raw)
    return True
