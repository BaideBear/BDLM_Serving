"""Read pinned original nominal Gemma IBS Q512 frozen90 rows.

The IBS tape has no prompt token-ID list: ``prefill_rows`` is the archived
encoder prefill width and ``prompt_ids_sha256`` is ``None``. A real archived
input-ID field, if present, is hashed; nothing is reconstructed. Pins: the exact
published audit, the frozen90 manifest, and each raw row hash stored by the
audit. Bills are recomputed from event widths and matched per row. CPU only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

AUDIT_REL = ("experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/"
             "gemma-ibs-q512-width-audit.json")
MANIFEST_REL = "benchmarks/frozen90/manifest.json"
RUN_REL = Path("runtime/block-history-1127/gemma-ibs512-h800-paired-233825")
AUDIT_SHA256 = "960206baa7bfb556e683b74b325ea0b5e8fcee69c84748e4af2c19d3df3cea69"
MANIFEST_SHA256 = "2e67d12f5045d486d1676a4b9cd35718b0791ad1b2a3c81fdec86a27bd773e62"
POLICY = "ibs_512"
INPUT_FIELDS = ("prompt_ids", "input_ids", "encoder_ids", "prefill_ids")


def _need(condition, message):
    if not condition:
        raise ValueError("gemma IBS Q512 reference: " + message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _read(path, what):
    _need(path.is_file(), "missing %s: %s" % (what, path))
    return path.read_bytes()


def _digest(ids):
    return _sha(json.dumps(list(ids), ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8"))


def _archived_input_ids(raw):
    found = [raw[field] for field in INPUT_FIELDS if raw.get(field) is not None]
    _need(len(found) <= 1, "multiple archived input-ID fields")
    if not found:
        return None
    ids = found[0]
    _need(isinstance(ids, list) and ids and
          all(type(token) is int and token >= 0 for token in ids),
          "invalid archived input IDs")
    return ids


def ibs512_rows(base, project_root):
    """Return ordered 90 archived original-IBS Q512 rows."""
    base = Path(base).resolve(strict=True)
    project_root = Path(project_root).resolve(strict=True)

    data = _read(project_root / AUDIT_REL, "published q512 audit")
    _need(_sha(data) == AUDIT_SHA256, "published q512 audit digest drift")
    audit = json.loads(data)
    data = _read(project_root / MANIFEST_REL, "frozen90 manifest")
    _need(_sha(data) == MANIFEST_SHA256, "frozen90 manifest digest drift")
    manifest = json.loads(data)
    stored_rows, entries = audit["per_request"], manifest["samples"]
    _need(len(stored_rows) == len(entries) == 90, "90-case coverage")
    _need([row["index"] for row in stored_rows]
          == [entry["index"] for entry in entries] == list(range(90)), "row order")
    _need(manifest["samples_sha256"]
          == audit["historical_registration"]["samples_sha256"],
          "frozen90 samples digest drift")
    _need(Path(audit["historical_run"]).parts[-3:] == RUN_REL.parts,
          "historical run path drift")
    run = base / RUN_REL
    _need(run.resolve(strict=True).is_dir(), "historical run missing")
    eos, special = set(audit["eos_token_ids"]), set(audit["special_ids"])

    rows = []
    for index, (stored, entry) in enumerate(zip(stored_rows, entries)):
        data = _read(run / ("%02d-%s.json" % (index, POLICY)), "raw row %d" % index)
        _need(_sha(data) == stored["sha256"], "raw row digest %d" % index)
        raw = json.loads(data)
        _need((raw["index"], raw["task_id"], raw["dataset"], raw["seed"])
              == (entry["index"], entry["task_id"], entry["dataset"], entry["seed"]),
              "row identity %d" % index)
        _need((raw["policy"], raw["model"], raw["status"])
              == (POLICY, "gemma", "success"), "row registration %d" % index)

        events = raw["events"]
        _need(events and events[0][0] == "encoder", "row prefill %d" % index)
        prefill = events[0][1]
        decoder = [q for tag, q in events if tag == "decoder"]
        encoder = [q for tag, q in events if tag == "encoder"]
        _need(len(decoder) + len(encoder) == len(events), "row tags %d" % index)
        bill = {"N": raw["output_tokens"], "F": len(events) - 1,
                "decoder_F": len(decoder), "decoder_Q": sum(decoder),
                "encoder_F": len(encoder) - 1, "encoder_Q": sum(encoder) - prefill,
                "prefill_Q": prefill}
        for field, value in bill.items():
            _need(stored[field] == value, "stored %s mismatch %d" % (field, index))
        _need(stored["eos"] == raw["eos"], "row eos %d" % index)
        _need(type(stored["correct"]) in (int, bool) and stored["correct"] in (0, 1),
              "row grade %d" % index)

        ids = raw["output_ids"]
        _need(isinstance(ids, list) and ids and
              all(type(token) is int and token >= 0 for token in ids),
              "row output ids %d" % index)
        _need(bill["N"] == sum(token not in special for token in ids),
              "row N %d" % index)
        _need((ids[-1] in eos) == raw["eos"], "row terminal %d" % index)

        input_ids = _archived_input_ids(raw)
        if input_ids is None:
            prompt_digest = None
        else:
            _need(len(input_ids) == prefill, "row input length %d" % index)
            prompt_digest = _digest(input_ids)
        rows.append({"index": index, "task_id": entry["task_id"],
                     "dataset": entry["dataset"], "seed": entry["seed"],
                     "prefill_rows": prefill, "prompt_ids_sha256": prompt_digest,
                     "N": bill["N"], "F": bill["F"],
                     "decoder_F": bill["decoder_F"], "decoder_Q": bill["decoder_Q"],
                     "encoder_F": bill["encoder_F"], "encoder_Q": bill["encoder_Q"],
                     "correct": bool(stored["correct"]),
                     "output_ids_sha256": _digest(ids)})
    return rows
