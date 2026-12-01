import json
from pathlib import Path

from experiments.t2t.serving_slots import fixed90_gate
from tools import gemma_joint_physical_rows as joint


ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "experiments/t2t/serving_slots/controls/gemma-q512-joint"
       / "gemma-q512-joint-frozen90.json")


def test_q512_doc_passes_fixed90_gate():
    doc = json.loads(DOC.read_bytes())
    samples = json.loads(
        (ROOT / "benchmarks/frozen90/manifest.json").read_bytes())["samples"]
    key, groups = fixed90_gate.audited(
        doc, samples,
        {("gemma", 512): (joint.EXECUTOR, joint.SOURCE,
                          joint.CHECKPOINT, joint.SCORER)},
    )
    assert key == ("gemma", 512)
    full = groups["frozen90"]
    assert full["n"] == 90
    assert full["correct"] == 84
    assert full["N"] == 31590
    assert full["F"] == 1343
    assert full["history_Q"] == 425912
    assert full["encoder_F"] == 77
    assert full["peak"] == 512
    assert full["terminals"] == {"eos": 90}
    assert abs(full["macro_TPF"] - 25.595578850923598) < 1e-12
    assert abs(full["token_efficiency"] - 0.07417025113168918) < 1e-15
