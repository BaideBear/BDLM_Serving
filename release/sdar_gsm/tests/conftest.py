from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeTokenizer:
    chat_template = "fake-sdar-chat-template"
    all_special_ids = [151645, 151643]
    mask_token_id = 151669
    mask_token = "<|MASK|>"

    def apply_chat_template(self, messages, tokenize=True,
                            add_generation_prompt=True, return_dict=False):
        rendered = "<|user|>" + messages[0]["content"] + "<|assistant|>"
        return self.encode(rendered, add_special_tokens=False) if tokenize else rendered

    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 1000 for char in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(value)) for value in ids)

    def convert_ids_to_tokens(self, value):
        return self.mask_token if value == self.mask_token_id else ""


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


@pytest.fixture
def fake_queue_module(monkeypatch):
    module = types.ModuleType("release.benchmark_queue")
    module.MIN_REQUESTS = {b: b for b in (16, 32, 64, 128, 256)}

    def measurement_count(unique_count, batch):
        return (unique_count + batch - 1) // batch * batch

    module.measurement_count = measurement_count
    monkeypatch.setitem(sys.modules, "release.benchmark_queue", module)
    return module


def write_workload(path: Path, count: int, *, long_prompt: bool = False) -> Path:
    samples = []
    for index in range(count):
        prompt = ("Q" * 40 if long_prompt else "Q" * 8) + f" item {index}"
        samples.append({
            "task_id": f"gsm8k-test-{index:04d}",
            "prompt": prompt,
            "reference": f"#### {index + 1}",
            "seed": 20261207 + index,
        })
    path.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return path
