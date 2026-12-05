"""Screen stock PyTorch top-one confidence reductions on synthetic BF16 logits."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from bdlm_serving.runtime.mixedq_llada_v1 import _draft_confidence, _MASK_THRESHOLD


def top_confidence(logits):
    scores = logits.float()
    peak, token = scores.max(dim=-1, keepdim=True)
    scores.sub_(peak).exp_()
    return token, scores.sum(dim=-1, keepdim=True).reciprocal()


def wide_confidence(logits):
    token = logits.argmax(dim=-1, keepdim=True)
    return token, torch.softmax(logits, dim=-1, dtype=torch.float32).gather(-1, token)


def event_times(fn, logits, runs):
    for _ in range(5):
        fn(logits)
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(runs)]
    for before, after in pairs:
        before.record()
        fn(logits)
        after.record()
    pairs[-1][1].synchronize()
    return [round(before.elapsed_time(after), 6) for before, after in pairs]


def compare(logits, fn, reference):
    token, conf = fn(logits)
    want_token, want_conf = reference
    return dict(rows=token.numel(), token_diffs=(want_token != token).sum().item(),
                confidence_diffs=(want_conf != conf).sum().item(),
                confidence_max_abs=(want_conf-conf).abs().max().item(),
                threshold_mismatches={threshold: (fn(conf) != fn(want_conf)).sum().item()
                                      for threshold, fn in (
                                          ("mask_gt", lambda p: p > _MASK_THRESHOLD),
                                          ("edit_gt", lambda p: p > .50),
                                          ("spawn_ge", lambda p: p >= .50))})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.checkpoint/"config.json").read_text())
    vocab = config["vocab_size"]
    torch.manual_seed(42)
    alternatives = {"top_confidence": top_confidence, "bf16_argmax_softmax": wide_confidence}
    rows = []
    for n in (16, 32, 64, 128):
        logits = torch.randn((n, vocab), device="cuda", dtype=torch.bfloat16)
        # Include ties and BF16-quantized logits near both sampling cutoffs.
        edge = logits.clone()
        edge[0].fill_(-20.)
        edge[0, [0, vocab-1]] = 0.
        edge_indices = torch.arange(1, n, device="cuda")
        prob = torch.where(edge_indices % 2 == 0, .50, _MASK_THRESHOLD)
        prob += ((edge_indices % 11)-5)*0.001
        edge[1:, 0] = (prob.log()-torch.log1p(-prob)
                       + edge[1:, 1:].float().logsumexp(dim=-1)).to(edge.dtype)
        timing = {}
        for order in (("_draft_confidence", *alternatives), (*reversed(alternatives), "_draft_confidence")):
            for key in order:
                fn = _draft_confidence if key == "_draft_confidence" else alternatives[key]
                timing.setdefault(key, []).extend(event_times(fn, logits, 32))
        reference, edge_reference = _draft_confidence(logits), _draft_confidence(edge)
        rows.append(dict(n=n, ms={k: median(times) for k, times in timing.items()}, samples_ms=timing,
                         ordinary={k: compare(logits, fn, reference) for k, fn in alternatives.items()},
                         edge={k: compare(edge, fn, edge_reference) for k, fn in alternatives.items()}))
    with args.out.open("x") as out:
        json.dump(dict(scope="synthetic operator screening", vocab=vocab, torch=str(torch.__version__),
                       gpu=torch.cuda.get_device_name(), seed=42, cases=rows), out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
