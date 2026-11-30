"""Per-question Shapley attribution of Gemma terminal TPF changes."""

from itertools import permutations
from math import fsum, isclose, ulp


def _factors(record):
    bill = record["mother_bill"]
    return record["final_non_special"], bill["decoder_f"], bill["encoder_f"]


def decompose(a: dict, b: dict) -> dict[str, float]:
    """Return the N, decoder-F, and encoder-F contributions to TPF(b) - TPF(a).

    Pass two terminal records for the same question, in baseline-to-target
    order. TPF is final_non_special / (decoder_f + encoder_f). A zero
    denominator in any endpoint or mixed combination raises ValueError.
    """
    start, end = _factors(a), _factors(b)
    keys = ("n_term", "decoder_term", "encoder_term")
    tpf = []
    # Each bit selects the target value for one factor; mask 0 is all baseline.
    for mask in range(1 << len(keys)):
        n, decoder, encoder = (
            end[i] if mask & (1 << i) else start[i] for i in range(len(keys))
        )
        denominator = decoder + encoder
        if denominator == 0:
            decoder_arm = "b" if mask & 2 else "a"
            encoder_arm = "b" if mask & 4 else "a"
            raise ValueError(
                f"Zero TPF denominator: {decoder_arm}.decoder_f ({decoder}) + "
                f"{encoder_arm}.encoder_f ({encoder})"
            )
        tpf.append(n / denominator)

    marginals = [[] for _ in keys]
    for order in permutations(range(len(keys))):
        mask = 0
        for i in order:
            next_mask = mask | (1 << i)
            marginals[i].append(tpf[next_mask] - tpf[mask])
            mask = next_mask

    terms = {key: fsum(steps) / len(steps) for key, steps in zip(keys, marginals)}
    total = fsum(terms.values())
    delta = tpf[-1] - tpf[0]
    # Mixed TPF values can be much larger than the net delta after cancellation.
    if not isclose(total, delta, rel_tol=0.0, abs_tol=8 * ulp(max(map(abs, tpf)))):
        raise ArithmeticError(f"TPF decomposition does not reconcile: {total} != {delta}")
    return terms
