from fractions import Fraction
from hashlib import sha256

import pytest

from tools.gemma_q128_tpf_gap import decompose, read_sealed, same_ids, summarize


def bill(n, dec, enc):
    return dict(N=n, F=dec+enc, decoder_F=dec, encoder_F=enc, decoder_Q=2*dec)


def test_signed_exact_decomposition():
    a, b = bill(20, 7, 1), bill(12, 3, 1)
    parts = decompose(a, b)
    assert parts == dict(length=Fraction(3,2), decoder=-2, encoder=0, total=Fraction(-1,2))
    assert decompose(b,a) == {k:-v for k,v in parts.items()}
    assert decompose(bill(20,6,2),a) == dict(length=0, decoder=Fraction(5,16),
                                              encoder=Fraction(-5,16), total=0)
    with pytest.raises(ValueError, match="forward bill"):
        decompose(dict(a, F=9), b)


def test_exact_output_not_only_delivery_length(tmp_path):
    c = dict(output_length=3, output_sha256=sha256(b"[5,6,1]").hexdigest())
    assert same_ids(c, {"output_ids":[5,6,1]})
    assert not same_ids(c, {"output_ids":[6,5,1]})
    with pytest.raises(ValueError, match="unequal length"):
        same_ids(dict(c, output_length=2), {"output_ids":[5,6,1]})
    file = tmp_path/"r.json"
    file.write_bytes(b"{}")
    with pytest.raises(ValueError, match="receipt mismatch"):
        read_sealed(file, sha256(b"[]").hexdigest())


def test_macro_mean_counts_all_pairs_and_detects_ties():
    a, b = bill(20,7,1), bill(12,3,1)
    r = summarize([dict(candidate=a,ibs=b,quality="gain"), dict(candidate=b,ibs=b,quality="both_correct")])
    assert r["macro_delta"]["total"] == -.25 and r["gains"] == 1
    assert r["tpf"] == dict(up=0, equal=1, down=1)
    assert r["counts_delta"]["F"] == 4
    assert summarize([]) == {"cases":0}
