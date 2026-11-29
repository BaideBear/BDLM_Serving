"""Tail-signal opportunities on the real generate-equivalent full-Q256 S arm."""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import freeze_s as s

B = 256
COMPLETE = "146a0c7b2ceb5b998786c99e9f5ad32168234da6c0258c3657eefe8e8659f72c"
LEDGER = "b95a7a3aec58ac20e2abe98b7ef5f4932e0a643674c6ac9469bc26096a1bdb02"


def measure(arm):
    steps = arm["steps"]
    ord_, accepted, signal, c = 0, set(), None, Counter()
    for j,e in enumerate(steps):
        part, = e["parts"]
        add, rm = set(part["admitted"]),set(part["revoked"])
        s.check(e["tick"]==j and e["ordinal"]==part["ordinal"]==ord_ and
                e["offer"]==e["q"]==e["decoder_Q"]==B and e["decoder_F"]==1 and
                len(set(e["positions"]))==len(e["positions"])==B and e["route"]=="dense_single"
                and list(part["rows"])==list(range(B)) and len(set(part["sampled"]))==B and
                all(0<=k<B for k in add|rm) and not add & accepted and rm<=accepted,
                "Not a measured full native head or bad row lifecycle")
        accepted = (accepted|add)-rm
        hit, encoded = e["fullstop"]["hit"], e["encoded"]
        c.update(decoder_F=1,decoder_Q=B,encoder_F=int(encoded))
        if signal is not None:
            c["decoder_F_after_signal"]+=1
        if hit:
            s.check(e["native_draft"] is not None and e["delivered"] and (encoded or j==len(steps)-1),
                    "Native stopping/encoder mismatch")
            c["blocks"]+=1
            group = "continued" if encoded else "final"
            c[group+"_blocks"]+=1
            if signal is not None:
                c[group+"_blocks_with_mask_gate"]+=1
                c[group+"_remaining_decoder_F"]+=j-signal
                c["lead_"+str(j-signal)]+=1
            ord_, accepted, signal = ord_+1,set(),None
        else:
            s.check(not encoded and not e["delivered"], "Non-hit cannot commit or encode")
            # At a hit the head has already retired. At the last output
            # block no cold full successor can fit under the registered cap.
            if signal is None and ord_+1 < 2048//B and 0 < 4*(B-len(accepted)) <= B:
                signal = j
    m = arm["metrics"]
    s.check(steps[-1]["fullstop"]["hit"] and c["blocks"]==len(arm["hits"]) and
            c["decoder_F"]==m["D"] and c["decoder_Q"]==m["D_Q"] and c["encoder_F"]==m["E"]
            and m["F"]==c["decoder_F"]+c["encoder_F"],"Native trajectory/bill mismatch")
    c.update(cases=1, cases_with_gate=int(any(c[k] for k in ("continued_blocks_with_mask_gate",
                                                              "final_blocks_with_mask_gate"))))
    return c


def report(root):
    complete = s.read(root/"complete.json",COMPLETE)
    file = root/"receipts.ndjson"
    s.check(s.digest(file.read_bytes())==LEDGER and complete["pairs"]==90, "Different H0 archive")
    seen, cohorts = set(), {}
    for item,_ in s.lines(file):
        i = item["index"]
        r = s.read(root/"pairs"/f"{i:02}.json",item["raw_sha"])
        s.check(i not in seen and all(r[k]==item[k] for k in ("index","input_sha","task_id","seed","dataset"))
                and all(r["matches"][k] for k in ("encoder","hits","ids","ledger","sample_trace")),
                "Case did not reproduce actual generate")
        seen.add(i)
        c = measure(r["arms"]["step"])
        for cohort in ("full90","original30" if i<30 else "new60",r["dataset"]):
            cohorts.setdefault(cohort,Counter()).update(c)
    s.check(seen==set(range(90)), "Wrong 90")
    return dict(source_ledger=LEDGER, source_complete=COMPLETE, cohorts=cohorts,
                gate="first nonhit state with 0<U<=64; space for a full successor; live EOS guard not inferred",
                residual_ordinary_Q=0, scope="stock S opportunity, not measured OPEN effect")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    print(json.dumps(report(p.parse_args().archive), sort_keys=True, indent=2))
