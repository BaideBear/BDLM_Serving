"""Pay existing parent writeback before a requested tail OPEN32; no policy search."""
from dataclasses import replace
import json
from unittest.mock import patch

from . import llada_open32_run as stock
from .llada_open32 import B, Request


def check(cond, text):
    if not cond:
        raise RuntimeError(text)


class CleanOpenRequest(Request):
    def _step(self, grant):
        op=self.pending
        if (op is None or op.kind!="tail" or self._open_rejection(op,grant) is not None
                or not self.dirty):
            return super()._step(grant)
        # Pure writeback cannot create a token, finish this parent (it still
        # has masks), change the tail criterion, or expose unprojected keys.
        debt=tuple(sorted(self.dirty))
        check(all(self.head<=r<self.head+B for r in debt) and
              set(debt)<=self.initialized,"Tail has debt outside the live parent")
        rows=debt[:self.q]
        self.pending=None
        prev=self.records[-1]
        signal_f=prev.get("signal_F",op.after_F)
        event=self._call(rows,(),"prepay",head_rows=rows)
        check(not (event["updates"] or event["retired"] or self.done or self.pending)
              and self.dirty==set(debt)-set(rows),"Prepayment changed the request")
        event["signal_F"]=signal_f
        # This is the same admission decision, not a second signal. Which
        # state produced it remains explicit despite advancing the paid clock.
        self.pending=replace(op,parent_version=self.version,after_F=len(self.records))
        check(self._open_rejection(self.pending,grant) is None,"Prepayment invalidated OPEN")
        return event


def run_case(handle,task,prompt,cap,q,law,arm):
    check(arm in ("L","C") and q in (4,8,16) and (law.num,law.den)==(1,8),
          "Only registered fixed-budget L and C are supported")
    # Each GPU lane has one serial runner. Keep the checksum-pinned v5 source
    # unchanged while running its identical RNG, EOS, scoring and fail path.
    with patch.object(stock,"Request",CleanOpenRequest if arm=="C" else Request):
        row=stock.run_case(handle,task,prompt,cap,q,law,"L")
    rows=[e for e in row["trace"] if e["phase"]=="prepay"]
    return dict(row,arm=arm,prepay_F=len(rows),prepay_Q=sum(e["q"] for e in rows))


def same(a,b):
    return json.dumps(a,sort_keys=True,separators=(",",":"))==json.dumps(b,sort_keys=True,separators=(",",":"))


def audit_pair(stock,candidate,q):
    a,c=stock,candidate
    check(a["arm"]=="L" and c["arm"]=="C" and
          all(a[k]==c[k] for k in ("index","seed","dataset","task_id","input_sha256","prefill_Q")),
          "Request identity or control changed")
    first=next((i for i,e in enumerate(c["trace"]) if e["phase"]=="prepay"),len(c["trace"]))
    check(first<=len(a["trace"]) and all(same(x,y) for x,y in zip(
        a["trace"][:first],c["trace"][:first],strict=True)), "Diverged before intervention")
    if first==len(c["trace"]):
        check(a["F"]==c["F"] and a["output_ids"]==c["output_ids"] and a["correct"]==c["correct"],
              "No intervention but different output")
    else:
        check(first<len(a["trace"]) and a["trace"][first].get("open",{}).get("kind")=="tail"
              and a["trace"][first]["dirty_before"]==c["trace"][first]["dirty_before"],
              "First prepayment does not replace the same stock decision")
    outstanding=None
    pF=pQ=0
    for i,e in enumerate(c["trace"]):
        n=e["q"]
        check(n==len(set(e["rows"]))==e["lm_head_q"] and
              e["layer_physical_q"]==e["layer_kv_writes"]==[n]*20 and
              e["F"]==1 and e["F_index"]==i+1 and e["offer"]==q,"Invalid physical bill")
        if e["phase"]=="prepay":
            check(0<n<=q and e["rows"]==e["head_rows"]==e["dirty_paid"]==e["dirty_before"][:q]
                  and not (e["sampled"] or e["updates"] or e["tail_rows"] or e["retired"])
                  and e["dirty_after"]==e["dirty_before"][n:],"Not a pure capped payment")
            if outstanding is None:
                outstanding=e["signal_F"]
                check(i>0 and outstanding==i and c["trace"][i-1]["phase"]=="ordinary"
                      and any(s["event"]=="signal" and s["kind"]=="tail" and s["after_F"]==i
                              and s["parent_start"]==e["head_start"] and 0<4*s["unresolved"]<=s["valid"]
                              for s in c["signals"]), "Prepayment lacks the original tail signal")
            check(outstanding==e["signal_F"],"Multiple signals inside one admission")
            pF+=1
            pQ+=n
        elif e.get("open",{}).get("kind")=="tail":
            check(not e["dirty_before"] and n==B and e["rows"]==e["sampled"]==e["cold"]
                  and e["rows"]==list(range(e["head_start"]+B,e["head_start"]+2*B)),
                  "Invalid or dirty early OPEN")
            outstanding=None
        else:
            check(outstanding is None and n<=(B if e["phase"]=="open32" else q),
                  "Unexpected operation inside admission")
    check(outstanding is None and (pF,pQ)==(c["prepay_F"],c["prepay_Q"]) and
          c["decoder_F"]==c["F"]==len(c["trace"])==pF+c["ordinary_F"]+c["OPEN_F"]
          and c["decoder_Q"]==c["Q"]==sum(e["q"] for e in c["trace"])
          ==pQ+c["ordinary_Q"]+c["OPEN_Q"],"Incomplete or uncharged prepayment")
    return dict(first_intervention_F=first+1 if pF else None,prepay_F=pF,prepay_Q=pQ)
