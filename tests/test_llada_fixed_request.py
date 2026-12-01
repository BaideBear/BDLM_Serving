from itertools import product

import pytest
import torch

from experiments.t2t.serving_slots.ordered_p.llada_fixed_request import select_edits


@pytest.mark.parametrize("dtype", (torch.float32,torch.bfloat16))
def test_fallback_owner_matches_stock_then_suppress_across_masks_ties_and_t2t(dtype):
    rows=(1,4,32,36)
    mask=99
    for conf in ([.9,.7,.85,.85],[.85,.85,.5,.5],[.5,.5,.9,.8],[.9]*4):
        confidence=torch.tensor([conf],dtype=dtype)
        mask_pass=(confidence>.85)[0].tolist()
        t2t_pass=(confidence>.5)[0].tolist()
        for old in product((8,mask),repeat=4):
            for draft in ((3,4,5,6),(mask,8,mask,8)):
                expected={}
                for i,(r,t,v) in enumerate(zip(rows,old,draft)):
                    if t != v and (mask_pass[i] if t==mask else t2t_pass[i]):
                        expected[r]=v
                for block in (0,1):
                    group=[i for i,r in enumerate(rows) if r//32==block and old[i]==mask]
                    if block and mask in old[:2]:
                        continue
                    if group and not any(mask_pass[i] for i in group):
                        i=max(group,key=lambda j:float(confidence[0,j]))
                        if draft[i]!=mask:
                            expected[rows[i]]=draft[i]
                assert select_edits(rows,old,torch.tensor([draft]),confidence,mask)==expected
