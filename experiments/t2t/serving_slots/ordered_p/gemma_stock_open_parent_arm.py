"""Sealed Q32 grid run.arm, with one yield immediately before each native tick.

Removing that line recovers the archived function byte for byte. Do not change
its imports, tape key order, assertions, prefill, seeding or billing conventions.
"""
from collections import Counter
from contextlib import ExitStack

if __package__:
    from .gemma_stock_open_parent_zero_factor import install, prefix_width
else:  # Flat worker stage.
    from gemma_stock_open_parent_zero_factor import install, prefix_width

EOS = {1, 50, 106}


def arm(model, data, task, q, den, enabled, proc, num=1):
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_joint_verify_eval import digest
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.gemma_verified_eos import VerifiedEOSRequest
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    prompt = data["input_ids"][0].tolist()
    origin = len(prompt)
    enc_expected = [(prompt, list(range(origin)))]
    physical_expected = [("encoder", origin)]
    notes, tops, steps, tape, ids, sealed = [], [], [], [], [], []
    rf, rq = Counter(), Counter()
    debt, age, hit = set(), 0, None
    fused = False
    torch.manual_seed(task["seed"])
    with torch.inference_mode(), ExitStack() as stack:
        physical = stack.enter_context(observe(model))
        project, positions = stack.enter_context(projectors(model))
        enc = stack.enter_context(encoder_tape(model))
        stack.enter_context(model.register_forward_hook(lambda _,a,out: tops.append(out.logits[0].argmax(-1).tolist())))
        req = VerifiedEOSRequest(model, data, seed=task["seed"], q=q, early=True)
        assert req.law == Law(1,8)
        req.law = req.rows.law = Law(num, den)
        install(req, enabled, notes, torch, q, den, num=num)
        while req.status == "ready":
            yield req, notes, steps, positions, tops, enc, physical, project
            tick = len(steps)
            assert tick < 4096
            e = req.step()
            p, = e["parts"]
            route = e["route"]
            ordinal = len(enc_expected)-1
            base = origin+256*ordinal
            pos, top = positions[-1], tops[-1]
            w = len(pos)
            assert len(positions) == len(tops) == tick+1
            assert e["offer"] == q and e["tick"] == tick and 0 < w == e["q"] == e["decoder_Q"] == len(top) <= q
            assert e["positions"] == pos == sorted(set(pos)) == [base+j for j in p["rows"]]
            assert e["ordinal"] == p["ordinal"] == ordinal and e["opened"] is e["promoted"] is None
            assert e["decoder_F"] == 1 and len(project) == 85 and all(v[-1] == w for v in project.values())
            sampled = set(e["sampled_absolute"])
            written = {base+j for key in ("admitted", "revoked", "input_changed") for j in p[key]}
            assert sorted(debt) == e["dirty_before_absolute"] and set(sorted(debt)[:q]) <= set(pos)
            assert sorted(written) == e["written_absolute"] and written <= sampled <= set(pos)
            assert p["age_before"] == age and p["age_after"] == age+bool(sampled)
            age = p["age_after"]
            debt = (debt-set(pos)) | written
            assert sorted(debt) == e["dirty_after_absolute"]
            assert e["encoder_F"] == int(e["encoded"]) and e["encoder_Q"] == 256*e["encoder_F"]
            physical_expected.append(("decoder", w))
            steps.append(e)
            tape.append(digest([{k:v for k,v in e.items() if k!="verified_eos_end"}, top]))
            rf[route] += 1
            rq[route] += w
            if route not in ("verify", "verify_paid", "verify_paid_prefix"):
                assert not sealed and not e["encoded"] and "verified_eos_end" not in e
                continue
            start = len(sealed)
            assert p["phase"] == "verify" and not sampled and not debt
            if route == "verify_paid_prefix":
                assert not start and not fused and w == q
                l, end = e["verify_range"]
                paid = set(p["dirty_before"])
                assert l == 0 < end < q and prefix_width(paid,q) == end and set(p["rows"]) == paid | set(range(end))
                assert notes[-1]["layers"] == 30 and notes[-1]["actual_q"] == q
                fused = True
            else:
                end = min(256,start+q)
                if fused:
                    assert e["verify_range"] == [start,end]
                assert pos == list(range(base+start,base+end)) and w == end-start
            assert [base+i for i in range(start,end)] == pos[:end-start]
            sealed.extend(top[:end-start])
            local = next((j for j,v in enumerate(sealed) if v in EOS), None)
            if local is not None and hit is None and route != "verify_paid_prefix":
                hit = dict(tick=tick, ordinal=ordinal, eos_row=local, chunk_start=start, chunk_end=end,
                           theoretical_F=(256-end)//q, theoretical_Q=256-end)
            cut = local is not None and end < 256 and route != "verify_paid_prefix"
            assert ("verified_eos_end" in e) == cut and (not cut or e["verified_eos_end"] == local+1)
            if cut or end == 256:
                ids.extend(sealed if local is None else sealed[:local+1])
                terminal = local is not None or len(ids) == 2048
                assert e["encoded"] == (not terminal) and (req.status == "done") == terminal
                if e["encoded"]:
                    assert len(sealed) == 256
                    enc_expected.append((sealed, list(range(base,base+256))))
                    physical_expected.append(("encoder",256))
                    age = 0
                sealed = []
                fused = False
        assert req.status == "done" and not debt and not sealed and ids == req.tokens
        assert (ids[-1] in EOS or len(ids) == 2048) and enc == enc_expected and physical == physical_expected
        assert all(len(v) == len(tape) for v in project.values()) and max(e["q"] for e in steps) == q
    decoded = proc.tokenizer.decode(ids, skip_special_tokens=True)
    specials = set(proc.tokenizer.all_special_ids) | EOS
    return dict(output_ids=ids,tape=tape,input_sha256=input_digest(data),hit=hit,encoder_digest=digest(enc),
                decoder_F=len(tape),decoder_Q=sum(rq.values()),encoder_F=len(enc)-1,
                encoder_Q=256*(len(enc)-1),F=len(tape)+len(enc)-1,route_F=dict(rf),route_Q=dict(rq),
                N=sum(t not in specials for t in ids),correct=bool(scoring.score(decoded,task)["correct"])), dict(
                    notes=notes,steps=steps,positions=positions,physical=physical,encoder=enc,
                    n_projection_sites=len(project),physical_argmax=tops)
