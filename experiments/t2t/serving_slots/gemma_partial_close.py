"""One independent change: spend final closing-drain slack on ordered verify."""


def prefix_width(debt, q=128):
    debt = set(debt)
    if not debt or len(debt) > q or debt <= set(range(q)):
        return 0  # empty, not the final drain, or the stock fully fused path
    width, cost = 0, len(debt)
    while width < q and cost + (width not in debt) <= q:
        cost += width not in debt
        width += 1
    return width


def install(req, enabled, fingerprints, torch):
    from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest
    from experiments.t2t.serving_slots.gemma_fullstop import HeadTick
    from experiments.t2t.serving_slots.gemma_strict_rows import B, RowPlan
    from experiments.t2t.serving_slots.gemma_verified_eos import verified_end

    assert req.early and req.fixed_q == 128 and req.fuse_first_verify
    assert not req.reuse_paid_masks and req.ablation == "00" and req.law.den == 4
    assert req.prefix_order == "right" and req.stop_observer is not None
    assert req.stop_at_single_b_only and req.stop_at_single_2b
    parent = req._apply
    carried = None

    def finish_early(states, start, event):
        head, = states
        end = req.cursor
        if end == B or req.status == "done":
            return event  # The unchanged full-block commit owns this route.
        assert 128 <= end < B and head.sampler.phase == "closing"
        assert req.status == "ready" and req.tail is None and not req.rebuild
        assert not head.rows.dirty and not head.can_sample and not event["encoder_F"]
        assert req.cache.get_seq_length() == req.origin + B * head.ordinal
        assert len(req.tokens) == B * head.ordinal
        seal = head.sampler._sealed
        # No EOS decision at the partial follow-through until 128 rows are verified.
        stop = verified_end(seal, 0, end, req.eos)
        if stop is not None:
            req.tokens.extend(seal[i] for i in range(stop))
            event["verified_eos_end"] = stop
            req.status = "done"
            req.lane = req.bank = req.rows = req.sampler = None
        event["verify_range"] = [start, end]
        return event

    def apply(states, pos, sample, prefix, cold, offer, route):
        nonlocal carried
        head, = states
        s, rows = head.sampler, head.rows
        base = req.origin + B * head.ordinal
        assert offer == 128 and req.tail is None and not req.rebuild
        if carried is not None:
            start = req.cursor
            assert route == "verify" and carried == head.ordinal and start > 0
            assert not sample and not rows.dirty
            assert tuple(pos) == tuple(range(base + start, base + min(B, start + offer)))
            rng = s.rng.get_state().clone()
            event = FixedFamilyRequest._apply(req, states, pos, sample, prefix, cold, offer, route)
            assert torch.equal(rng, s.rng.get_state())
            if start + len(pos) == B:
                carried = None
                event["verify_range"] = [start, B]
                return event
            event = finish_early(states, start, event)
            if req.status == "done":
                carried = None
            return event
        debt = rows.dirty
        k = (prefix_width(debt, offer) if route == "drain" and req.cursor == 0
             and not head.can_sample and s.phase == "sample" and len(rows.initialized) == B
             else 0)
        if not k:
            return parent(states, pos, sample, prefix, cold, offer, route)
        assert not sample and not prefix and not cold and set(pos) == {base+i for i in debt}
        assert req.cache.get_seq_length() == base and len(s.sc) == B
        assert tuple(req.bank.live) == tuple(range(base, base+B))
        local = tuple(sorted(debt | set(range(k))))
        union = tuple(base+i for i in local)
        assert len(union) == offer and not s._sealed and rows._pending is None
        import hashlib

        def digest(t):
            return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

        rng = s.rng.get_state().clone()
        age = s.age
        f = dict(tick=req.tick, ordinal=head.ordinal, epoch=base, age=age,
                 debt=sorted(debt), prior_positions=list(pos), union=list(union), prefix_width=k,
                 ids=digest(s.ids), accepted=digest(s.accepted), rng=digest(rng),
                 sc=digest(torch.stack([s.sc[i] for i in local])))
        if not enabled:
            fingerprints.append(f)
            return parent(states, pos, sample, prefix, cold, offer, route)
        logits = req._project(states, union)
        assert req.bank.visited == set(range(30))
        assert all(set(union) <= req.bank._written[layer] for layer in range(30))
        rp = RowPlan(offer, local, (), (), ())
        rows._pending = rp
        rows.finish(rp)
        assert not rows.dirty and rows.age == age
        s.begin_close()
        s.close_chunk(tuple(range(k)), lambda *_: logits[:, :k])
        assert s.age == age and torch.equal(rng, s.rng.get_state())
        req.cursor = k
        carried = head.ordinal
        req.stop_observer.observe(HeadTick(req.tick, req.ordinal, base, None), phase="absent")
        req.tick += 1
        fingerprints.append(dict(**f, layers=30, actual_q=len(union),
                                 verified_argmax=[s._sealed[i] for i in range(k)]))
        part = dict(ordinal=head.ordinal, phase="verify", rows=list(local), sampled=[], prefix=[],
                    dirty_before=sorted(debt), dirty_after=[], age_before=age, age_after=age,
                    admitted=[], edited=[], revoked=[], input_changed=[])
        return dict(tick=f["tick"], ordinal=head.ordinal, offer=offer, q=len(union),
                    route="verify_paid_prefix", positions=list(union), parts=[part],
                    encoded=False, encoder_F=0, encoder_Q=0, decoder_F=1,
                    decoder_Q=len(union), discarded=[], promoted=None, verify_range=[0, k],
                    fullstop=dict(epoch=base, hit=False, latched=False, in_scope=False, resident=1))

    req._apply = apply
