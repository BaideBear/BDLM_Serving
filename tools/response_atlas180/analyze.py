"""Build report aggregates and a paired-response kNN backtest."""
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
import json
import sys

import numpy as np


PATHS = ("native", "flow_w2", "uniform")
COHORTS = ("frozen90", "extension90")
LABELS = ["0", "(0,⅛]", "(⅛,¼]", "(¼,⅜]", "(⅜,½]", "(½,⅝]",
          "(⅝,¾]", "(¾,⅞]", "(⅞,1)", "1"]


def band(n, B):
    return 0 if n == 0 else 9 if n == B else (8*n+B-1)//B


def records(data):
    B = data["B"]
    covered = defaultdict(set)
    sizes = Counter()
    density, gates, cells = defaultdict(Counter), defaultdict(Counter), defaultdict(set)
    questions = defaultdict(set)
    for i, path, ds, c, end, rows in data["paths"]:
        for r in rows:
            _, _, h, t, mode, phase, mother, arms = r
            _, M, U, D = h
            bins = tuple(band(x, B) for x in (M, U, D))
            for cc, pp in ((c, path), (c, "all"), ("all", path), ("all", "all")):
                sizes[cc, pp] += 1
                covered[cc, pp].add(i)
                cells[cc, pp].add((mode, *h, tuple(t[1:]) if t else ()))
                for view, (a, b) in zip(("MU", "UD", "MD"), ((0, 1), (1, 2), (0, 2))):
                    key = cc, pp, view, bins[a], bins[b]
                    density[key]["n"] += 1
                    questions["density", key].add(i)
                key = cc, pp, bins[0]
                g = gates[key]
                g["n"] += 1
                g[mode] += 1
                g["actual_open"] += int(mother[4])
                g["actual_joint"] += int(mother[3])
                g["overlap_open"] += int(mother[6] == "overlap")
                g["replacement_open"] += int(mother[6] == "replace")
                if len(arms) == 5:
                    questions["legal", key].add(i)
                    g["m2t_B_legal"] += arms[3][0]
                    g["m2t_2B"] += arms[4][0]
                    g["higher"] += int(arms[4][0]>arms[3][0])
                    g["lower"] += int(arms[4][0]<arms[3][0])
                    g["same"] += int(arms[4][0]==arms[3][0])
    assert sum(sizes[c, "all"] for c in COHORTS) == sizes["all", "all"]
    new_cells = cells["extension90", "all"] - cells["frozen90", "all"]
    assert sum(v["resident"]+v["can_open"] for (a,p,_), v in gates.items() if a==p=="all") == (
        sum(data["totals"][f"{c}/arms"]-4*data["totals"][f"{c}/states"] for c in COHORTS))
    assert all(v["actual_open"]==v["overlap_open"]+v["replacement_open"] for v in gates.values())
    return dict(
        counts=[[*k, n, len(covered[k]), len(cells[k])] for k, n in sorted(sizes.items())],
        density=[[*k,v["n"],len(questions["density",k])] for k,v in sorted(density.items())],
        gates=[[*k, dict(v, legal_questions=len(questions["legal",k]))] for k,v in sorted(gates.items())],
        legal_qs=[[*key,len(set().union(*(v for (kind, bins), v in questions.items()
                                          if kind=="legal" and bins[:2]==key)))]
                  for key in sorted(sizes)],
        new_cells=len(new_cells),
    )


def features(model, path, r, B, grouped):
    _, _, h, t, mode, phase, _, arms = r
    if grouped:
        # Reproduce the old report for the matched holdout comparison.
        route = "native" if model == "llada21" and path == "native" else "request"
        hard = (route, phase, mode)
        m_band = 0 if not h[1] else 1 if 4*h[1]<=B else 2 if 2*h[1]<=B else 3
        v = np.asarray(h + (t[1:] if mode=="resident" else [0,0,0,0]), dtype=float)/B
    else:
        hard, m_band = None, None
        v = np.asarray(h[1:], dtype=float)/B
    y = np.full(5, np.nan)
    f = np.full(5, np.nan)
    assert (len(arms) == 5) == (mode in ("can_open", "resident"))
    for j, (n, df, ef, _, _) in enumerate(arms):
        y[j], f[j] = n, df+ef
    return hard, m_band, v, y, f


def question_prior(qs, targets):
    uniq, inv = np.unique(qs, return_inverse=True)
    if not len(uniq):
        return None
    means = np.vstack([np.bincount(inv, weights=col)/np.bincount(inv)
                       for col in targets.T]).T
    return means.mean(axis=0), len(uniq)


def fit(data, *, grouped=False, reference=None):
    """Hyperparameters fixed before scoring; train frozen90 only, test extension90 only."""
    B = data["B"]
    pools = defaultdict(list)
    test = []
    for i,path,ds,c,_,rows in data["paths"]:
        for r in rows:
            x = features(data["model"], path, r, B, grouped)
            (test if c=="extension90" else pools[x[0]]).append((i, path, r[0], ds, *x))
    fitted = {}
    for hard, points in pools.items():
        qs = np.asarray([x[0] for x in points])
        bands = np.asarray([x[5] for x in points])
        v = np.vstack([x[6] for x in points])
        y = np.vstack([x[7] for x in points])
        f = np.vstack([x[8] for x in points])
        assert np.isfinite(f[:,:4]).all()
        models = {}
        for j in range(5):
            subset = np.isfinite(y[:,j])
            q, b, z = qs[subset], bands[subset], v[subset]
            # 2B reconstructs using B from the *same legal training pairs*.
            vals = np.column_stack([y[subset,3], y[subset,j]-y[subset,3], f[subset,j]])
            if not len(q):
                continue
            assert (q<90).all()
            models[j] = (q, z, vals, question_prior(q, vals),
                         {k: question_prior(q[b==k], vals[b==k]) for k in range(4)})
        fitted[hard] = models

    def predict(model, v, m_band):
        qs, x, y, (wide, _), bands = model
        mid = bands.get(m_band)
        if mid is None:
            parent, parent_q = wide, len(np.unique(qs))
            level = "全池" if not grouped else "L3"
        else:
            avg, parent_q = mid
            al = parent_q/(parent_q+8)
            parent, level = al*avg+(1-al)*wide, "L2"
        # Keep only one nearest witness from each question.
        distances = np.abs(x-v).sum(axis=1)
        eligible = np.flatnonzero(distances<=.5)
        order = eligible[np.argsort(distances[eligible], kind="stable")]
        _, first = np.unique(qs[order], return_index=True)
        take = order[np.sort(first)[:24]]
        if not len(take):
            return parent, wide, 0., 0, parent_q, level, None
        w = np.exp(-distances[take]/.125)
        ess = w.sum()**2/(w@w)
        al = ess/(ess+8)
        out = al*np.average(y[take], axis=0, weights=w)+(1-al)*parent
        scatter = np.quantile(y[take,1], [.1,.9]).tolist() if len(take)>=5 else None
        return out, wide, ess, len(take), parent_q, "近邻" if not grouped else "L1", scatter

    metrics = defaultdict(lambda: defaultdict(list))
    shared = defaultdict(lambda: defaultdict(list))
    supports = defaultdict(Counter)
    points = {}
    cache = {}
    for i,path,step,ds,hard,m_band,v,y,f in test:
        assert i>=90
        slot = []
        for j in range(5):
            if not np.isfinite(y[j]):
                slot.append(None)
                continue
            for group in ("all", ds):
                supports[group,j]["observed"] += 1
            m = fitted.get(hard, {}).get(j)
            if m is None:
                for group in ("all", ds):
                    supports[group,j]["NA"] += 1
                slot.append(None)
                continue
            key = hard, j, tuple(v)
            if key not in cache:
                qs, x, vals, _, _ = m
                match = (x==v).all(axis=1)
                exact = question_prior(qs[match],vals[match])[0] if match.any() else None
                cache[key] = predict(m,v,m_band), exact
            (out, baseline, ess, nearest, parent, level, scatter), exact = cache[key]
            abs_pred, abs_prior = out[0]+out[1], baseline[0]+baseline[1]
            assert abs_pred >= -1e-9 and out[2]>=1-1e-9
            delta = y[j]-y[3]
            errors = [abs(abs_pred-y[j]), abs(abs_prior-y[j]),
                      abs(out[1]-delta), abs(baseline[1]-delta),
                      abs(out[2]-f[j])]
            if exact is not None:
                errors.extend([abs(exact[0]+exact[1]-y[j]), abs(exact[1]-delta)])
            ref = reference[i,path,step][j] if reference is not None else None
            for group in ("all", ds):
                supports[group,j][level] += 1
                supports[group,j]["exact"] += int(exact is not None)
                metrics[group,j][i].append(errors)
                if ref is not None:
                    shared[group,j][i].append((exact is None, errors[0], abs(ref["pred"]-y[j]),
                                               errors[2], abs(ref["delta"]-delta)))
            slot.append(dict(pred=float(abs_pred), delta=float(out[1]),
                             pred_f=float(out[2]), ess=round(ess,2), near=nearest,
                             parent=parent, level=level,
                             scatter=[round(z,2) for z in scatter] if scatter else None))
        points[i,path,step] = slot
    scored = []
    for (group,j), support in sorted(supports.items()):
        cases = metrics[group,j]
        def macro(col, exact=None):
            values=[[v[col] for v in seq if exact is None or (len(v)==7)==exact] for seq in cases.values()]
            means=[float(np.mean(a)) for a in values if a]
            return round(float(np.mean(means)),3) if means else None
        obs = support["observed"]
        assert support["NA"]+sum(support[x] for x in ("L1","L2","L3","近邻","全池"))==obs
        pools_for_arm = [m[j] for m in fitted.values() if j in m]
        training = len(set().union(*(set(m[0]) for m in pools_for_arm)))
        comparisons = {}
        for label, misses_only in (("common", False), ("common_nonexact", True)):
            sequences = [[a[1:] for a in seq if not misses_only or a[0]] for seq in shared[group,j].values()]
            sequences = [seq for seq in sequences if seq]
            means = np.mean([np.mean(seq,axis=0) for seq in sequences],axis=0) if sequences else []
            comparisons[label] = dict(n=sum(map(len,sequences)), questions=len(sequences),
                                      mae=[round(float(x),3) for x in means])
        scored.append(dict(group=group,j=j, questions=len(cases), training_questions=training, **dict(support),
                           mae=[macro(k) for k in range(5)],
                           exact_mae=[macro(k,True) for k in (0,1,5,2,3,6)],
                           nonexact_questions=sum(any(len(v)==5 for v in seq) for seq in cases.values()),
                           nonexact_mae=[macro(k,False) for k in (0,1,2,3,4)], **comparisons))
    return scored, points


def trace_options(data, points):
    B = data["B"]
    native, partial, dual, extra = [], [], [], []
    for i,path,ds,c,end,rows in data["paths"]:
        groups = [list(g) for _,g in groupby(rows,key=lambda x:x[1])]
        for k,g in enumerate(groups):
            after = groups[k+1][:1] if k+1<len(groups) else []
            meta = dict(question=i,path=path,dataset=ds,cohort=c,reason=end)
            U = [r[2][2] for r in g]
            drops = sum(b<a for a,b in zip(U,U[1:]))
            if path=="uniform" and U[0]==B and U[-1]==0 and drops>=2 and all(b<=a for a,b in zip(U,U[1:])):
                option = ((-drops, len(g),i,g[0][0]),meta,g+after)
                partial.append(option)
                if c=="extension90":
                    extra.append(option)
            legal = sum(len(r[7])==5 for r in g)
            both = g+after
            if path=="flow_w2" and legal and any(r[6][6]=="overlap" for r in g) and any(r[6][3] for r in both):
                dual.append(((not bool(after), not (len(g)>=4),-min(6,legal),len(g),i,g[0][0]),meta,both))
            if path=="native" and 6<=len(g)<=12 and g[0][2][0]==B and g[0][2][1]>=B/2:
                native.append(((c!="extension90",not bool(after),abs(len(g)-8),i,g[0][0]),meta,g+after))
    out = []
    for name, options in (("native",native),("dual",dual),("partial",partial),("extension",extra)):
        if name=="extension" and not options:
            continue
        _, meta, rows = min(options, key=lambda a:a[0])
        if name=="extension" and any(x["question"]==meta["question"] and x["path"]==meta["path"] and
                                     x["rows"][0][0]==rows[0][0] for x in out):
            continue
        truncated=len(rows)>22
        rows=rows[:22]
        out.append(dict(name=name,**meta,rows=rows,truncated=truncated, predictions=[points.get((meta["question"],meta["path"],r[0]))
                                                                 for r in rows]))
    assert set(t["name"] for t in out)>={"native","dual","partial"}
    return out


def analyze(data):
    _, reference = fit(data, grouped=True)
    scores, points = fit(data, reference=reference)
    return dict(model=data["model"],B=data["B"], index_sha256=data["index_sha256"],
                totals=data["totals"], scores=scores, traces=trace_options(data,points), **records(data))


if __name__ == "__main__":
    p = Path(sys.argv[1])
    suffix = sys.argv[2] if len(sys.argv)>2 else ""
    report = dict(labels=LABELS, models=[analyze(json.loads((p/(name+suffix+".json")).read_text()))
                                      for name in ("llada21","gemma")])
    print(json.dumps(report, separators=(",",":"), allow_nan=False))
