"""Choose a cap anchor from seam compatibility and sleeve landmarks on the observed cut."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from anchor_cap_repairs import anchored
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def family(cut, caps, multiplier, fractions):
    lengths = multiplier if isinstance(multiplier, dict) else {s: multiplier * cut.edge(s).length() for s, _ in caps}
    mid = shrink_cap(cut, caps, target_lengths=lengths, deadband_mm=0)
    upper = anchored(cut, caps, True, True, span=(None, False), target_lengths=lengths, deadband_mm=0)
    result = {}
    for t in fractions:
        if t in (0, 1):
            result[t] = upper if t else mid
            continue
        q = mid.copy()
        for (n, idx), _ in caps:
            p = q.panels[n]
            delta = upper.edge((n, idx)).start - mid.edge((n, idx)).start
            if not np.allclose(upper.edge((n, idx)).pts, np.asarray(mid.edge((n, idx)).pts) + delta,
                               atol=1e-7, rtol=0):
                raise ValueError("Anchors do not preserve the same cap shape")
            p.vertices[list(p.endpoints[idx])] += t * delta
            for ctrl in p.edges[idx].pts[1:-1]:
                ctrl += t * delta
            p.sync_edges()
        result[t] = q
    return result


def costs(q, caps):
    moving = {}
    guide_errors = []
    for (n, idx), _ in caps:
        p = q.panels[n]
        ends = set(p.endpoints[idx])
        moving[n] = ends
        edges = [e for e, vertices in zip(p.edges, p.endpoints)
                 if e.kind == "line" and ends.isdisjoint(vertices) and e.length() > 1e-6]
        if not edges:
            continue
        edge = max(edges, key=lambda e: e.length())
        d = (edge.end - edge.start) / edge.length()
        axes = np.array([d, [-d[1], d[0]]])
        rest = np.delete(p.vertices, list(ends), axis=0)
        for i in ends:
            guide_errors.extend(np.min(np.abs((rest - p.vertices[i]) @ axes.T), axis=0))
    cap_keys = {frozenset(k) for k in caps}
    residuals = []
    for stitch in q.stitches:
        pair = stitch.a, stitch.b
        if frozenset(pair) in cap_keys:
            continue
        if any(n in moving and not moving[n].isdisjoint(q.panels[n].endpoints[i]) for n, i in pair):
            residuals.append(abs(q.edge(stitch.a).length() - q.edge(stitch.b).length()))
    return {k: float(np.minimum(values, 3).mean()) if values else 0.0
            for k, values in (("guides", guide_errors), ("seams", residuals))}


def restored_guides(observed, caps, middle, direct, fraction):
    """Recover guide alignments hidden by a mixture of centered and fixed-end expansion."""
    if not fraction:
        return direct
    q = direct.copy()
    for (name, idx), _ in caps:
        p = q.panels[name]
        ends = list(p.endpoints[idx])
        mid_xy = middle.panels[name].vertices[ends]
        original = observed.panels[name].vertices[ends]
        rest = np.delete(p.vertices, ends, axis=0)
        shift = np.zeros(2)
        for axis in range(2):
            proposals = []
            for j in range(2):
                implied = mid_xy[j, axis] + fraction * (original[j, axis] - mid_xy[j, axis])
                nearest = rest[np.argmin(np.abs(rest[:, axis] - implied)), axis]
                gap = abs(nearest - implied)
                if gap <= 0.75:
                    delta = nearest - p.vertices[ends[j], axis]
                    proposals.append((gap, abs(delta), delta))
            if proposals:
                shift[axis] = min(proposals)[2]
        p.vertices[ends] += shift
        for pt in p.edges[idx].pts[1:-1]:
            pt += shift
        p.sync_edges()
        if abs(q.edge((name, idx)).length() - direct.edge((name, idx)).length()) > 1e-6:
            raise ValueError("Restoring a guide changed the intended cap length")
    return q


def grade_motion(q, native, ref, initial, stationary, caps, guards):
    xyz = samples(q)
    err = np.linalg.norm(xyz - ref, axis=1)
    length = max(abs(q.edge(s).length() - native.edge(s).length()) for s, _ in caps)
    lost = sum(abs(q.edge(s).length() - q.edge(v).length()) > 3 for s, v in guards)
    moved = int(np.sum(np.linalg.norm(xyz - initial, axis=1)[stationary] > 1))
    return {"mae_mm": float(err.mean()), "max_mm": float(err.max()),
            "cap_error_mm": float(length), "lost": lost, "moved": moved,
            "cad": bool(length <= 3 and not lost and not moved)}


def invert_forward(observed, caps, estimate, fraction, expansion=1.2):
    """Adjust cap translations until repeating the inferred expansion reproduces the observation."""
    def residual(q):
        predicted = family(q, caps, expansion, (fraction,))[fraction]
        return np.array([
            (observed.edge(s).start + observed.edge(s).end - predicted.edge(s).start - predicted.edge(s).end) / 2
            for s, _ in caps
        ])

    q = estimate
    diff = residual(q)
    err = float(np.linalg.norm(diff, axis=1).max())
    history = [err]
    for _ in range(8):
        if err <= 0.75:
            break
        for alpha in (1.0, 0.5, 0.25):
            cand = q.copy()
            for (s, _), delta in zip(caps, diff):
                panel = cand.panels[s[0]]
                ends = list(panel.endpoints[s[1]])
                others = np.delete(panel.vertices, ends, axis=0)
                aligned = np.any(np.abs(panel.vertices[ends, None] - others[None, :]) < 1e-7, axis=(0, 1))
                shift = np.where(aligned, 0, alpha * delta)
                panel.vertices[ends] += shift
                for ctrl in panel.edges[s[1]].pts[1:-1]:
                    ctrl += shift
                panel.sync_edges()
            new_diff = residual(cand)
            new_err = float(np.linalg.norm(new_diff, axis=1).max())
            if new_err < err - 1e-4:
                q, diff, err = cand, new_diff, new_err
                history.append(err)
                break
        else:
            break
    if any(abs(q.edge(s).length() - estimate.edge(s).length()) > 1e-6 for s, _ in caps):
        raise ValueError("Forward inversion changed a cap length")
    return q, history


def recover_native_anchor(observed, caps, reference_operator):
    lengths = {s: reference_operator.edge(s).length() for s, _ in caps}
    forward_lengths = {s: observed.edge(s).length() for s, _ in caps}
    if all(abs(lengths[s] - forward_lengths[s]) < 1e-7 for s in lengths):
        return reference_operator
    opts = family(observed, caps, lengths, (0, .25, .5, .75, 1))
    choices = []
    for t, base in opts.items():
        for restored, q in enumerate((base, restored_guides(observed, caps, opts[0], base, t))):
            choices.append(((round(sum(costs(q, caps).values()), 8), -t, restored), t, q))
    _, fraction, best = min(choices, key=lambda v: v[0])
    return invert_forward(observed, caps, best, fraction, forward_lengths)[0]


def trial(a, gid):
    sid = gid.split("__")[-1]
    src = a.dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    native = load_garmentcode(read(src))
    caps = list(cap_edges(canonical(native)).values())
    if len(caps) != 4:
        raise ValueError("Different sleeve interface")
    keys = {frozenset(pair) for pair in caps}
    guards = [(s.a, s.b) for s in native.stitches if frozenset((s.a, s.b)) not in keys
              and abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    ref = samples(native)
    rows = {}
    for forward, fault in family(native, caps, 1.2, (0, .5, 1)).items():
        stationary = np.linalg.norm(samples(fault) - ref, axis=1) <= 1e-6
        for form, obs in (("native", fault), ("printed", decode(fault)[0])):
            opts = family(obs, caps, 1 / 1.2, (0, .25, .5, .75, 1))
            metrics = {t: costs(q, caps) for t, q in opts.items()}
            methods = {"upper": 1, "midpoint": 0}
            for rule in ("guides", "seams", "joint", "joint_endpoints"):
                allowed = (0, 1) if rule == "joint_endpoints" else tuple(opts)
                def rank(t):
                    c = metrics[t]
                    loss = sum(c.values()) if rule.startswith("joint") else c[rule]
                    return round(loss, 8), -t
                methods[rule] = min(allowed, key=rank)
            truth = {}
            initial = samples(obs)
            for t, q in opts.items():
                truth[str(t)] = grade_motion(q, native, ref, initial, stationary, caps, guards)
            if a.restore:
                restored = {t: restored_guides(obs, caps, opts[0], q, t) for t, q in opts.items()}
                for t, q in restored.items():
                    tag = "restored/" + str(t)
                    c = costs(q, caps)
                    metrics[tag] = c
                    truth[tag] = grade_motion(q, native, ref, initial, stationary, caps, guards)
                candidates = list(opts) + ["restored/" + str(t) for t in opts]
                def choose(k):
                    fraction = float(str(k).split("/")[-1])
                    return round(sum(metrics[k].values()), 8), -fraction, isinstance(k, str)
                methods["augmented"] = min(candidates, key=choose)
                methods["restored_only"] = min(candidates[len(opts):], key=choose)
            cycles = {}
            if a.cycle:
                for base in ("upper", "joint", "augmented"):
                    key = methods[base]
                    t = float(str(key).split("/")[-1])
                    initial_cut = restored[t] if isinstance(key, str) else opts[t]
                    tag = "cycle/" + str(key)
                    if tag not in truth:
                        q, trace = invert_forward(obs, caps, initial_cut, t)
                        truth[tag] = grade_motion(q, native, ref, initial, stationary, caps, guards)
                        cycles[tag] = trace
                    methods[base + "_cycle"] = tag
            rows[f"{form}/{forward}"] = {"selection": methods, "costs": metrics, "truth": truth, "cycles": cycles}
    return {"id": gid, "source": digest(src), "rows": rows}


def run(a):
    roster = read(a.registration)
    ids = sorted(roster["rows" if a.prospective else "cases"], key=lambda g: hashlib.sha256(g.encode()).digest())
    prior = set()
    for f in a.exclude or ():
        record = read(f)
        prior.update(record["cases"] if "cases" in record else record["rows"])
    if a.omit_registered:
        ids = [gid for gid in ids if gid not in prior]
    if a.prospective and (not a.exclude or not ids or set(ids) & prior):
        raise ValueError("Prospective cohort must be disjoint from earlier anchor studies")
    if not a.prospective and (not a.first or ids[:4] != read(a.first / "protocol.json")["ids"]):
        raise ValueError("Exploratory donors differ")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "roster": digest(a.registration),
                "exploratory": [] if a.prospective else ids[:4], "heldout": ids if a.prospective else ids[4:],
                "restore": a.restore, "cycle": a.cycle, "exclude": [digest(f) for f in a.exclude or ()],
                "forward": [0, .5, 1],
                "inverse": [0, .25, .5, .75, 1], "threshold_mm": 3, "tie": "upper"})
    summary = {}
    for idx, gid in enumerate(ids):
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid))
        rec = read(f)
        if rec["id"] != gid:
            raise ValueError("Different saved garment")
        for case, row in rec["rows"].items():
            for method, t in row["selection"].items():
                group = "prospective" if a.prospective else ("first4" if idx < 4 else "heldout8")
                tag = "/".join((group, case.split("/")[0], method))
                v = summary.setdefault(tag, {"cases": 0, "cad": 0, "anchor": 0, "mae_mm_sum": 0.0})
                target = row["truth"][str(t)]
                v["cases"] += 1
                v["cad"] += target["cad"]
                v["anchor"] += float(str(t).split("/")[-1]) == float(case.split("/")[1])
                v["mae_mm_sum"] += target["mae_mm"]
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "registration", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--first", type=Path)
    p.add_argument("--exclude", type=Path, action="append")
    p.add_argument("--prospective", action="store_true")
    p.add_argument("--restore", action="store_true")
    p.add_argument("--cycle", action="store_true")
    p.add_argument("--omit-registered", action="store_true")
    a = p.parse_args()
    if a.cycle and not a.restore or a.omit_registered and not a.prospective:
        p.error("Cycle refinement needs --restore; omitting registered donors needs --prospective")
    run(a)
