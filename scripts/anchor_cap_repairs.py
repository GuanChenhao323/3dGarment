"""Place the shortened sleeve curve using retained coordinate alignments and adjacent stitches."""

import argparse
import json
from pathlib import Path

import numpy as np
from attribute_repair_support import valid_seams
from compare_visible_repairs import pair
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_placement_evidence import alignment, program_twins
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from score_repair_geometry import samples
from sewable.gen.schema import constraints_text, text_to_pattern
from transfer_sleeve_witnesses import cap_edges


def cuff_depth(raw, ref, seen, follow):
    name, index = ref
    if name in seen:
        return 0.0
    panel = raw.panels[name]
    edge = raw.edge(ref)
    chord = edge.end - edge.start
    length = np.linalg.norm(chord)
    if length <= 1e-6:
        return 0.0
    normal = np.array([-chord[1], chord[0]]) / length
    offsets = np.abs((panel.vertices - edge.start) @ normal)
    depth = float(offsets.max())
    if follow and len(panel.edges) == 4:
        incoming = set(panel.endpoints[index])
        distal = [
            (name, j)
            for j, ends in enumerate(panel.endpoints)
            if incoming.isdisjoint(ends) and np.all(depth - offsets[list(ends)] <= 1)
        ]
        if len(distal) == 1:
            next_edges = [
                s.b if s.a == distal[0] else s.a
                for s in raw.stitches
                if distal[0] in (s.a, s.b)
            ]
            if len(next_edges) == 1:
                depth += cuff_depth(raw, next_edges[0], seen | {name}, follow)
    return depth


def sleeve_span_weights(raw, cap, arm_length_mm, cuff, follow=False):
    """Weight cap endpoints across the sleeve span using its distal sewing edge."""
    name, idx = cap
    p = raw.panels[name]
    ends = list(p.endpoints[idx])
    x = p.vertices[ends, 0]
    candidates = []
    for j, edge in enumerate(p.edges):
        if set(p.endpoints[j]) & set(ends):
            continue
        if abs(edge.start[0] - edge.end[0]) <= 1e-6:
            reach = np.abs(x - edge.start[0])
            if (x[0] - edge.start[0]) * (x[1] - edge.start[0]) > 0:
                candidates.append((reach.min(), j, reach))
    if not candidates:
        return None
    _, distal, reach = max(candidates, key=lambda v: v[0])
    upper = int(np.argmax(reach))
    fraction = 1.0
    if arm_length_mm is not None:
        available = arm_length_mm - np.ptp(reach)
        if available <= 0:
            return None
        allowance = 0.0
        if cuff:
            for stitch in raw.stitches:
                if (name, distal) not in (stitch.a, stitch.b):
                    continue
                ref = stitch.b if stitch.a == (name, distal) else stitch.a
                allowance = max(allowance, cuff_depth(raw, ref, {name}, follow))
        fraction = np.clip((reach.min() + allowance) / available, 0, 1)
    weights = np.full(2, 1.0 - fraction)
    weights[upper] = fraction
    return weights


def anchored(raw, caps, axes, neighbors, *, target_lengths=None, span=None, deadband_mm=3):
    mid = shrink_cap(raw, caps, target_lengths=target_lengths, deadband_mm=deadband_mm)
    changed = {}
    offsets = np.zeros((len(caps), 2))
    locked = np.zeros_like(offsets, dtype=bool)
    for i, ((name, idx), _) in enumerate(caps):
        old = raw.panels[name]
        ends = list(old.endpoints[idx])
        delta = old.vertices[ends] - mid.panels[name].vertices[ends]
        if not np.any(delta):
            continue
        changed[name] = (i, idx, set(ends))
        others = np.delete(old.vertices, ends, axis=0)
        for axis in range(2):
            matches = [
                delta[j, axis]
                for j, v in enumerate(ends)
                if np.any(
                    np.isclose(
                        others[:, axis], old.vertices[v, axis], atol=1e-7, rtol=0
                    )
                )
            ]
            if axes and matches and np.ptp(matches) < 1e-6:
                offsets[i, axis] = np.mean(matches)
                locked[i, axis] = True
        if span is not None and not locked[i, 0]:
            weights = sleeve_span_weights(raw, (name, idx), *span)
            if weights is not None:
                offsets[i, 0] = weights @ delta[:, 0]
                locked[i, 0] = True

    def apply(offsets):
        q = mid.copy()
        for name, (i, idx, ends) in changed.items():
            panel = q.panels[name]
            panel.vertices[list(ends)] += offsets[i]
            for pt in panel.edges[idx].pts[1:-1]:
                pt += offsets[i]
            panel.sync_edges()
        return q

    def affected(ref):
        name, idx = ref
        return name in changed and bool(
            changed[name][2].intersection(raw.panels[name].endpoints[idx])
        )

    cap_keys = {pair(*e) for e in caps}
    pairs = [
        (s.a, s.b)
        for s in raw.stitches
        if pair(s.a, s.b) not in cap_keys and (affected(s.a) or affected(s.b))
    ]
    free = ~locked.flatten()
    if not neighbors or not pairs or not np.any(free):
        return apply(offsets)
    lengths = np.array([[raw.edge(e).length() for e in p] for p in pairs])
    # Two relative length changes, expressed on the shorter original sewing line.
    weights = lengths.min(axis=1)[:, None] / np.maximum(lengths, 1e-8) * [1, -1]
    for _ in range(6):
        q = apply(offsets)
        jac = np.zeros((len(pairs), *offsets.shape))
        rhs = np.zeros(len(pairs))
        for row, p in enumerate(pairs):
            for e, w in zip(p, weights[row]):
                edge = q.edge(e)
                rhs[row] -= w * edge.length()
                if affected(e):
                    name, idx = e
                    i, cap_idx, ends = changed[name]
                    if idx == cap_idx:
                        continue  # a rigid translation leaves its length fixed
                    grad = edge.length_grad()
                    for vertex, g in zip(
                        q.panels[name].endpoints[idx], (grad[0], grad[-1])
                    ):
                        if vertex in ends:
                            jac[row, i] += w * g
        A = jac.reshape(len(pairs), -1)[:, free]
        x = offsets.flatten()[free]
        reg = 0.1
        step = np.linalg.lstsq(
            np.vstack((A, reg * np.eye(len(x)))), np.r_[rhs, -reg * x], rcond=None
        )[0]
        if np.max(np.abs(step)) < 1e-4:
            break
        offsets.flat[np.flatnonzero(free)] += np.clip(step, -5.0, 5.0)
    return apply(offsets)


def select_span_candidate(raw, caps, candidates):
    """Keep originally matched non-target stitches inside the 3 mm sewing tolerance."""
    targets = {pair(*cap) for cap in caps}
    matched = [
        (s.a, s.b)
        for s in raw.stitches
        if pair(s.a, s.b) not in targets
        and abs(raw.edge(s.a).length() - raw.edge(s.b).length()) <= 3
    ]

    def losses(pattern):
        return sum(
            abs(pattern.edge(a).length() - pattern.edge(b).length()) > 3
            for a, b in matched
        )

    # The ordering supplies the tie-break and does not use the target graph or mesh.
    return min(candidates, key=losses)


def run(a):
    read = lambda f: json.loads(f.read_text())
    test = read(a.placement / "test.json")["rows"]
    model = read(a.placement / "model.json")
    if set(test) & set(model["ids"]):
        raise ValueError("Overlapping designs")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "registration.json",
        {
            "source": digest(Path(__file__)),
            "test": digest(a.placement / "test.json"),
            "model": digest(a.placement / "model.json"),
            "cohort": digest(a.cohort / "summary.json"),
            "primary": "lock coordinate alignments and retain observed noncap stitch length ratios; six local linear steps with translation penalty 0.1",
        },
    )
    totals = {}
    for gid, y in test.items():
        sid = gid.split("__")[-1]
        file = a.out / (sid + ".json")
        if not file.exists():
            plain, pg, pos, gg, neg = program_twins(
                read(a.cohort / file.name), a.dataset
            )
            measures = {}
            for i, (source, ref, graph) in enumerate(
                ((pos, pos, gg), (neg, plain, pg))
            ):
                geo = canonical(source)
                label = int(
                    ((alignment(geo) - model["center"]) / model["scale"])
                    @ model["weights"]
                    + model["bias"]
                    > 0
                )
                if y[i] != label:
                    raise ValueError("Decision mismatch")
                truth = constraints_text(ref, graph)
                raw, g, _ = text_to_pattern(truth, geometry_text=json.dumps(geo))
                base, _, _ = text_to_pattern(
                    truth, geometry_text=json.dumps(canonical(ref))
                )
                caps = list(cap_edges(geo).values())
                orig, clean = samples(raw), samples(base)
                steady = np.linalg.norm(orig - clean, axis=1) <= 1e-6
                before = valid_seams(raw, g)[0]
                target = {pair(*c) for c in caps} & (valid_seams(base, g)[0] - before)
                for n, ax, nb in (
                    ("mid", False, False),
                    ("axes", True, False),
                    ("neighbors", False, True),
                    ("both", True, True),
                ):
                    q = raw if label else anchored(raw, caps, ax, nb)
                    after = valid_seams(q, g)[0]
                    xyz = samples(q)
                    moves = np.linalg.norm(xyz - orig, axis=1)
                    measures.setdefault(n, []).append(
                        dict(
                            broken=len(target),
                            recovered=len(target & after),
                            lost=len(before - after),
                            untouched=int(np.sum(moves[steady] > 1)),
                            max_move=float(moves.max()),
                            mae=float(np.linalg.norm(xyz - clean, axis=1).mean()),
                        )
                    )
            if a.baseline:
                old = read(a.baseline / file.name)["outcomes"]["placement"]
                for r, ref in zip(measures["mid"], (old["gather"], old["error"])):
                    if (
                        any(r[k] != ref[k] for k in ("lost", "broken", "recovered"))
                        or r["untouched"] != ref["untouched_over_1mm"]
                        or abs(r["mae"] - ref["mae_mm"]) > 1e-7
                    ):
                        raise ValueError("Baseline replay mismatch")
            record_json(file, {"id": gid, "arms": measures})
        for n, (positive, error) in read(file)["arms"].items():
            t = totals.setdefault(
                n,
                dict(
                    designs=0,
                    strict=0,
                    recovered=0,
                    broken=0,
                    lost=0,
                    untouched_harm=0,
                    mean_boundary_error_mm=[],
                ),
            )
            t["designs"] += 1
            for k in ("broken", "recovered"):
                t[k] += error[k]
            t["lost"] += positive["lost"] + error["lost"]
            t["untouched_harm"] += int(
                bool(error["untouched"] or positive["untouched"])
            )
            t["strict"] += int(
                positive["max_move"] <= 1e-6
                and 0 < error["broken"] == error["recovered"]
                and not error["lost"]
                and not error["untouched"]
            )
            t["mean_boundary_error_mm"].append(error["mae"])
    for t in totals.values():
        t["mean_boundary_error_mm"] = float(np.mean(t["mean_boundary_error_mm"]))
    record_json(a.out / "summary.json", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("placement", "cohort", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    run(p.parse_args())
