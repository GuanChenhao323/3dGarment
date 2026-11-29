"""Look for equal damaged observations from distinct sleeve placements of identical length."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from score_repair_geometry import samples
from select_native_cap_anchor import family, invert_forward, restored_guides
from scipy.optimize import least_squares
from sewable.core.geometry import polygon_self_intersections
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def max_difference(p, q):
    return float(np.linalg.norm(samples(p) - samples(q), axis=1).max())


def replay_difference(p, q):
    errors = []
    for name, panel in p.panels.items():
        other = q.panels[name]
        if panel.endpoints != other.endpoints or panel.placement != other.placement:
            raise ValueError("Changed panel topology or placement")
        for e, f in zip(panel.edges, other.edges, strict=True):
            if e.kind != f.kind:
                raise ValueError("Changed boundary curve type")
            errors.append(np.linalg.norm(np.asarray(e.pts) - np.asarray(f.pts), axis=1).max())
            if e.kind == "arc":
                if (e.large_arc, e.center_side) != (f.large_arc, f.center_side):
                    raise ValueError("Different circular arc")
                errors.append(abs(e.radius - f.radius))
    return float(max(errors))


def refine_preimage(seed, observed, caps, fraction):
    """Match all cap translations while preserving alignments of the supplied inverse candidate."""
    free = []
    for (n, e), _ in caps:
        panel = seed.panels[n]
        ends = list(panel.endpoints[e])
        remainder = np.delete(panel.vertices, ends, axis=0)
        aligned = np.any(np.abs(panel.vertices[ends, None] - remainder[None, :]) <= 1e-7, axis=(0, 1))
        free.extend((n, e, axis) for axis in range(2) if not aligned[axis])
    if not free:
        return seed

    def translate(parameters):
        q = seed.copy()
        for (n, e, axis), shift in zip(free, parameters, strict=True):
            panel = q.panels[n]
            panel.vertices[list(panel.endpoints[e]), axis] += shift
            for ctrl in panel.edges[e].pts[1:-1]:
                ctrl[axis] += shift
            panel.sync_edges()
        return q

    def residual(parameters):
        replay = family(translate(parameters), caps, 1.2, [fraction])[fraction]
        return np.concatenate([replay.edge(s).start - observed.edge(s).start for s, _ in caps])

    fitted = least_squares(residual, np.zeros(len(free)), max_nfev=32,
                           xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return translate(fitted.x)


def infer_preimages(observed, caps):
    inverse = family(observed, caps, 1 / 1.2, (0, 1))
    generated = {}
    for t, direct in inverse.items():
        variants = [direct]
        if t:
            restored = restored_guides(observed, caps, inverse[0], direct, t)
            variants += [restored, invert_forward(observed, caps, restored, t)[0]]

        def error(q):
            return replay_difference(family(q, caps, 1.2, [t])[t], observed)

        best = min(variants, key=error)
        if t and error(best) > 1e-6:
            best = min((best, refine_preimage(best, observed, caps, t)), key=error)
        generated[t] = best
    return generated


def compare(gid, dataset, out):
    sid = gid.split("__")[-1]
    path = dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    source = read(path)
    original = load_garmentcode(source)
    caps = list(cap_edges(canonical(original)).values())
    if len(caps) != 4:
        raise ValueError("Expected four sleeve interfaces")
    names = [s[0] for s, _ in caps]
    keys = {frozenset(k) for k in caps}
    guards = [(s.a, s.b) for s in original.stitches if frozenset((s.a, s.b)) not in keys
              and abs(original.edge(s.a).length() - original.edge(s.b).length()) <= 3]
    rows = {}
    for actual, observed in family(original, caps, 1.2, (0, 1)).items():
        generated = infer_preimages(observed, caps)
        alternate = generated[1 - actual]
        repeat = family(alternate, caps, 1.2, [1 - actual])[1 - actual]
        returned = replay_difference(observed, repeat)
        separated = max_difference(original, alternate)
        cap_error = max(abs(original.edge(s).length() - alternate.edge(s).length()) for s, _ in caps)
        printed_equal = canonical(observed) == canonical(repeat)
        lost = sum(abs(alternate.edge(s).length() - alternate.edge(t).length()) > 3 for s, t in guards)
        clean = all(p.panels[n].is_loop() and p.panels[n].area() > 0 and
                    not polygon_self_intersections(p.panels[n].outline(.1))
                    for n in names for p in (original, alternate))
        if any(original.panels[n].placement != alternate.panels[n].placement for n in original.panels):
            raise ValueError("Different initial placements")
        # native_edges round-trips complete curves, placement, topology and stitch order.
        alt_spec, _ = native_edges(source, alternate)
        viable = bool(printed_equal and returned < 1e-6 and cap_error < 1e-6 and not lost and clean and separated > 2)
        from_input = replay_difference(original, generated[actual])
        rows[str(actual)] = {"replay_max_mm": returned, "printed_equal": printed_equal, "cap_error_mm": cap_error,
                             "separation_max_mm": separated, "minimax_lower_bound_mm": separated / 2,
                             "matched_joins_lost": lost, "simple_sleeves": clean, "witness": viable,
                             "source_from_observation_mm": from_input,
                             "both_candidates_recovered": viable and from_input < 1e-6}
        if viable and from_input < 1e-6:
            for key, q in (("mid", generated[0]), ("upper", generated[1])):
                dest = out / sid / str(actual) / key
                dest.mkdir(parents=True, exist_ok=True)
                record_json(dest / path.name, native_edges(source, q)[0])
            if source["pattern"]["stitches"] != alt_spec["pattern"]["stitches"]:
                raise ValueError("Stitch order changed")
    return {"id": gid, "release_spec": digest(path), "rows": rows}


def run(a):
    ids = sorted(read(a.registration)["cases"], key=lambda g: hashlib.sha256(g.encode()).digest())
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "registration": digest(a.registration),
                "ids": ids, "factor": 1.2, "flat_replay_mm": 1e-6, "min_separation_mm": 2,
                "first_drape": "first hash-ordered donor with both fault histories and both candidate placements recovered"})
    all_rows = {}
    for gid in ids:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, compare(gid, a.dataset, a.out))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different anchor witness")
        all_rows[gid] = r["rows"]
    eligible = [g for g, r in all_rows.items() if all(v["both_candidates_recovered"] for v in r.values())]
    record_json(a.out / "summary.json", {"designs": len(ids), "eligible_drapes": eligible,
                "witnesses": {str(t): sum(r[str(t)]["witness"] for r in all_rows.values()) for t in (0, 1)},
                "donors_with_witness": sum(any(v["witness"] for v in r.values()) for r in all_rows.values())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "dataset", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
