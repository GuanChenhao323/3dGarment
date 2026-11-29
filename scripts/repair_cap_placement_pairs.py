"""Follow a placed-CAD decision to seam recovery and preservation on the same exact twins."""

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
from score_repair_geometry import samples
from sewable.gen.schema import constraints_text, text_to_pattern
from transfer_sleeve_witnesses import cap_edges


def shrink_cap(raw, refs, *, target_lengths=None, deadband_mm=3):
    candidate = raw.copy()
    for long, short in refs:
        name, idx = long
        p = candidate.panels[name]
        edge = p.edges[idx]
        target = raw.edge(short).length() if target_lengths is None else target_lengths[long]
        if abs(edge.length() - target) <= deadband_mm:
            continue
        if edge.kind not in ("line", "quadratic", "cubic"):
            raise ValueError("Unsupported sleeve curve")
        # Equal displacement of the two endpoints about their midpoint.
        scale = target / edge.length()
        center = (edge.start + edge.end) / 2
        edge.pts = [center + scale * (pt - center) for pt in edge.pts]
        i, j = p.endpoints[idx]
        p.vertices[i], p.vertices[j] = edge.start.copy(), edge.end.copy()
        p.sync_edges()
    return candidate


def run(a):
    model = json.loads((a.placement / "model.json").read_text())
    test = json.loads((a.placement / "test.json").read_text())
    if set(model["ids"]) & set(test["rows"]):
        raise ValueError("Overlap")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "registration.json",
        {
            "source": digest(Path(__file__)),
            "model": digest(a.placement / "model.json"),
            "decisions": digest(a.placement / "test.json"),
            "cohort": digest(a.cohort / "summary.json"),
            "primary": "repair all four cap halves at the observed torso lengths about their chord midpoints; grade every clean-valid program seam and unperturbed material points",
        },
    )
    aggregate = {}
    for gid, frozen in test["rows"].items():
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            original = json.loads((a.cohort / f.name).read_text())
            plain, pg, pos, gg, neg = program_twins(original, a.dataset)
            rows = {}
            for index, (kind, source, ref, graph) in enumerate(
                (("gather", pos, pos, gg), ("error", neg, plain, pg))
            ):
                geo = canonical(source)
                ref_text = constraints_text(ref, graph)
                raw, decoded, errors = text_to_pattern(
                    ref_text, geometry_text=json.dumps(geo)
                )
                base, _, _ = text_to_pattern(
                    ref_text, geometry_text=json.dumps(canonical(ref))
                )
                if raw.meta.get("rejected") or base.meta.get("rejected"):
                    raise ValueError(errors)
                decision = int(
                    ((alignment(geo) - model["center"]) / model["scale"])
                    @ model["weights"]
                    + model["bias"]
                    > 0
                )
                if decision != frozen[index]:
                    raise ValueError("Different blind decision")
                caps = list(cap_edges(geo).values())
                expected, _ = valid_seams(base, decoded)
                before, _ = valid_seams(raw, decoded)
                targets = {pair(*e) for e in caps} & (expected - before)
                orig, clean = samples(raw), samples(base)
                steady = np.linalg.norm(orig - clean, axis=1) <= 1e-6
                repaired = shrink_cap(raw, caps)
                for method, act in (
                    ("leave", False),
                    ("equalize", True),
                    ("placement", not decision),
                    ("known_type", kind == "error"),
                ):
                    candidate = repaired if act else raw
                    xyz = samples(candidate)
                    after, _ = valid_seams(candidate, decoded)
                    moved = np.linalg.norm(xyz - orig, axis=1)
                    rows.setdefault(method, {})[kind] = {
                        "broken": len(targets),
                        "recovered": len(targets & after),
                        "lost": len(before - after),
                        "untouched_over_1mm": int((moved[steady] > 1).sum()),
                        "mae_mm": float(np.linalg.norm(xyz - clean, axis=1).mean()),
                        "max_move_mm": float(moved.max()),
                    }
            record_json(f, {"id": gid, "outcomes": rows})
        r = json.loads(f.read_text())
        if r["id"] != gid:
            raise ValueError("Unmatched cached record")
        for k, twins in r["outcomes"].items():
            intact, err = twins["gather"], twins["error"]
            s = aggregate.setdefault(
                k,
                dict(
                    designs=0,
                    broken=0,
                    recovered=0,
                    lost=0,
                    positive_intact=0,
                    complete=0,
                    preserved_pair=0,
                ),
            )
            s["designs"] += 1
            for key in ("broken", "recovered"):
                s[key] += err[key]
            s["lost"] += err["lost"] + intact["lost"]
            kept = intact["max_move_mm"] <= 1e-6
            complete = 0 < err["broken"] == err["recovered"]
            s["positive_intact"] += int(kept)
            s["complete"] += int(complete)
            s["preserved_pair"] += int(
                complete and kept and not err["lost"] and not err["untouched_over_1mm"]
            )
    record_json(a.out / "summary.json", aggregate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cohort", "placement", "dataset", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
