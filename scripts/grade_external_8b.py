"""Independent external structural and fidelity checks. No declaration or flip labels."""

import argparse
from pathlib import Path

import numpy as np
from assignment_envelope import envelope
from compare_external_fronts import SIZE, balanced
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_external_fronts import FAMILIES, SAMPLE
from draw_port_stream import checked
from external_8b_capacity import GRADES, PREVIOUS, archived, population
from grade_external_fronts import shift
from guard_cut_geometry import failures
from measure_external_fronts import fidelity, key, reference
from predict_stitch_program import collect, digest, read, record_json
from project_stitch_addresses import POLICIES
from score_coupled_images import displacement
from score_joint_runs import effect
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from stitch_topology import decoded
from summarize_visual_mates import interval

from sewable.gen.stitch_program import ARMS, compact

STATUS = ("generation_rejected", "relation_rejected", "solver_failed", "scored")
MEASURES = ("exact", "complete", "cut", "balanced_ppm", "iou_ppm", "f1_ppm")
CONTRASTS = (
    ("program_emitted", "geometry_raw"),
    ("program_emitted", "geometry_equal"),
    ("program_emitted", "geometry_procedure"),
    ("program_emitted", "program_raw"),
    ("program_emitted", "program_procedure"),
    ("program_raw", "geometry_raw"),
    ("program_emitted", "shift_program_emitted"),
    ("geometry_raw", "shift_geometry_raw"),
    ("program_raw", "shift_program_raw"),
)


def drawings(text, arm, item):
    methods = (*POLICIES, "emitted") if arm == "program" else POLICIES
    try:
        p, emitted, _ = parse_output(text, arm)
    except ERRORS as e:
        if item != {"invalid": str(e)}:
            raise ValueError("Different generation rejection") from e
        return {m: ("generation_rejected", None, 0) for m in ("raw", *methods)}
    result = {"raw": ("scored", p, 0)}
    variants = item["variants"]
    if set(variants) != set(methods):
        raise ValueError("Missing comparison")
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    for m in methods:
        v = variants[m]
        if "owner" in v:
            v = variants[v["owner"]]
        if m == "emitted" and compact(v.get("operations")) != compact(emitted):
            raise ValueError("Changed requests")
        if v["status"] in ("solver_failed", "relation_rejected"):
            result[m] = (v["status"], None, 0)
            continue
        if (
            v["status"] != "ok"
            or set(v["vertices"]) != set(p.panels)
            or [pair(*op[1:3]) for op in v["operations"]] != keys
        ):
            raise ValueError("Changed addresses")
        q = p.copy()
        for name, panel in q.panels.items():
            panel.vertices[:] = v["vertices"][name]
            panel.sync_edges()
        motion = displacement(p, q)
        if not motion <= 10.00001 or abs(v["motion"] - motion) > 1e-7:
            raise ValueError("Movement budget")
        result[m] = ("scored", q, round(1000 * motion))
    return result


def score(entry, g):
    status, q, motion = entry
    if status not in STATUS or (q is None) != (status != "scored"):
        raise ValueError("Wrong outcome")
    r = {k: int(status == k) for k in STATUS}
    r.update(fidelity(q, g))
    r.update(gt_links=len(g.stitches), gt_panels=len(g.panels), motion_um=motion)
    r.update(
        dict.fromkeys(
            (
                "cut",
                "exact",
                "panel_count",
                "panels",
                "links",
                "balanced_ppm",
                "low",
                "high",
                "low_ppm",
                "high_ppm",
                "low_complete",
                "high_complete",
                "overflow",
                "changes",
            ),
            0,
        )
    )
    if q is None:
        return r
    r.update(
        panels=len(q.panels),
        links=len(q.stitches),
        cut=int(not failures(q)),
        panel_count=int(len(q.panels) == len(g.panels)),
        exact=int(key(decoded(q)) == key(decoded(g))),
        balanced_ppm=balanced(r["iou_ppm"], len(q.panels), len(g.panels)),
    )
    try:
        bounds = envelope(q, g, r["matched"])
        for k in (
            "low",
            "high",
            "low_ppm",
            "high_ppm",
            "low_complete",
            "high_complete",
            "changes",
        ):
            r[k] = bounds[k]
    except OverflowError:
        n, m = len(q.stitches), len(g.stitches)
        r.update(
            overflow=1,
            high=min(n, m),
            high_ppm=round(2e6 * min(n, m) / (n + m)),
            high_complete=int(n == m),
        )
    if not r["low_ppm"] <= r["f1_ppm"] <= r["high_ppm"]:
        raise ValueError("Missing original pairing")
    return r


def compare(own, moved, g):
    results = {}
    for prefix, source in (("", own), ("shift_", moved)):
        for a in ARMS:
            for k, v in source[a].items():
                if not prefix or k in ("raw", "emitted"):
                    results[prefix + a + "_" + k] = score(v, g)
    return results


def tables(rows):
    counts = []
    pairs = []
    for tag in ("all", *FAMILIES):
        group = [r["results"] for r in rows if tag == "all" or r["family"] == tag]
        n = len(group)
        if n != (SIZE if tag == "all" else SAMPLE):
            raise ValueError("Incomplete group")
        for m in sorted(group[0]):
            z = {k: sum(r[m][k] for r in group) for k in group[0][m]}
            if sum(z[k] for k in STATUS) != n:
                raise ValueError("Lost output")
            for k, value in z.items():
                if k.endswith("_ppm") or k == "motion_um":
                    z[k] = round(value / n)
            z["cd_um"] = round(z["cd_um"] / z["scored"]) if z["scored"] else ""
            counts.append(dict(support=tag, method=m, n=n, **z))
        for a, b in CONTRASTS:
            dif = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in MEASURES
                    ]
                    for r in group
                ]
            )
            # Cyclic reassignment reuses neighbouring designs. Describe these contrasts without iid intervals.
            shifted = b.startswith("shift_")
            ci = (
                np.repeat(np.rint(1e6 * dif.mean(axis=0))[:, None], 3, axis=1)
                if shifted
                else interval(dif)
            )
            for k, d, c in zip(MEASURES, dif.T, ci, strict=True):
                t = effect(tag, a, b, k, d, c)
                if k.endswith("_ppm") or shifted:
                    t["p_ppm"] = ""
                if shifted:
                    t["lo_ppm"] = t["hi_ppm"] = ""
                pairs.append(t)
    return {"scores.csv": counts, "pairs.csv": pairs}


def archive_drawings(root, pred):
    from decode_external_8b import manifest
    from external_8b_capacity import archived
    from paired_endpoint import predictions

    plan = read(root / "plan.json")
    inputs = manifest(pred)
    decoded_record = read(root / "decoded.json")
    proof, seals = predictions(root, inputs, plan, decoded_record["protocol"])
    if (
        read(root / "inputs.json") != inputs
        or plan["external"] != PREVIOUS
        or plan["inputs"] != digest(root / "inputs.json")
        or plan["n"] != SIZE
        or decoded_record != {"protocol": proof, "batches": seals}
    ):
        raise ValueError("Mismatched decoded stream")
    stamp = read(root / "projected.json")
    if stamp != {
        "blind": digest(root / "blind/all/done.json"),
        "decoded": digest(root / "decoded.json"),
        "plan": digest(root / "plan.json"),
    }:
        raise ValueError("Mismatched projection")
    config, files = archived(root / "blind", stamp["blind"])
    if (
        config
        != {**plan["controls"], "inputs": plan["inputs"], "texts": proof["texts"]}
        or len(files) != SIZE
    ):
        raise ValueError("Blind protocol changed")
    texts = {a: collect(root, a, inputs)[1] for a in ARMS}
    result = []
    for i in range(1, SIZE + 1):
        name = f"case_{i:04d}.json"
        path = root / "blind" / name
        item = read(path)
        if digest(path) != files[name] or item["rank"] != i:
            raise ValueError("Changed projection")
        result.append(
            {a: drawings(texts[a][i - 1], a, item["drawings"][a]) for a in ARMS}
        )
    return result


def truth(c, pf, grade, gf, i):
    old = checked(grade, gf, i)
    g, h, error = reference(c)
    if (
        error
        or g is None
        or h != old["input"]
        or old["family"] != c["family"]
        or old["blind"] != pf[f"case_{i:03d}.json"]
    ):
        raise ValueError("Wrong independent target")
    return g


def evaluate(root, pred, grade):
    if not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    generated = archive_drawings(root, pred)
    cases, pf = population(pred)
    _, gf = archived(grade, GRADES)
    dest = root / "fidelity"
    dest.mkdir(exist_ok=True)
    record_json(
        dest / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "references": GRADES,
            "projected": digest(root / "projected.json"),
            "helpers": signature(
                (
                    "assignment_envelope",
                    "measure_external_fronts",
                    "compare_external_fronts",
                    "guard_cut_geometry",
                    "stitch_topology",
                    "grade_external_fronts",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
        },
    )
    files = {}
    rows = []
    for i, c in enumerate(cases, 1):
        j = shift(i, SIZE)
        if cases[j - 1]["family"] != c["family"] or j == i:
            raise ValueError("Wrong shift")
        g = truth(c, pf, grade, gf, i)
        row = {
            "rank": i,
            "shift": j,
            "family": c["family"],
            "results": compare(generated[i - 1], generated[j - 1], g),
        }
        name = f"case_{i:03d}.json"
        record_json(dest / name, row)
        files[name] = digest(dest / name)
        rows.append(row)
    finish(dest, "all", files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    evaluate(**vars(p.parse_args()))
