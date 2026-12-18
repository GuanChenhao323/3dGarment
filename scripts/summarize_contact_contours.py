"""Paired results for boundary-conditioned replacement contours on all validation inputs."""

import argparse
from collections import Counter
from pathlib import Path

from bound_contact_contours import DOC, REGIONS
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_contact_contours import EXEC, FORM, LOCK, MODES, ORIGINS, PLAN, PRED
from grade_stitch_addresses import KEYS, STATUS
from predict_stitch_program import digest
from probe_internal_contacts import CONDITIONS, LABELS, POST, REACH, SPEC
from summarize_contact_swap import graph, paired, score, verify

GRADE = "32af65c6b02962c78aa5132e0d3f22eaeabe70fb42e9afce77657c01ce1c52ed"
INTERNAL = "75879d0d17109030ce6b32fa9eea1fb14ba5629625bb8c37f39f935d11f4e2d7"
METHODS = {
    "host": ("host", "emitted"),
    "free": ("free", "emitted"),
    "equal": ("equal", "emitted"),
    "length": ("length", "emitted"),
    "program": ("emitted", "emitted"),
    "equal_all": ("equal", "equal"),
    "length_all": ("length", "length"),
    "procedure_all": ("emitted", "procedure"),
}
METRICS = ("complete", "t2", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm")
CONTROLS = ("equal", "length", "free", "host")


def resolve(r, m):
    stage, rule = METHODS[m]
    z = r["new"]
    owner = z["owners"].get(stage, stage)
    if owner in ("host", "free"):
        return score(r, owner, rule)
    return z["scores"][owner][rule]


def delta(r, kind, m, c, k):
    return (resolve(r, m)[k] - resolve(r, c)[k]) / (1e6 if k.endswith("_ppm") else 1)


def decision(rows):
    result = []
    for c in CONTROLS:
        v = {
            k: sum(resolve(r, "program")[k] - resolve(r, c)[k] for r in rows)
            for k in METRICS
        }
        win = (
            min(v["verified"], v["joint"]) > 0
            and v["t1_fail"] <= 0
            and min(v["iou_ppm"], v["f1_ppm"]) >= -5000 * len(rows)
        )
        result.append(
            {
                "control": c,
                **{
                    k: round(x / len(rows)) if k.endswith("_ppm") else x
                    for k, x in v.items()
                },
                "pass": int(win),
            }
        )
    return result


def subsets(rows):
    yield "all", rows
    yield "edited", [r for r in rows if r["new"]["audit"]]
    yield (
        "lost",
        [
            r
            for r in rows
            if score(r, "host")["verified"] > score(r, "free")["verified"]
        ],
    )
    yield (
        "graph_gain",
        [
            r
            for r in rows
            if graph(r, "program", "free")["compatible"]
            > graph(r, "program", "host")["compatible"]
        ],
    )
    yield (
        "complete_free",
        [r for r in rows if r["new"]["audit"] and score(r, "free")["complete"]],
    )
    for k in ("nonmodal", "novel", "missing"):
        yield k, [r for r in rows if r[k]]


def regions(seq, group):
    agg = []
    for m in ("free", "equal", "length", "program"):
        for src in ("mixed", "transferred"):
            counts = {k: Counter() for k in ORIGINS}
            errors = Counter()
            for r in seq:
                z = r["new"]
                stage = METHODS[m][0]
                owner = z["owners"].get(stage, stage)
                region = z["audit"][owner][src]
                bad = []
                for k, v in region.items():
                    counts[k].update(v)
                    if v.get("final"):
                        bad.append(k)
                errors.update(bad)
                if len(bad) == 1:
                    errors[bad[0] + "_alone"] += 1
                errors["any"] += int(bool(bad))
            for k, cnt in counts.items():
                if cnt["initial"] - cnt["fixed"] + cnt["broken"] != cnt["final"]:
                    raise ValueError("Wrong transitions")
                agg.append(
                    {
                        "group": group,
                        "method": m,
                        "target": src,
                        "region": k,
                        "designs": len(seq),
                        **{
                            j: cnt[j]
                            for j in (
                                "n",
                                "initial",
                                "formed",
                                "final",
                                "fixed",
                                "broken",
                            )
                        },
                        "affected": errors[k],
                        "alone": errors[k + "_alone"],
                        "any_region": errors["any"],
                    }
                )
    return agg


def tables(rows):
    scores = []
    audit = []
    for name, seq in subsets(rows):
        if name in ("edited", "lost", "graph_gain", "complete_free"):
            audit.extend(regions(seq, name))
        for m in METHODS:
            data = [resolve(r, m) for r in seq]
            if any(
                sum(x[k] for k in STATUS) != 1
                or not 0 <= x["joint"] <= x["verified"] <= x["strict"] <= x["complete"]
                for x in data
            ):
                raise ValueError("Invalid grade")
            total = {k: sum(x[k] for x in data) for k in KEYS}
            for k in ("iou_ppm", "f1_ppm"):
                total[k] = round(total[k] / len(seq))
            scores.append({"group": name, "method": m, "n": len(seq), **total})
    design = []
    for m in MODES:
        motion = [z["motion"][z["owners"][m]] for r in rows if (z := r["new"])["audit"]]
        design.append(
            {
                "method": m,
                "edited": len(motion),
                "invalid": motion.count(None),
                "changed": sum(bool(x) for x in motion),
                "at_cap": sum((x or 0) >= 24.999999 for x in motion),
                "peak_um": round(max(x or 0 for x in motion) * 1000),
                "mean_um": round(sum(x or 0 for x in motion) * 1000 / len(motion)),
            }
        )
    keys = [("mixed", "program", c, k) for c in CONTROLS for k in METRICS]
    keys.extend(
        ("native", "procedure_all", c, k)
        for c in ("length_all", "equal_all")
        for k in METRICS
    )
    return {
        "contour_edit_scores.csv": scores,
        "contour_edit_pairs.csv": paired(rows, keys, delta),
        "contour_edit_decision.csv": decision(rows),
        "contour_edit_seams.csv": audit,
        "contour_edit_motion.csv": design,
    }


def regional(seq, group):
    out = []
    for key in REGIONS:
        blocks = [r["reach"]["blocked"][key] for r in seq]
        affected = [{k for k in ORIGINS if b[k]} for b in blocks]
        out.append(
            {
                "group": group,
                "region": key,
                "designs": len(seq),
                "blocked": sum(map(bool, affected)),
                "seams": sum(len(v) for b in blocks for v in b.values()),
                **{k: sum(k in s for s in affected) for k in ORIGINS},
                **{k + "_only": sum(s == {k} for s in affected) for k in ORIGINS},
            }
        )
    return out


def internal(seq, k, source, mode):
    count = Counter()
    for r in seq:
        z = r["internal"]
        where = z["where"]
        old = z["trials"][z["owners"]["emitted"]["none"]]
        trial = z["trials"][z["owners"][source][mode]]
        blocked = set(trial["excluded"])
        prev = set(old["excluded"])
        count.update(
            blocked=int(bool(blocked)),
            excluded=len(blocked),
            removed=len(prev - blocked),
            added=len(blocked - prev),
        )
        for area in ORIGINS:
            count[area + "_added"] += sum(where[j] == area for j in blocked - prev)
            count[area + "_removed"] += sum(where[j] == area for j in prev - blocked)
        for post in POST:
            bad = set(trial["final"][post]["bad"])
            count[post + "_pass"] += int(not bad)
            count[post + "_failures"] += len(bad)
            for area in ORIGINS:
                count[post + "_" + area] += sum(where[j] == area for j in bad)
    return {"group": k, "source": source, "mode": mode, "designs": len(seq), **count}


def extra(rows):
    limits = []
    diagnostics = []
    for key, n in (("complete", 42), ("lost", 12), ("gain", 15)):
        seq = [
            r
            for r in rows
            if "blocked" in r["reach"] and (key == "complete" or r["reach"][key])
        ]
        if len(seq) != n:
            raise ValueError("Incomplete group")
        limits.extend(regional(seq, key))
        for source in LABELS:
            for mode in CONDITIONS:
                diagnostics.append(internal(seq, key, source, mode))
    return {"contour_edit_reach.csv": limits, "contour_edit_internal.csv": diagnostics}


def append(root, rows, old, cf):
    a = root / "contour_reach"
    b = root / "contour_internal"
    am, af = inputs(a, "all", "bound_contact_contours")
    bm, bf = inputs(b, "all", "probe_internal_contacts")
    if (
        digest(a / "all/done.json") != REACH
        or digest(b / "all/done.json") != INTERNAL
        or am["plan"] != digest(DOC)
        or bm["plan"] != digest(SPEC)
    ):
        raise ValueError("Changed diagnostic")
    for r in rows:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        u = checked(a, af, i)
        v = checked(b, bf, i)
        if u["input"] != [r["input"][0], old[name], cf[name]] or v["input"] != [
            *r["new"]["input"],
            af[name],
        ]:
            raise ValueError("Mismatched diagnostic")
        if ("blocked" in u) != bool(
            r["new"]["audit"] and score(r, "free")["complete"]
        ) or ("blocked" in u) != ("trials" in v):
            raise ValueError("Lost diagnostic")
        if "blocked" in u:
            for mode, key in (
                ("none", "free"),
                ("crossing", r["new"]["owners"]["emitted"]),
            ):
                z = v["trials"][v["owners"]["emitted"][mode]]
                bad = z["final"]["emitted"]["bad"]
                for area in ORIGINS:
                    actual = sum(v["where"][j] == area for j in bad)
                    expected = r["new"]["audit"][key]["transferred"][area].get(
                        "final", 0
                    )
                    if actual != expected:
                        raise ValueError("Residual drift")
        r.update(reach=u, internal=v)


def run(root, lookup, published):
    if not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Private directory")
    rows = verify(root, lookup)
    dest = root / "contact_contours_grade"
    meta, ff = inputs(dest, "all", "grade_contact_contours")
    src = root / "contact_contours"
    a, cf = inputs(src, "all", "form_contact_contours")
    _, old = inputs(root / "contact_grade", "all", "grade_contact_swap")
    if (
        meta["sources"] != [PRED, EXEC, LOCK, FORM]
        or meta["plan"] != digest(PLAN)
        or a["plan"] != digest(PLAN)
        or digest(dest / "all/done.json") != GRADE
        or digest(src / "all/done.json") != FORM
    ):
        raise ValueError("Inputs changed")
    for r in rows:
        i = r["rank"]
        name = f"case_{i:03d}.json"
        z = checked(dest, ff, i)
        b = checked(src, cf, i)
        if (
            z["input"] != [*r["input"][:2], old[name], cf[name]]
            or z["owners"] != b["owners"]
            or b["input"] != r["input"][:2]
            or bool(z["audit"]) != bool(graph(r, "program", "free")["changed"])
        ):
            raise ValueError("Unpaired edit")
        r["new"] = z
    if [len(g) for _, g in subsets(rows)] != [500, 296, 13, 44, 42, 303, 42, 220]:
        raise ValueError("Changed denominator")
    out = root / "contour_edit_summary"
    if not published:
        out.mkdir(exist_ok=True)
    append(root, rows, old, cf)
    for k, v in {**tables(rows), **extra(rows)}.items():
        path = out / k
        data = render(v)
        if not published and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if path.read_bytes() != data or (
            published and (Path("reports") / k).read_bytes() != data
        ):
            raise ValueError("Different public counts")
        print(k, digest(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("lookup", type=Path)
    ap.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
