"""Independently grade the frozen distance heads against the archived Free parent."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_stitch_program import parse_output, reference
from summarize_visual_mates import interval

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import draw_sewn_spacing as src
from experiments.structure import intrinsic_seam_spacing as intrinsic
from experiments.structure.grade_chord_frame import FIELDS, METRICS, assess
from experiments.structure.predict_ease_veto import attach
from sewable.gen.stitch_program import compact

SPEC = src.SPEC
STUDY = "grade_sewn_spacing_joint"
BASE = {
    "grade_soft_veto": "22b5521c688baea7ec0037eb983bd8228bf644e42f5241e5b814887c1ae3445e",
    "predict_ease_veto": src.ARCHIVES["predict_ease_veto"],
    "draw": src.ARCHIVES["draw"],
    "audit_vector_correspondence": old.ARCHIVES["audit_vector_correspondence"],
}


def grade(items, sig, ref, pilot):
    changed, prev, dec, draw, v = items
    if (
        changed["input"] != [sig[2], draw["input"], sig[3]]
        or prev["input"][1:3] != sig[2:4]
        or prev["input"][6] != sig[4]
    ):
        raise ValueError("Parents changed")
    base = draw["drawings"][draw["owners"]["joint"]]["entries"]["separate"]
    declaration = attach(dec["base"], dec["interval"])
    if base["rules"] != dec["base"] or set(changed["entries"]) != set(src.ARMS[1:]):
        raise ValueError("Parent instructions changed")
    target = old.structure(json.loads(ref["geometry_text"]))
    gt = reference(ref)
    top = v["levels"]
    free = {k: prev["scores"]["keep"][k] for k in FIELDS}
    scores = {"free": free}
    proof = {}
    if pilot:
        test, _ = assess(base, declaration, top, ref, target, gt)
        if test != free:
            raise ValueError("Control drift")
    for k, entry in changed["entries"].items():
        src.unchanged(base["drawing"], entry["drawing"])
        if base["rules"] != entry["rules"]:
            raise ValueError("Different rules")
        scores[k], proof[k] = assess(entry, declaration, top, ref, target, gt)
    return {
        "scores": scores,
        "proof": proof,
        "unseen": v["unseen"],
        "novel": v["novel"],
        "exact": top["exact"],
        "miss": int(top["exact"] and not free["complete"]),
    }


INTRINSIC = intrinsic.scale.src
SUPPORT = {
    INTRINSIC.STUDY: intrinsic.scale.SOURCE,
    intrinsic.STUDY: "0e9b2f20ee2586a09bf6f1e43817ac92e2dca0992862b3d59906b426b4843547",
}
ARMS = src.ARMS
PAIRS = (("spacing", "free"), ("spacing", "chord"), ("chord", "free"))
LOCS = ("between", "blocked")


def measure(q, m, gt):
    if q is None:
        return {"rms": None, "between": 1, "blocked": 1}
    x = intrinsic.scale.shapes(q)
    y = intrinsic.scale.shapes(gt)
    residual = 0.0
    between = blocked = False
    for k, panel in q.panels.items():
        edges = [t for t in m if t[0] == k]
        if not edges:
            continue
        groups = intrinsic.edit.runs(
            INTRINSIC.graph.cycle(panel), {e[1] for e in edges}
        )
        labels = {i: j for j, (g, _, _) in enumerate(groups) for i in g}
        a = intrinsic.scale.points(x, edges).reshape(-1, 2)
        b = intrinsic.scale.points(y, [m[t] for t in edges]).reshape(-1, 2)
        err = intrinsic.fit(a, b)[2]
        residual += float(np.sum(err**2))
        distances = intrinsic.spacing(a, b, [labels[t[1]] for t in edges])
        between |= max(distances["same"], distances["different"]) > 40.0000001
        blocked |= max(distances.values()) > 40.0000001 or np.linalg.norm(
            err
        ) > 20.0000001 * np.sqrt(len(err))
    return {
        "rms": float(np.sqrt(residual / (2 * len(m)))),
        "between": int(between),
        "blocked": int(blocked),
    }


def locations(items, location, archive, gt, scores):
    if not location["oriented"]:
        return {}
    m = {tuple(k): tuple(v) for k, v in location["exit"]}
    raw = items[3]
    entries = {
        "free": raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"],
        **items[0]["entries"],
    }
    out = {}
    for name, entry in entries.items():
        q = None
        if scores[name]["valid"]:
            p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
            q = model.match.restore(p, **entry["solution"]["step"])
            if not INTRINSIC.graph.signed(
                INTRINSIC.graph.system(q),
                INTRINSIC.graph.system(gt),
                location["panels"],
                m,
            ):
                raise ValueError("Wrong fixed map")
        out[name] = measure(q, m, gt)
    z = archive["result"]
    flags = z["flags"]
    if (
        abs(out["free"]["rms"] - np.sqrt(z["squared"][2] / z["n"])) > 1e-6
        or out["free"]["between"] != max(flags["same"], flags["different"])
        or out["free"]["blocked"] != flags["blocked"]
    ):
        raise ValueError("Original geometry drift")
    return out


def gate(sums, local, n):
    a = sums["spacing"]
    b = sums["free"]
    flags = {
        "fidelity": int(all(a[k] >= b[k] - 1000 * n for k in ("iou_ppm", "f1_ppm"))),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "signed": int(
            all(
                a[k] >= max(b[k], sums["chord"][k])
                for k in ("signed_verified", "signed_joint")
            )
            and any(a[k] > b[k] for k in ("signed_verified", "signed_joint"))
        ),
        "location": int(
            all(
                local["spacing"][k] < min(local["free"][k], local["chord"][k])
                for k in ("between", "median")
            )
        ),
    }
    return {**flags, "advance": int(all(flags.values()))}


def contrasts(seq, group, metrics):
    out = []
    for a, b in PAIRS:
        values = np.asarray([[s[a][k] - s[b][k] for k in metrics] for s in seq], float)
        for j, k in enumerate(metrics):
            if k.endswith("_ppm"):
                values[:, j] /= 1e6
        for j, (k, (mean, lo, hi)) in enumerate(
            zip(metrics, interval(values), strict=True)
        ):
            out.append(
                {
                    "group": group,
                    "n": len(seq),
                    "arm": a,
                    "control": b,
                    "metric": k,
                    "higher": int((values[:, j] > 0).sum()),
                    "lower": int((values[:, j] < 0).sum()),
                    "diff_ppm": mean,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return out


def medians(seq, group):
    # Median of each arm, with identical resamples for the paired contrast.
    out = []
    for a, b in PAIRS:
        z = np.array(
            [
                [s[k]["rms"] if s[k]["rms"] is not None else np.inf for k in (a, b)]
                for s in seq
            ]
        )
        rng = np.random.default_rng(1212)
        samples = np.vstack(
            [
                np.median(z[rng.integers(len(z), size=(100, len(z)))], axis=1)
                for _ in range(100)
            ]
        )

        def delta(t):
            return t[0] - t[1]

        def microns(v):
            return round(1000 * v) if np.isfinite(v) else "none"

        if np.isfinite(samples).all():
            low, high = np.percentile(samples[:, 0] - samples[:, 1], [2.5, 97.5])
        else:
            low = high = np.inf
        out.append(
            {
                "group": group,
                "n": len(seq),
                "arm": a,
                "control": b,
                "higher": int((z[:, 0] > z[:, 1]).sum()),
                "lower": int((z[:, 0] < z[:, 1]).sum()),
                "diff_um": microns(delta(np.median(z, axis=0))),
                "lo_um": microns(low),
                "hi_um": microns(high),
            }
        )
    return out


def diagnostic_groups(location, archive):
    ordered = bool(location["oriented"])
    original = bool(location["original"])
    if ordered != (archive["result"] is not None) or (original and not ordered):
        raise ValueError("Inconsistent signed map")
    between = ordered and archive["result"]["flags"]["between_only"]
    # S204's 17 are conditional on Joint success, not all 301 signed maps.
    if bool(between and original) != bool(between and archive["groups"]["success"]):
        raise ValueError("Changed S204 between-only subset")
    return {
        "matched": int(ordered),
        "original": int(original),
        "between_only": int(between and original),
    }


def tables(rows):
    if [z["rank"] for z in rows] != list(range(1, 501)):
        raise ValueError("Wrong population")
    totals = []
    pairs = []
    loc = []
    rms = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r["scores"] for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Wrong group")
        sums = {a: {k: sum(r[a][k] for r in seq) for k in FIELDS} for a in ARMS}
        if group == "all":
            main = sums
            if [
                main["free"][k]
                for k in ("signed_verified", "signed_joint", "t2", "complete")
            ] != [111, 87, 181, 184]:
                raise ValueError("Free control drift")
        for a, z in sums.items():
            totals.append(
                {
                    "group": group,
                    "arm": a,
                    "n": n,
                    **{
                        k: round(v / n) if k.endswith("_ppm") else v
                        for k, v in z.items()
                    },
                }
            )
        pairs.extend(contrasts(seq, group, METRICS))
    for group, n in (("matched", 301), ("original", 87), ("between_only", 17)):
        seq = [r["location"] for r in rows if r[group]]
        if len(seq) != n:
            raise ValueError("Wrong diagnostic group")
        stats = {}
        for a in ARMS:
            v = [r[a]["rms"] for r in seq]
            median = float(np.median([x if x is not None else np.inf for x in v]))
            u = {k: sum(r[a][k] for r in seq) for k in LOCS}
            stats[a] = {"median": median, **u}
            loc.append(
                {
                    "group": group,
                    "arm": a,
                    "n": n,
                    "invalid": v.count(None),
                    "rms_um": round(median * 1000) if np.isfinite(median) else "none",
                    **u,
                }
            )
        if group == "matched":
            primary = stats
        pairs.extend(contrasts(seq, group, LOCS))
        rms.extend(medians(seq, group))
    return {
        "sewn_spacing_scores.csv": totals,
        "sewn_spacing_pairs.csv": pairs,
        "sewn_spacing_location.csv": loc,
        "sewn_spacing_rms.csv": rms,
        "sewn_spacing_gate.csv": [gate(main, primary, 500)],
    }


def run(root, paired, refs, published):
    old.private(root)
    cohort = old.cohort(paired, refs)
    pred = root / src.STUDY
    tag = old.read(pred / "protocol.json")
    if (
        tag["code"] != old.digest(Path(src.__file__))
        or tag["spec"] != old.digest(SPEC)
        or tag["fit"] != old.digest(root / src.fit_frame.STUDY / "full/done.json")
        or tag["paired"] != old.digest(paired / "paired.json")
        or tag["archives"] != src.ARCHIVES
    ):
        raise ValueError("Changed predictions")
    archives = {src.STUDY: old.digest(pred / "all/done.json"), **BASE, **SUPPORT}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    groups = [
        diagnostic_groups(old.checked(*arc[5], i), old.checked(*arc[6], i))
        for i in range(1, 501)
    ]
    population = [
        sum(row[k] for row in groups) for k in ("matched", "original", "between_only")
    ]
    if population != [301, 87, 17]:
        raise ValueError("Wrong frozen S204 groups")
    print("S204 groups", population, flush=True)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": tag["paired"],
        "refs": old.digest(refs),
        "draw": tag["code"],
        "location": old.digest(Path(intrinsic.__file__)),
        "baseline": old.digest(Path(__file__).with_name("grade_chord_frame.py")),
        "helper": old.digest(Path(model.__file__)),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed inputs")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = grade(items[:5], sig[:5], cohort[i - 1], i <= 8)
            location, archive = items[5:]
            if (
                location["input"][0] != sig[3]
                or archive["input"][1] != sig[5]
                or archive["input"][0] != sig[3]
            ):
                raise ValueError("Wrong location inputs")
            result = locations(
                items, location, archive, reference(cohort[i - 1])[0], z["scores"]
            )
            z.update(location=result, **groups[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if not published:
                record = json.loads(
                    compact({"source": old.digest(out / "protocol.json"), **rows[-1]})
                )
                old.record_json(out / f"case_{i:03d}.json", record)
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
