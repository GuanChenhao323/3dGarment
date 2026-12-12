"""Post-hoc robust intersection of predicted ease intervals, preserving every predicted gather."""

import argparse
import json
from pathlib import Path

import numpy as np
from couple_image_drawings import inputs
from evaluate_joint_drawings import EFFECTS, KEYS, compute
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import restore
from score_coupled_images import cohort
from score_stitch_program import reference
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

P = "visual_program"
E = "equal"
R = "tightened"


def action(codes):
    kinds = {x[0] for x in codes if x}
    if not kinds <= {"ease", "gather"}:
        raise ValueError("Unknown relation")
    if "ease" not in kinds:
        return P, codes
    if "gather" not in kinds:
        return E, [0] * len(codes)
    return R, [0 if c and c[0] == "ease" else c for c in codes]


def excess(p, a, b):
    return p.edge(tuple(a)).length() - p.edge(tuple(b)).length()


def errors(gt, base, panels, solved, method):
    links = [
        v
        for v in base["trace"]["correspondence"]
        if v["gt"] is not None and v["type"] == "ease"
    ]
    if not links:
        return []
    p = restore(
        panels["variants"][method]["geometry"],
        solved["trace"][method],
        base["trace"]["oracle"],
    )
    values = []
    for row in links:
        stitch = p.stitches[row["stitch"]]
        delta = excess(p, stitch.a, stitch.b) - excess(gt, *row["gt"])
        values.append(round(1000 * abs(delta)))
    return values


def one(i, raw, prop, inventory, ref, old, previous):
    scores = previous["conditional"]
    a = previous["audit"]
    route, codes = action(prop.get(P, []))
    detail = {}
    if raw["status"] != "ok":
        if scores[P]["valid"] or scores[E]["valid"]:
            raise ValueError("Accepted an invalid graph")
        return {
            P: scores[P],
            E: scores[E],
            R: scores[P],
            "route": "failed",
            "errors": {k: [] for k in (E, P, R)},
            "audit": {},
        }
    if a["outcome"] == "shared":
        name = f"case_{i:03d}.json"
        if previous["hashes"] != [digest(old / k / name) for k in ("score", "shape")]:
            raise ValueError("Changed shared solution")
        paths = [old / k / name for k in ("old", "panels", "score")]
        base, panels, solved = map(read, paths)
        if solved["hashes"] != [digest(k) for k in paths[:2]]:
            raise ValueError("Changed shared panels")
    else:
        base, panels, solved = a["base"], a["panels"], a["solved"]
    if route == R:
        detail = compute(i, raw, {**prop, P: codes}, inventory, ref)
        if (
            detail["scores"][E] != scores[E]
            or detail["base"]["trace"]["correspondence"]
            != base["trace"]["correspondence"]
        ):
            raise ValueError("Counterfactual changed common controls")
        new = detail["scores"][P]
    else:
        new = scores[route]
    outcomes = {E: scores[E], P: scores[P], R: new}
    err = {k: [] for k in outcomes}
    if all(r["valid"] for r in outcomes.values()) and any(
        op[0] == "ease" for op in base["trace"]["oracle"]
    ):
        gt, _ = reference(ref)
        for k in (E, P):
            err[k] = errors(gt, base, panels, solved, k)
        err[R] = (
            errors(gt, base, detail["panels"], detail["solved"], P)
            if route == R
            else err[route]
        )
        if {len(v) for v in err.values()} != {
            sum(op[0] == "ease" for op in base["trace"]["oracle"])
        }:
            raise ValueError("Ease count changed")
    return {**outcomes, "route": route, "errors": err, "audit": detail}


def summarize(data):
    totals = []
    contrasts = []
    for subset in ("total", "seen", "unseen"):
        group = [
            x
            for x in data
            if subset == "total" or x["unseen"] == int(subset == "unseen")
        ]
        if not group:
            continue
        n = len(group)
        for m in (E, P, R):
            v = {k: sum(x[m][k] for x in group) for k in KEYS}
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / n)
            v["cd_um"] = round(v["cd_um"] / v["valid"]) if v["valid"] else ""
            errs = [x["errors"][m] for x in group if x["errors"][m]]
            totals.append(
                {
                    "support": subset,
                    "method": m,
                    "n": n,
                    **v,
                    "ease_designs": len(errs),
                    "ease_seams": sum(map(len, errs)),
                    "seam_mae_um": round(np.mean(np.concatenate(errs))) if errs else "",
                    "design_mae_um": (
                        round(np.mean([np.mean(u) for u in errs])) if errs else ""
                    ),
                }
            )
        for ctrl in (P, E):
            for key in [*EFFECTS, "ease_mae_mm"]:
                if key == "ease_mae_mm":
                    vec = np.array(
                        [
                            (np.mean(x["errors"][R]) - np.mean(x["errors"][ctrl]))
                            / 1000
                            for x in group
                            if x["errors"][R]
                        ]
                    )
                else:
                    vec = np.array(
                        [
                            (x[R][key] - x[ctrl][key])
                            / (1e6 if key.endswith("_ppm") else 1)
                            for x in group
                        ]
                    )
                if not len(vec):
                    continue
                mu, lo, hi = interval(vec[:, None])[0]
                contrasts.append(
                    {
                        "support": subset,
                        "control": ctrl,
                        "metric": key,
                        "n": len(vec),
                        "higher": int((vec > 0).sum()),
                        "lower": int((vec < 0).sum()),
                        "tied": int((vec == 0).sum()),
                        "ppm": mu,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return totals, contrasts


def run(paired, refs, features, fit, old, new, replay, out, pilot):
    cfg = read(replay / "protocol.json")
    if (
        cfg["inputs"] != [digest(r / "rules/protocol.json") for r in (old, new)]
        or cfg["ref"] != digest(refs)
        or cfg["old"] != digest(old / "shape/protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("evaluate_joint_drawings.py"))
        or any(
            v != digest(Path(__file__).with_name(k + ".py"))
            for k, v in cfg["sources"].items()
        )
    ):
        raise ValueError("Changed replay")
    inv = inputs(paired, features, fit, new / "graphs", new / "draw", new / "rules")
    raw = read(new / "draw/predictions.json")
    prop = read(new / "rules/rules.json")
    if len(raw) != 500 or len(prop) != 500:
        raise ValueError("Incomplete study")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(replay / "protocol.json"),
            "results": digest(replay / "full/summary.csv"),
            "source": [digest(replay / f"case_{i:03d}.json") for i in range(1, 501)],
        },
    )
    data = []
    for i in range(1, 9 if pilot else 501):
        name = f"case_{i:03d}.json"
        dest = out / name
        if not dest.exists():
            prev = read(replay / name)
            g, r = raw[i - 1], prop[i - 1]
            if (
                not prev["rank"] == r["rank"] == g["rank"] == i
                or g["status"] != r["status"]
            ):
                raise ValueError("Order changed")
            result = one(i, g, r, inv, cases[i - 1], old, prev)
            record_json(
                dest,
                json.loads(compact({"rank": i, "unseen": prev["unseen"], **result})),
            )
        saved = read(dest)
        if saved["rank"] != i:
            raise ValueError("Changed checkpoint")
        saved.pop("audit")
        data.append(saved)
        if i % 25 == 0:
            print(i, flush=True)
    table, effects = summarize(data)
    directory = out / ("pilot" if pilot else "full")
    directory.mkdir(exist_ok=False)
    write(directory / "summary.csv", table)
    write(directory / "contrasts.csv", effects)
    print("complete", len(data), sum(x["route"] == R for x in data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "features", "fit", "old", "new", "replay", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
