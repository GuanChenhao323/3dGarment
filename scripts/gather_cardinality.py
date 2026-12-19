"""Hold the model's gather count fixed and choose sites before closing any panel."""

import argparse
import base64
import zlib
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from material_stages import KINDS, check, lattice
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_material_choice import AXIS, N, decide, rules

ARMS = ("declared", "median", "fixed", "count")
PAIRS = (
    ("count", "declared"),
    ("count", "median"),
    ("count", "fixed"),
    ("fixed", "median"),
    ("declared", "median"),
)


def select(values, motion):
    if (
        values.shape != motion.shape
        or values.ndim != 2
        or not np.isfinite(values).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Invalid scores")
    eligible = values >= values.max(1, keepdims=True) - 1e-12
    return np.where(eligible, motion, np.inf).argmin(1)


def allocate(values, motion, k):
    if not 0 <= k <= len(values):
        raise ValueError("Unreachable count")
    idx = np.arange(len(values))
    best = 1 + select(values[:, 1:], motion[:, 1:])
    gain = values[idx, best] - values[:, 0]
    move = motion[idx, best] - motion[:, 0]
    chosen = np.lexsort((idx, move, -gain))[:k]
    result = np.zeros(len(values), int)
    result[chosen] = best[chosen]
    return result


def utility(p, xy):
    a, b = xy.transpose(2, 0, 1)
    gains = (np.abs(a - b) <= 3.0) * p[:, :1]
    for j, (d, r) in enumerate(((a, b), (b, a))):
        vote = np.abs(d[:, :, None] * AXIS.numpy() - r[:, :, None]) <= 3.0
        gains = gains + (vote * p[:, None, 1 + j * N : 1 + (j + 1) * N]).sum(2)
    return gains


def predict(row):
    raw = row["probability"]["declared"]
    p = (
        np.frombuffer(
            zlib.decompress(base64.b64decode(raw["f32le"], validate=True)), dtype="<f4"
        )
        .reshape(raw["shape"])
        .astype(float)
    )
    pre = np.array(row["entries"]["free"]["closed"]["before"])
    declared, median, gain = decide(torch.from_numpy(p), torch.from_numpy(pre))
    for k, v in (("median", median), ("declared", declared)):
        if rules(v) != row["entries"][row["owners"][k]]["rules"]:
            raise ValueError("Different commands")
    xy = lattice(pre)
    motion = np.square(xy - pre[:, None, :]).sum(2)
    u = utility(p, xy)
    a = declared.numpy()
    b = median.numpy()
    ix = np.arange(len(u))
    if not np.allclose(u[ix, a], gain.numpy(), rtol=0, atol=1.1e-12):
        raise ValueError("Different objective")
    c = b.copy()
    for side in range(2):
        lo = 1 + side * N
        mask = (b >= lo) & (b < lo + N)
        c[mask] = lo + select(u[mask, lo : lo + N], motion[mask, lo : lo + N])
    d = allocate(u, motion, np.count_nonzero(b))
    choices = dict(zip(ARMS, (a, b, c, d), strict=True))
    votes = {k: float(u[ix, v].sum()) for k, v in choices.items()}
    if any(
        votes[m] + 1e-8 < votes[n]
        for m, n in zip(
            ("declared", "count", "fixed"), ("count", "fixed", "median"), strict=True
        )
    ):
        raise ValueError("Incorrect utility ordering")
    if not np.array_equal(c > 0, b > 0) or np.count_nonzero(d) != np.count_nonzero(b):
        raise ValueError("Changed count")
    return {
        "actions": {k: v.tolist() for k, v in choices.items()},
        "utility": votes,
        "motion": {k: float(motion[ix, v].sum()) for k, v in choices.items()},
    }


def grade(new, row, trace, stages):
    orig = row["entries"]["free"]["closed"]
    obj = orig["drawing"]["geometry"]
    options = lattice(orig["before"])
    ij = {pair(*s[:2]): i for i, s in enumerate(obj["stitches"])}
    ops = trace["proof"]["free"]["ops"]
    labels = stages["labels"]
    if len(labels) != len(ops) or len(ij) != len(options):
        raise ValueError("Reference drift")
    out = {}
    for k, actions in new["actions"].items():
        sites = {i for i, t in enumerate(actions) if t}
        hits = set()
        donor = set()
        good = set()
        matched = set()
        for j, (op, tag) in enumerate(zip(ops, labels, strict=True)):
            i = ij[pair(*op[1:3])]
            side = int(tuple(op[1]) != tuple(obj["stitches"][i][0]))
            if i != tag["index"] or op[0] != tag["kind"]:
                raise ValueError("Address drift")
            matched.add(i)
            action = actions[i]
            if check(options[i, action], op, side):
                good.add(j)
            if op[0] == "gather" and action:
                hits.add(j)
                if side == (action - 1) // N:
                    donor.add(j)
        if k in ("declared", "median") and sorted(good) != stages["arms"][k]["ideal"]:
            raise ValueError("Baseline length replay")
        out[k] = {
            "sites": sorted(sites),
            "matched": len(sites & matched),
            "hits": sorted(hits),
            "donor": sorted(donor),
            "good": sorted(good),
            "full": int(stages["complete"] and len(good) == len(ops)),
            "utility": new["utility"][k],
            "motion": new["motion"][k],
        }
    return {
        "targets": stages["targets"],
        "n": len(options),
        "complete": stages["complete"],
        "kinds": [o[0] for o in ops],
        "arms": out,
    }


def tables(rows):
    counts = []
    pairs = []
    for k in ARMS:
        chunk = [r["arms"][k] for r in rows]
        summary = {
            "method": k,
            "n": len(rows),
            "pred": sum(r["n"] for r in rows),
            "targets": sum(r["targets"] for r in rows),
            "matched": sum(len(r["kinds"]) for r in rows),
            "gathers": sum(r["kinds"].count("gather") for r in rows),
            "complete": sum(r["complete"] for r in rows),
            "proposed": sum(len(x["sites"]) for x in chunk),
            "proposed_matched": sum(x["matched"] for x in chunk),
            "expected_milli": round(1000 * sum(x["utility"] for x in chunk)),
            "motion_mm2": round(sum(x["motion"] for x in chunk)),
            "full": sum(x["full"] for x in chunk),
            **{
                field: sum(len(x[field]) for x in chunk)
                for field in ("hits", "donor", "good")
            },
        }
        for kind in KINDS:
            summary[kind] = sum(
                r["kinds"][i] == kind
                for r, x in zip(rows, chunk, strict=True)
                for i in x["good"]
            )
        counts.append(summary)
    for k, c in PAIRS:
        for field in ("sites", "hits", "donor", "good", "full", "gather"):

            def group(r, name, metric=field):
                z = r["arms"][name]
                if metric == "full":
                    return set(range(z["full"]))
                if metric == "gather":
                    return {i for i in z["good"] if r["kinds"][i] == "gather"}
                return set(z[metric])

            g = [(group(r, k), group(r, c)) for r in rows]
            pairs.append(
                {
                    "method": k,
                    "control": c,
                    "metric": field,
                    "n": len(g),
                    "gain": sum(len(a - b) for a, b in g),
                    "loss": sum(len(b - a) for a, b in g),
                    "both": sum(len(a & b) for a, b in g),
                    "changed": sum(a != b for a, b in g),
                    "higher": sum(len(a) > len(b) for a, b in g),
                    "lower": sum(len(a) < len(b) for a, b in g),
                }
            )
    return {"mcount_scores.csv": counts, "mcount_pairs.csv": pairs}


def run(root, score, first, published):
    private(root)
    torch.set_num_threads(1)
    sources = {"material_draw": "draw_material_choice"}
    if score:
        sources.update(
            count_draw="gather_cardinality",
            material_stages="material_stages",
            grade_outlines="grade_relative_outlines",
        )
    inputs_by = {k: inputs(root / k, "all", v)[1] for k, v in sources.items()}
    out = root / ("count_grade" if score else "count_draw")
    info = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/gather-cardinality.md")),
        "helpers": signature(
            (
                "material_stages",
                "draw_material_choice",
                "train_material_choice",
                "grade_relative_outlines",
            )
        ),
        "origins": {k: digest(root / k / "all/done.json") for k in sources},
    }
    if published:
        previous, archive = inputs(out, "all", "gather_cardinality")
        if previous != info:
            raise ValueError("Different inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", info)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        files = {k: z[f] for k, z in inputs_by.items()}
        src = {k: checked(root / k, z, i) for k, z in inputs_by.items()}
        drawing = src["material_draw"]
        if score:
            s = src["material_stages"]
            if src["count_draw"]["input"]["material_draw"] != files[
                "material_draw"
            ] or any(
                s["input"][k] != files[k] for k in ("material_draw", "grade_outlines")
            ):
                raise ValueError("Unpaired")
            result = grade(src["count_draw"], drawing, src["grade_outlines"], s)
        else:
            result = predict(drawing)
        row = {"source": stamp, "rank": i, "input": files, **result}
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Archive drift")
        else:
            record_json(out / f, row)
        saved[f] = digest(out / f)
        rows.append(row)
    rep = tables(rows) if score else {}
    part = "first" if first else "all"
    if not published:
        finish(out, part, saved.copy(), rep)
    for name, data in rep.items():
        file = out / part / name
        if file.read_bytes() != render(data) or (
            published and file.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Changed table")
        saved[part + "/" + name] = digest(file)
        print(name, digest(file))
    if sealed(out, part) != saved:
        raise ValueError("Changed receipt")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--score", action="store_true")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
