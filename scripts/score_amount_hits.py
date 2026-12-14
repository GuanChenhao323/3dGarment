"""Check calibrated choices on the same correctly directed original addresses."""

import argparse
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contact_tables import kind
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature

METHODS = tuple(
    f"{branch}_{policy}"
    for branch in ("edge", "cells", "shift")
    for policy in ("hit", "window", "mode", "law")
)
PAIRS = (
    ("cells_hit", "cells_law"),
    ("cells_hit", "cells_window"),
    ("cells_hit", "cells_mode"),
    ("cells_hit", "edge_hit"),
    ("cells_hit", "shift_hit"),
    ("cells_law", "edge_law"),
    ("cells_law", "shift_law"),
    ("edge_hit", "edge_window"),
    ("edge_hit", "edge_law"),
    ("cells_window", "cells_law"),
)


def observe(choices, length, t):
    out = {}
    if set(choices) != set(METHODS):
        raise ValueError("Missing prediction")
    for name, (ratio, p) in choices.items():
        if not 1.1 <= ratio <= 3.0 or not 0 <= p <= 1:
            raise ValueError("Bad decision")
        err = length * abs(1 / ratio - 1 / t)
        y = int(err <= 3)
        out[name] = [y, err, p, (p - y) ** 2, int(abs(ratio - 1.1) < 1e-6)]
    return out


def cases_for(e, g, v, ref):
    if e["status"] != "ok":
        if v["items"]:
            raise ValueError("Rejected draw")
        return []
    t = g["proof"][e["owners"]["learned"]]["initial"]
    ops = {pair(*op[1:3]): op for op in t["ops"]}
    gt, graph = reference(ref)
    items = {u["stitch"]: u for u in v["items"]}
    roles = {j: c[1] for j, c in enumerate(e["rules"]["learned"]) if c}
    if len(items) != len(v["items"]) or roles != {
        j: r["side"] for j, r in items.items()
    }:
        raise ValueError("Donor drift")
    result = []
    for c in t["correspondence"]:
        j = c["stitch"]
        if c["gt"] is None or j not in items:
            continue
        a, b, _ = e["raw"]["geometry"]["stitches"][j]
        op = ops[pair(a, b)]
        if op[0] != "gather" or [a, b].index(op[1]) != roles[j]:
            continue
        donor = tuple(c["gt"][roles[j]])
        z = graph.seam_relation_for_stitch(*map(tuple, c["gt"]))
        if (
            z.type != "gather"
            or tuple(z.args["a"]) != donor
            or abs(z.args["r"] - op[3]) > 1e-8
        ):
            raise ValueError("Bad reference")
        length = gt.edge(donor).length()
        result.append(
            {
                "stitch": j,
                "kind": kind(op),
                "metrics": observe(items[j]["choices"], length, op[3]),
            }
        )
    return result


def cluster(data):
    # First column is the number of eligible addresses on each design.
    a = np.asarray(data, float)
    if a.ndim != 2 or (a[:, 0] <= 0).any():
        raise ValueError("No addresses")

    def avg(z):
        return z[..., 1:] / z[..., :1]

    rng = np.random.default_rng(1212)
    means = np.concatenate(
        [avg(a[rng.integers(len(a), size=(100, len(a)))].sum(1)) for _ in range(100)]
    )
    return np.stack([avg(a.sum(0)), *np.percentile(means, [2.5, 97.5], axis=0)], axis=1)


def tables(rows):
    summary = []
    paired = []
    for tag in ("other_gather", "modal"):
        sets = [
            [z["metrics"] for z in row["records"] if z["kind"] == tag] for row in rows
        ]
        sets = [group for group in sets if group]
        if not sets:
            continue
        allv = [v for g in sets for v in g]
        info = {
            "support": tag,
            "n": len(rows),
            "designs": len(sets),
            "seams": len(allv),
        }
        for m in METHODS:
            h, e, p, b, modal = np.array([r[m] for r in allv]).T
            summary.append(
                dict(
                    **info,
                    method=m,
                    hits=int(h.sum()),
                    mae_um=round(1000 * e.mean()),
                    predicted_ppm=round(p.mean() * 1e6),
                    observed_ppm=round(h.mean() * 1e6),
                    brier_ppm=round(b.mean() * 1e6),
                    modal_calls=int(modal.sum()),
                )
            )
        for m, c in PAIRS:
            a = [
                [len(group), *np.sum([np.subtract(z[m], z[c]) for z in group], axis=0)]
                for group in sets
            ]
            for metric, scale, x in zip(
                ("hits", "mae", "predicted", "brier", "modal_calls"),
                (1e6, 1e3, 1e6, 1e6, 1e6),
                cluster(a),
                strict=True,
            ):
                v, lo, hi = np.rint(x * scale).astype(int)
                paired.append(
                    dict(
                        **info,
                        method=m,
                        control=c,
                        metric=metric,
                        delta=v,
                        lo=lo,
                        hi=hi,
                    )
                )
    return {"readouts.csv": summary, "cluster.csv": paired}


def run(paired, refs, draw, graded, pred, sealed, out, first):
    roots = draw, graded, pred, sealed
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[3]["sources"] != hashes[:3:2]
        or meta[1]["refs"] != digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Cohort drift")
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Stale inputs")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "read_amount_hits",
                    "draw_amount_hits",
                    "score_stitch_program",
                    "train_amount_hits",
                    "draw_garment_modes",
                    "audit_role_amount",
                    "grade_contact_tables",
                    "free_boundary_lengths",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, u, v = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        if (
            not g["input"] == u["input"] == src[0]["files"][name]
            or v["inputs"] != [src[j]["files"][name] for j in (0, 2)]
            or g["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired inputs")
        if not first and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = {
                "rank": i,
                "design": g["design"],
                "source": stamp,
                "records": cases_for(d["entry"], g, v, cases[i - 1]),
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "pred", "sealed", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
