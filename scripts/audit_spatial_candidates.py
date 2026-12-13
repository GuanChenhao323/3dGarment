"""Grouped bootstrap and optimistic nonmodal candidate coverage before geometry updates."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature


def scope(row, kind):
    given = kind == "given"
    cols = (
        ("roles", "given_modal", "given_common", "given_local", "given_shift")
        if given
        else ("late", "modal", "common", "local", "shift")
    )
    req = [
        x
        for x in row["requests"]
        if x["subset"] == "other" and x.get("given", False) == given
    ]
    ok = [x for x in req if x["role"]]
    hits = np.asarray([[r[k]["hit"] for k in cols] for r in ok], int).reshape(
        -1, len(cols)
    )
    errs = np.asarray([[r[k]["error_um"] for k in cols] for r in ok], float).reshape(
        -1, len(cols)
    )
    cand = hits[:, :4].max(1)
    complete = bool(req) and len(req) == len(ok)
    counts = {
        "requests": len(req),
        "roles": len(ok),
        "recipients": int(bool(req)),
        "covered_roles": int(complete),
        "any_hits": int(cand.sum()),
        "best_one": int(hits[:, :4].sum(0).max()),
        "per_edge": int(complete and cand.all()),
        "per_design": int(complete and hits[:, :4].all(0).any()),
    }
    if given and len(req) != len(ok):
        raise ValueError("Missing reference direction")
    for k, j in enumerate(("original", "modal", "common", "local", "shift")):
        counts["all_" + j] = int(complete and hits[:, k].all())
    return counts, hits.sum(0), errs.sum(0)


def boot(n, totals):
    # Resample complete designs, including those with zero eligible requests.
    if n.sum() <= 0:
        raise ValueError("Empty support")
    rng = np.random.default_rng(1212)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(n), size=(100, len(n)))
        den = n[ids].sum(1)
        if np.any(den <= 0):
            raise ValueError("Empty bootstrap denominator")
        draws.append(totals[ids].sum(1) / den[:, None])
    return np.stack(
        [
            totals.sum(0) / n.sum(),
            *np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0),
        ],
        axis=1,
    )


def summarize(auto, known):
    table = []
    pairs = []
    for kind, rows in (("auto", auto), ("actions", known), ("given", known)):
        parts = [scope(r, kind) for r in rows]
        base = {"scope": kind, "n": len(rows)}
        table.append(
            {**base, **{k: sum(c[k] for c, _, _ in parts) for k in parts[0][0]}}
        )
        n = np.asarray([r[0]["roles"] for r in parts])
        vals = []
        names = []
        for j, key in enumerate(("original", "modal", "common", "shift")):
            b = 4 if j == 3 else j
            for k, metric in ((1, "hit_ppm"), (2, "error_um")):
                vals.append(
                    [(r[k][3] - r[k][b]) * (1000000 if k == 1 else 1) for r in parts]
                )
                names.append({"method": "local", "control": key, "metric": metric})
        for name, z in zip(names, boot(n, np.asarray(vals, float).T), strict=True):
            pairs.append(
                {
                    **base,
                    **name,
                    "delta": round(float(z[0])),
                    "lo": round(float(z[1])),
                    "hi": round(float(z[2])),
                }
            )
    return {"summary.csv": table, "pairs.csv": pairs}


def run(draw, grade, check, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    gm, gf = inputs(grade, "all", "grade_spatial_ratio")
    cm, cf = inputs(check, "all", "check_spatial_ratio")
    if gm["helpers"]["train_spatial_ratio"] != cm["helpers"]["train_spatial_ratio"]:
        raise ValueError("Different training code")
    dm, df = inputs(draw, "all", "draw_spatial_ratio")
    if (
        dm["fit"] != cm["fit"]
        or dm["val"] != cm["val"]
        or gm["pred"] != digest(draw / "protocol.json")
        or read(grade / "input_all.json")["input"] != digest(draw / "all/done.json")
    ):
        raise ValueError("Mismatched fit or archive")
    data = []
    for root, files, count in ((grade, gf, 500), (check, cf, 111)):
        rows = []
        for name, h in sorted(files.items()):
            if not name.endswith(".json"):
                continue
            f = root / name
            if digest(f) != h:
                raise ValueError("Changed input")
            r = read(f)
            if root == grade and r["input"] != df[name]:
                raise ValueError("Changed prediction")
            if name != f"case_{r['rank']:03d}.json":
                raise ValueError("Rank")
            rows.append(
                {
                    k: r[k]
                    for k in ("rank", "requests", "population", "unseen")
                    if k in r
                }
            )
        if len(rows) != count:
            raise ValueError("Incomplete")
        data.append(rows)
    if [(r["rank"], r["population"]) for r in data[0] if r["unseen"]] != [
        (r["rank"], r["population"]) for r in data[1]
    ]:
        raise ValueError("Incompatible split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **cm["helpers"],
                **signature(("grade_spatial_ratio", "check_spatial_ratio")),
            },
            "inputs": [digest(r / "all/done.json") for r in (grade, check)],
        },
    )
    finish(out, "all", {}, summarize(*data))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "grade", "check", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
