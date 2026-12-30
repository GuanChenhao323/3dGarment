"""Apply the selected terminal correction to the two generated variants of each discordant design."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from audit_assembly_openings import archived, location
from check_assembly_forces import ARCH
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from discordant_assembly import ARMS, prepare
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.assembly import terminal_zones as z
from experiments.assembly.check_terminal_zones import verify

SPEC = Path("docs/generated-zones.md")
PARENT = "31e743f4477bfbfc1d82e6db5462715ac50b184b0a2d3d769881b31b570b68cb"
MODES = ("original", "rigid")


def probe(obj, path, prior, body, cfg):
    if digest(path) != prior["sha256"]:
        raise ValueError("Trajectory drift")
    mesh = z.mesh_pattern(obj, 25, use_triangle=True)
    mesh.x = z.place_metadata(mesh, obj)
    with np.load(path, allow_pickle=False) as old:
        for k, v in (
            ("start", mesh.x),
            ("rest", mesh.rest_2d),
            ("faces", mesh.faces),
            ("vertex_panel", mesh.vertex_panel),
        ):
            np.testing.assert_array_equal(old[k], v)
        np.testing.assert_array_equal(old["frames"][:4], [0, 10, 20, 30])
        history = old["history"][:4]
    cs = z.xpbd.build_constraints(mesh, cfg)
    first = z.trace.remote(mesh.x, mesh.faces, cs.node)
    if len(first) != prior["states"][0]["remote"] or bool(first) != (
        prior["stage"] == "initial"
    ):
        raise ValueError("Changed initial crossings")
    if first:
        return {"initial": len(first)}
    run = z.xpbd.simulate
    seen = []

    def replay(*args, callback, **kwargs):
        def checked(f, x, info):
            if f % 10 == 0:
                np.testing.assert_array_equal(x.astype(history.dtype), history[f // 10])
                seen.append(f)
            return callback(f, x, info)

        return run(*args, callback=checked, **kwargs)

    with patch.object(z.xpbd, "simulate", replay):
        base = z.play(mesh, body, cfg, "original")
    if seen != [0, 10, 20, 30]:
        raise ValueError("Archive frames missing")
    rigid = z.play(mesh, body, cfg, "rigid")
    start = next((i for i, s in enumerate(base["steps"]) if s["before"]), 400)
    if rigid["steps"][:start] != base["steps"][:start] or (
        start < 400
        and any(
            rigid["steps"][start][k] != base["steps"][start][k]
            for k in ("start", "proposal", "before")
        )
    ):
        raise ValueError("Pre-intervention trajectory changed")
    return {"initial": 0, "original": base, "rigid": rigid}


def qualifies(record, m):
    return not record["initial"] and all(
        z.checks(record[m], record["original"]).values()
    )


def tables(rows):
    if len(rows) != 7:
        raise ValueError("Expected all seven")
    results = []
    changes = []
    pairs = []
    for m in MODES:
        for group in (*ARMS, "verified", "unverified"):
            both = [
                r[
                    group
                    if group in ARMS
                    else r["winner"]
                    if group == "verified"
                    else ARMS[1 - ARMS.index(r["winner"])]
                ]
                for r in rows
            ]
            valid = [r for r in both if not r["initial"]]
            if not valid:
                raise ValueError("Empty eligible population")
            flags = [z.checks(r[m], r["original"]) for r in valid]
            steps = [s for r in valid for s in r[m]["steps"]]
            results.append(
                {
                    "method": m,
                    "group": group,
                    "cases": len(both),
                    "initial_failures": len(both) - len(valid),
                    "steps": len(steps),
                    "affected": sum(bool(s["after"]) for s in steps),
                    "corrected": sum(bool(s["moved"]) for s in steps),
                    "fallback": sum(s["whole"] for s in steps),
                    "frames_hit": sum(
                        bool(f["n"]) for r in valid for f in r[m]["frames"]
                    ),
                    "final_pairs": sum(r[m]["frames"][-1]["n"] for r in valid),
                    **{k: sum(f[k] for f in flags) for k in flags[0]},
                    "qualified": sum(qualifies(r, m) for r in both),
                }
            )
            for k, scale in (
                ("gap", 1000),
                ("peak", 1000),
                ("strain", 1000000),
                ("depth", 1000),
            ):
                vals = [r[m]["frames"][-1][k] for r in valid]
                diff = [
                    v - r["original"]["frames"][-1][k]
                    for r, v in zip(valid, vals, strict=True)
                ]
                changes.append(
                    {
                        "method": m,
                        "group": group,
                        "metric": k,
                        "scale": scale,
                        "n": len(valid),
                        "sum": round(sum(vals) * scale),
                        "delta": round(sum(diff) * scale),
                        "median_delta": round(float(np.median(diff)) * scale),
                        "worst_delta": round(max(diff) * scale),
                    }
                )
        for order in ("emitted", "verified"):
            votes = []
            for r in rows:
                a = "emitted" if order == "emitted" else r["winner"]
                b = ARMS[1 - ARMS.index(a)]
                votes.append((qualifies(r[a], m), qualifies(r[b], m)))
            pairs.append(
                {
                    "method": m,
                    "first": order,
                    "n": 7,
                    "both": votes.count((True, True)),
                    "first_only": votes.count((True, False)),
                    "second_only": votes.count((False, True)),
                    "neither": votes.count((False, False)),
                }
            )

    def covered(m):
        return [all(qualifies(r[a], m) for a in ARMS) for r in rows]

    b, q = covered("original"), covered("rigid")
    fallback = sum(
        r["fallback"] for r in results if r["method"] == "rigid" and r["group"] in ARMS
    )
    gain = sum(y and not x for x, y in zip(b, q, strict=True))
    gate = [
        {
            "n": 7,
            "original": sum(b),
            "rigid": sum(q),
            "gain": gain,
            "loss": sum(b) + gain - sum(q),
            "fallback": fallback,
            "advance": int(sum(q) >= 3 and not fallback and gain > 0),
        }
    ]
    return {
        "generated_zones.csv": results,
        "generated_zone_changes.csv": changes,
        "generated_zone_pairs.csv": pairs,
        "generated_zone_gate.csv": gate,
    }


def run(val, adr, refs, root, first, published):
    meta, cfg, pair = prepare(val, adr, refs, root)
    parent = root / "assembly_crossings"
    prev, idx = inputs(parent, "all", "audit_assembly_crossings")
    if (
        digest(parent / "all/done.json") != ARCH
        or prev["study"] != meta
        or any(digest(parent / k) != v for k, v in idx.items())
        or digest(root / "terminal_zones/all/done.json") != PARENT
    ):
        raise ValueError("Parent drift")
    verify(root, False, True)
    data = archived(root)
    records = read(parent / "results.json")
    if [v["rank"] for v in data] != [v["rank"] for v in records] or len(data) != 7:
        raise ValueError("Order drift")
    pilot = next(
        j
        for j, r in enumerate(records)
        if all(r[k]["stage"] != "initial" for k in ARMS)
    )
    out = root / "generated_zones"
    out.mkdir(exist_ok=True)
    stamp = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "study": meta,
        "parent": PARENT,
        "crossings": ARCH,
        "intervention": digest(Path(z.__file__)),
        "helpers": signature(
            (
                "audit_assembly_openings",
                "discordant_assembly",
                "check_assembly_forces",
                "audit_assembly_crossings",
            )
        ),
    }
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        f = read(out / ("all" if published else "first") / "done.json")
        if (
            stamp != read(out / "protocol.json")
            or digest(out / "protocol.json") != f["source"]
            or any(digest(out / k) != v for k, v in f["files"].items())
        ):
            raise ValueError("Study changed")
    pairs = dict(meta["selected"])
    rows = []
    body = z.procedural_body()
    for j in [pilot] + ([] if first else [k for k in range(7) if k != pilot]):
        d = data[j]
        i = d["rank"]
        objs = pair(i)
        row = {"rank": i, "winner": pairs[i]}
        for arm in ARMS:
            path = location(root, j, d["previous"], arm) / "pattern.npz"
            row[arm] = probe(objs[arm], path, records[j][arm], body, cfg)
        if not first and j == pilot and [row] != read(out / "pilot.json"):
            raise ValueError("Pilot changed")
        rows.append(row)
        print("checked pairs", len(rows), flush=True)
    part = "first" if first else "all"
    name = "pilot.json" if first else "results.json"
    files = {} if first else tables(rows)
    if published:
        if rows != read(out / name):
            raise ValueError("Replay changed")
    else:
        record_json(out / name, rows)
        finish(out, part, {name: digest(out / name)}, files)
    for k, t in files.items():
        if (out / part / k).read_bytes() != render(t) or (
            published and Path("reports", k).read_bytes() != render(t)
        ):
            raise ValueError("Table drift")
    print(digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "adr", "refs", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for flag in ("first", "published"):
        g.add_argument("--" + flag, action="store_true")
    run(**vars(p.parse_args()))
