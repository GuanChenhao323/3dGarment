"""Grade new nested projections and merge sealed, unchanged rematches by design."""

import argparse
import json
from pathlib import Path

import numpy as np
from nested_ease import ARGS, GEN, HEADS, METRICS, MODES, inputs, summarize
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import materialize
from solve_shared_lengths import control, groups
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact


def check(v, values):
    if (
        any(v[k] != values[k] for k in ("verified", "stable_cut"))
        or values["verified"] != values["t2"] * values["stable_cut"]
        or values["strict"] != v["complete"] * values["t2"]
    ):
        raise ValueError("Mismatch between gate and rematch")
    return {**v, **{k: values[k] for k in FINAL}}


def fresh(row, source, ref, joint):
    d, _, base, _, _ = source
    out = {}
    ctx = None
    for h in HEADS:
        path = row["paths"].get(h)
        if not path or path["source"] != "solve":
            continue
        v = row[h]["robust"]
        if not v["valid"]:
            out[h] = {"values": dict.fromkeys(FINAL, 0), "proof": None}
            continue
        if ctx is None:
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            tr = control(base) if joint else base["paths"]["trace"]
            ctx = mapping_of(p, ref, tr)
        q = materialize(p, **path["event"]["step"])
        values, proof = grade(q, ctx, tr, v)
        check(v, values)
        out[h] = {"values": values, "proof": proof}
    return out


def combine(row, rematched, new, joint):
    out = {}
    for h in HEADS:
        name = (
            ("visual_program" if h == "program" else "visual_geometry") if joint else h
        )
        info = row["paths"].get(h, {"selected": False, "source": "soft"})
        options = {"soft": rematched[name], "equal": rematched["equal"]}
        if info["source"] == "solve":
            options["solve"] = new[h]["values"]
        selected = info["source"] if info["selected"] else "soft"
        sources = {
            "soft": "soft",
            "equal": "equal",
            "adaptive": selected,
            "robust": info["source"],
        }
        results = {}
        for mode in MODES:
            v = row[h][mode]
            values = options[sources[mode]]
            for k in (
                "valid",
                "generation_rejected",
                "solver_failed",
                "relation_rejected",
                "over",
                "harmed",
                "fixed",
                "complete",
                "matched",
                "t1_fail",
                "directed",
            ):
                if k in values and values[k] != v[k]:
                    raise ValueError("Changed solution")
            results[mode] = check(v, values)
        out[h] = results
    return out


def cross(rows):
    effects = []
    tests = [
        (("joint", "program", "adaptive"), ("plain", "program", "equal")),
        (("joint", "program", "adaptive"), ("plain", "program", "adaptive")),
        *[((g, "program", "adaptive"), (g, "measured", "adaptive")) for g in GEN],
    ]
    keys = (*METRICS, "t2", "strict", "iou_ppm", "f1_ppm")
    for tag, sub in groups(rows):
        for a, b in tests:

            def arm(row, x):
                return row[x[0]][x[1]][x[2]]

            diff = np.array(
                [
                    [
                        (arm(row, a)[k] - arm(row, b)[k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for row in sub
                ]
            )
            for k, col, (avg, lo, hi) in zip(keys, diff.T, interval(diff), strict=True):
                effects.append(
                    {
                        "support": tag,
                        "n": len(sub),
                        "generator": a[0],
                        "head": a[1],
                        "mode": a[2],
                        "control": b[0],
                        "labels": b[1],
                        "baseline": b[2],
                        "metric": k,
                        "higher": int(sum(col > 0)),
                        "lower": int(sum(col < 0)),
                        "tied": int(sum(col == 0)),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return effects


def run(root, score, comparison, dest, first, merge, **kwargs):
    if not dest.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    src = read(root / "protocol.json")
    seal = read(root / part / "done.json")
    if (
        src["code"] != digest(Path(__file__).with_name("nested_ease.py"))
        or src["helpers"] != signature(src["helpers"])
        or src["source"] != digest(kwargs["archive"] / "solve/all/done.json")
        or src["joint"] != digest(kwargs["solved"] / "protocol.json")
        or src["gate"] != digest(kwargs["stable"] / "protocol.json")
        or seal["source"] != digest(root / "protocol.json")
    ):
        raise ValueError("Invalid nested run")
    dest.mkdir(exist_ok=True, parents=True)
    record_json(
        dest / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "helpers": signature(
                (
                    "run_free_boundary",
                    "score_pair_readout",
                    "shared_lengths",
                    "score_shared_lengths",
                    "compare_shared_generators",
                )
            ),
        },
    )
    out = dest / part
    out.mkdir(exist_ok=True)
    terminal = out / "ready.json"
    if merge:
        ready = read(terminal)
        cache = read(comparison / "both" / part / "protocol.json")
        plain = kwargs["archive"] / "rematch"
        locked = read(plain / part / "done.json")
        if (
            ready["source"] != digest(root / part / "done.json")
            or ready["code"] != digest(dest / "protocol.json")
            or locked["source"] != digest(kwargs["archive"] / "protocol.json")
            or cache["solved"] != src["joint"]
            or cache["stage"] != "both"
            or cache["code"]
            != digest(Path(__file__).with_name("compare_shared_generators.py"))
        ):
            raise ValueError("Invalid rematch source")
    rows = []
    files = {}
    for i, name, stamp, u, ref, both in inputs(**kwargs, first=first):
        file = root / name
        row = read(file)
        if (
            digest(file) != seal["files"][name]
            or row["source"] != stamp
            or row["rank"] != i
            or row["unseen"] != u
        ):
            raise ValueError("Changed intervention")
        path = dest / name
        if not merge and not path.exists():
            result = {g: fresh(row[g], both[g], ref, g == "joint") for g in GEN}
            record_json(
                path,
                json.loads(compact(dict(rank=i, source=seal["files"][name], **result))),
            )
        item = read(path)
        if item["rank"] != i or item["source"] != seal["files"][name]:
            raise ValueError("Broken rematch")
        files[name] = digest(path)
        if merge:
            a = read(score / name)
            b = read(plain / name)
            if (
                files[name] != ready["files"][name]
                or cache["inputs"][name][:2] != [stamp[2], digest(score / name)]
                or locked["files"][name] != digest(plain / name)
                or a["source"] != stamp[1]
                or b["source"] != stamp[-1]
                or a["rank"] != i
                or b["rank"] != i
                or a["unseen"] != u
                or b["unseen"] != u
            ):
                raise ValueError("Changed archived scores")
            rows.append(
                {
                    "rank": i,
                    "unseen": u,
                    "joint": combine(row["joint"], a["shared"], item["joint"], True),
                    "plain": combine(row["plain"], b, item["plain"], False),
                }
            )
        if i % 20 == 0:
            print("merge" if merge else "grade", i, flush=True)
    if not merge:
        record_json(
            terminal,
            {
                "source": digest(root / part / "done.json"),
                "code": digest(dest / "protocol.json"),
                "files": files,
            },
        )
        print("ready", len(files), flush=True)
        return
    table, effects = summarize(rows, True)
    contrasts = cross(rows)
    write(out / "summary.csv", table)
    write(out / "contrasts.csv", effects)
    write(out / "cross.csv", contrasts)
    record_json(
        out / "done.json",
        {
            "fresh": digest(terminal),
            "paired": digest(comparison / "both" / part / "protocol.json"),
            "plain": digest(plain / part / "done.json"),
            "rows": rows,
        },
    )
    print("complete", len(rows), len(table), len(effects), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (*ARGS[:-1], "root", "score", "comparison", "dest"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--merge", action="store_true")
    run(**vars(ap.parse_args()))
