"""Verify bounded vertex corrections at shared and drawing-specific reference addresses."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_free_boundary import FINAL, KEYS, assess, grade, mapping_of
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from solve_stitch_vertex import DRAW, RULES
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

BASE = (*KEYS, "shared_over", "shared_pass")
ENDPOINTS = (
    "over",
    "shared_over",
    "cut_directed",
    "verified",
    "exact_verified",
    "t1_fail",
)
ARMS = [(m, k) for m in DRAW for k in RULES]
PAIRS = (
    [
        (m, a, m, b)
        for m in DRAW
        for a, b in (
            ("program", "equal"),
            ("program", "measured"),
            ("measured", "equal"),
        )
    ]
    + [
        (a, k, b, k)
        for k in RULES
        for a, b in (
            ("paired", "prefix"),
            ("program", "paired"),
            ("program", "measured"),
        )
    ]
    + [
        ("program", "program", "measured", "measured"),
        ("program", "program", "paired", "equal"),
    ]
)


def as_trace(row):
    return {
        "oracle": row["ops"],
        "correspondence": row["correspondence"],
        "before": row["bad"],
    }


def evaluate(c, d, raw, solved, full, gate):
    if not d["rank"] == raw["rank"] == solved["rank"]:
        raise ValueError("Unpaired inputs")
    target = contour_key(*structure(json.loads(c["geometry_text"])))
    result = {"rank": raw["rank"], "unseen": raw["unseen"], "proof": {}}
    common = raw["trace"]["prefix"]["ops"]
    for m in DRAW:
        obj = d[m]
        if obj["status"] != "ok" or not raw[m]["valid"]:
            raise ValueError("Expected all valid frozen drawings")
        exact = int(contour_key(*structure(obj["geometry"])) == target)
        p = parse_output(compact(obj["geometry"]), "geometry")[0]
        tr = as_trace(raw["trace"][m])
        if (
            sorted(compare(p, tr["oracle"])) != tr["before"]
            or len(tr["oracle"]) != raw[m]["matched"]
        ):
            raise ValueError("Incorrect source operations")
        initial = failures(p)
        ctx = None
        cache = {}
        result[m] = {}
        result["proof"][m] = {}
        for k in RULES:
            ev = solved["paths"][m][k]
            key = compact(ev)
            if key not in cache:
                v, q = assess(p, ev, tr, raw[m], initial)
                v.update(shared_over=0, shared_pass=0)
                if full:
                    v.update(dict.fromkeys(FINAL, 0))
                proof = None
                if v["valid"]:
                    bad = compare(q, common)
                    v.update(shared_over=len(bad), shared_pass=len(common) - len(bad))
                    if v["over"] != raw[m]["over"] - v["fixed"] + v["harmed"]:
                        raise ValueError("Lost seams")
                    if full or v["cut_directed"]:
                        proof = gate["proof"][m].get(k) if gate else None
                        if proof is None:
                            if ctx is None:
                                ctx = mapping_of(p, c, tr)
                            metrics, detail = grade(q, ctx, tr, v)
                            proof = {"metrics": metrics, "detail": detail}
                        s = proof["metrics"]
                        if full:
                            v.update(s)
                        v.update(
                            verified=s["verified"],
                            stable_cut=s["stable_cut"],
                            exact_verified=exact * s["verified"],
                        )
                cache[key] = (v, proof)
            v, proof = cache[key]
            if (
                sum(v[z] for z in KEYS[:4]) != 1
                or not 0
                <= v["exact_verified"]
                <= v["verified"]
                <= v["stable_cut"]
                <= v["cut_directed"]
                <= v["complete"]
                <= v["valid"]
                or (gate and any(v[z] != gate[m][k][z] for z in BASE))
            ):
                raise ValueError("Inconsistent verification")
            result[m][k] = v
            if proof is not None:
                result["proof"][m][k] = proof
    return result


def summarize(rows, full):
    table = []
    effects = []
    columns = tuple(dict.fromkeys(BASE + (FINAL if full else ())))
    keys = ENDPOINTS + (("iou_ppm", "f1_ppm", "t2", "post_complete") if full else ())
    for tag, g in groups(rows):
        for m, k in ARMS:
            counts = {v: sum(r[m][k][v] for r in g) for v in columns}
            if sum(counts[z] for z in KEYS[:4]) != len(g):
                raise ValueError("Missing generation")
            if full:
                for z in ("iou_ppm", "f1_ppm"):
                    counts[z] = round(counts[z] / len(g))
                counts["cd_um"] = (
                    round(counts["cd_um"] / counts["valid"]) if counts["valid"] else ""
                )
            table.append(
                {"support": tag, "n": len(g), "drawing": m, "rule": k, **counts}
            )
        for m, a, n, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[m][a][k] - r[n][b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for r in g
                ]
            )
            for k, z, ci in zip(keys, delta.T, interval(delta), strict=True):
                effects.append(
                    {"drawing": m, "baseline": n, **effect(tag, a, b, k, z, ci)}
                )
    return table, effects


def sealed(root, part):
    seal = read(root / part / "done.json")
    if seal["source"] != digest(root / "protocol.json"):
        raise ValueError("Wrong run")
    return seal["files"]


def run(paired, refs, pred, raw, solve, out, first, full, follow):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    p = read(pred / "protocol.json")
    r = read(raw / "protocol.json")
    s = read(solve / "protocol.json")
    for meta, script in (
        (p, "predict_stitch_vertex"),
        (r, "score_stitch_vertex"),
        (s, "solve_stitch_vertex"),
    ):
        if meta["code"] != digest(Path(__file__).with_name(script + ".py")) or meta[
            "helpers"
        ] != signature(meta["helpers"]):
            raise ValueError("Changed methods")
    if (
        r["input"] != s["input"]
        or s["input"] != digest(pred / "protocol.json")
        or p["paired"] != digest(paired / "paired.json")
        or r["refs"] != digest(refs)
        or p["small"]
        or any(digest(Path("sewable/eval") / k) != v for k, v in r["checks"].items())
    ):
        raise ValueError("Changed study")
    dp = sealed(pred, part)
    dr = sealed(raw, part)
    root = out / ("full" if full else "gate")
    root.mkdir(exist_ok=True, parents=True)
    record_json(
        root / "protocol.json",
        {
            "raw": digest(raw / "protocol.json"),
            "solve": digest(solve / "protocol.json"),
            "code": digest(Path(__file__)),
            "full": full,
            "helpers": signature(
                (
                    "run_free_boundary",
                    "score_stitch_vertex",
                    "rematch_coupled_images",
                    "score_joint_runs",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    stamp = digest(root / "protocol.json")
    gate = sealed(out / "gate", part) if full else None
    if full and read(out / "gate/protocol.json") != {
        **read(root / "protocol.json"),
        "full": False,
    }:
        raise ValueError("Different gate")
    if not follow:
        sealed(solve, part)
    rows = []
    evidence = {}
    files = {}
    for i, c in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        if follow:
            # A later record establishes that the sequential writer closed this one.
            signal = (
                solve / f"case_{i + 1:03d}.json"
                if i < n
                else solve / part / "done.json"
            )
            deadline = time.monotonic() + 600
            while not signal.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("No new solver output")
                time.sleep(3)
        if dp[name] != digest(pred / name) or dr[name] != digest(raw / name):
            raise ValueError("Changed records")
        d = read(pred / name)
        old = read(raw / name)
        z = read(solve / name)
        evidence[name] = digest(solve / name)
        if (
            d["rank"] != i
            or d["source"] != s["input"]
            or z["source"] != digest(solve / "protocol.json")
            or old["source"] != digest(raw / "protocol.json")
            or not z["prediction"] == old["prediction"] == dp[name]
        ):
            raise ValueError("Changed source")
        path = root / name
        if not path.exists():
            if full and gate[name] != digest(out / "gate" / name):
                raise ValueError("Stale gate")
            controls = read(out / "gate" / name) if full else None
            row = evaluate(c, d, old, z, full, controls)
            record_json(
                path,
                json.loads(
                    compact(
                        {
                            "source": stamp,
                            "raw": dr[name],
                            "solved": evidence[name],
                            **row,
                        }
                    )
                ),
            )
        row = read(path)
        if (
            row["rank"] != i
            or row["source"] != stamp
            or row["raw"] != dr[name]
            or row["solved"] != evidence[name]
            or row["unseen"] != old["unseen"]
        ):
            raise ValueError("Wrong result")
        rows.append(row)
        files[name] = digest(path)
        if i % 25 == 0:
            print(root.name, i, flush=True)
    if evidence != sealed(solve, part):
        raise ValueError("Results differ from final sealed solver output")
    table, contrasts = summarize(rows, full)
    folder = root / part
    folder.mkdir(exist_ok=True)
    for name, items in (("summary.csv", table), ("contrasts.csv", contrasts)):
        write(folder / name, items)
        files[part + "/" + name] = digest(folder / name)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", root.name, n, len(table), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "raw", "solve", "out"):
        ap.add_argument(k, type=Path)
    for k in ("first", "full", "follow"):
        ap.add_argument("--" + k, action="store_true")
    run(**vars(ap.parse_args()))
