"""Compare bounded solutions under fixed native codes and independent development labels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from bounded_ease import halfspaces, lengths
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_completed_pairs import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, evaluate
from predict_stitch_program import digest, record_json
from replay_completed_t2 import replay
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

METHODS = ("zero", "full", "global", "panel")
SLOTS = {"zero": "equal", "global": "program", "panel": "measured"}


def physical(d, codes, sol, trace):
    z = {
        k: dict.fromkeys(
            (
                "ease",
                "positive",
                "added",
                "positive_um",
                "moved",
                "backtracked",
                "violating",
            ),
            0,
        )
        for k in METHODS
    }
    if sol["zero"]["status"] != "ok" or not any(c and c[0] == "ease" for c in codes):
        return z
    p, _, _ = parse_output(compact(d["geometry"]), "geometry")
    ops = expand(d["geometry"], codes)
    q0 = restore(p, **sol["zero"]["step"])
    start = lengths(q0, ops)
    for k in METHODS:
        if sol[k]["status"] != "ok":
            continue
        q = restore(p, **sol[k]["step"])
        after = lengths(q, ops)
        row = z[k]
        row["moved"] = int(
            any(
                abs(q.panels[n].vertices - q0.panels[n].vertices).max() > 1e-6
                for n in p.panels
            )
        )
        if k in trace:
            if trace[k]["changed"] != row["moved"]:
                raise ValueError("Movement mismatch")
            row["backtracked"] = int(trace[k]["scale"] < 1.0)
        row["violating"] = int(
            any(
                x * after[j, 0] + y * after[j, 1] > cap + 1e-6
                for j, x, y, cap in halfspaces(ops, start)
            )
        )
        if k != "full" and row["violating"]:
            raise ValueError("Envelope violation")
        for j, op in enumerate(ops):
            if op[0] != "ease":
                continue
            a, b = after[j]
            r = max(0.0, a - b)
            row["ease"] += 1
            row["positive"] += int(r > 1e-6)
            row["added"] += int(r > max(0.0, start[j, 0] - start[j, 1]) + 1e-6)
            row["positive_um"] += round(1000 * r)
    return z


def grade_one(task):
    meta, p, d, g, r, s, n, ref = task
    result = {}
    proofs = {}
    for m in ARMS:
        z = d["entries"][d["owners"][m]]
        draft = z["free"]
        codes = p["pair"][m]
        tr = r["proof"][m]
        if "reuse" in tr:
            tr = r["proof"][tr["reuse"]]
        sol = s["arms"][m]["solutions"]
        if sol["full"] != tr["full"] or sol["zero"] != z["solutions"]["program"]:
            raise ValueError("Different endpoints")
        info = physical(draft, codes, sol, s["arms"][m]["trace"])
        scores = {"zero": g["scores"][m + "_pred"], "full": r["scores"][m + "_full"]}
        native = {"full": n["values"][m + "_full"]["native"]}
        before = tr["initial"]
        ops = before["ops"] if before else []
        native["zero"] = (
            replay(draft, codes, sol["zero"], ops, scores["zero"])["native"]
            if sol["zero"] != sol["full"]
            else native["full"]
        )
        if any(sol[k] not in (sol["zero"], sol["full"]) for k in SLOTS):
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            values, trace = evaluate(
                ref,
                target,
                reference(ref),
                {"drawing": draft, "solutions": {v: sol[k] for k, v in SLOTS.items()}},
                g["exact"][m],
            )
            if unpack_one(values, "equal") != scores["zero"] or compact(
                trace["initial"]
            ) != compact(before):
                raise ValueError("Scoring drift")
            proofs[m] = trace
        for k in ("global", "panel"):
            same = next((a for a in scores if sol[a] == sol[k]), None)
            if same:
                scores[k] = scores[same]
                native[k] = native[same]
            else:
                scores[k] = unpack_one(values, SLOTS[k])
                native[k] = replay(draft, codes, sol[k], ops, scores[k])["native"]
        for k in METHODS:
            result[m + "_" + k] = {**scores[k], **info[k], "native": native[k]}
    return {**meta, "values": result, "proof": proofs}


def report(rows):
    summary = []
    paired = []
    for tag, group in cohorts(rows):
        for m in ARMS:
            for k in METHODS:
                name = m + "_" + k
                seq = [r["values"][name] for r in group]
                extra = (
                    "native",
                    "ease",
                    "positive",
                    "added",
                    "positive_um",
                    "moved",
                    "backtracked",
                    "violating",
                )
                summary.append(
                    {
                        "support": tag,
                        "method": name,
                        "n": len(seq),
                        **aggregate(seq, FIELDS + extra),
                    }
                )
                for c in ("zero", "full"):
                    if k == c or k == "zero":
                        continue
                    b = m + "_" + c
                    for key in ("native", "t2", "strict", "verified"):
                        differences = [
                            r["values"][name][key] - r["values"][b][key] for r in group
                        ]
                        paired.append(
                            {
                                "support": tag,
                                "method": name,
                                "control": b,
                                "metric": key,
                                "n": len(group),
                                "gain": differences.count(1),
                                "loss": differences.count(-1),
                            }
                        )
    return {"summary.csv": summary, "paired.csv": paired}


def run(paired, refs, solved, native, pred, draw, grade, endpoint, out, first, workers):
    args = [
        (pred, "predict_completed_pairs"),
        (draw, "draw_completed_pairs"),
        (grade, "grade_completed_pairs"),
        (endpoint, "check_completed_pairs"),
        (solved, "solve_bounded_ease"),
        (native, "replay_completed_t2"),
    ]
    part = "first" if first else "all"
    meta, files = zip(*(inputs(z, part, m) for z, m in args), strict=True)
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["paths"] != meta[3]["paths"]
        or meta[2]["refs"] != meta[3]["refs"]
        or meta[2]["refs"] != digest(refs)
        or meta[3]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **meta[3]["helpers"],
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature(
                    tuple(m for _, m in args)
                    + ("replay_t2_sources", "free_boundary_lengths", "score_joint_runs")
                ),
            },
            "inputs": [digest(z / "protocol.json") for z, _ in args],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    tasks = []
    references = cohort(paired, refs)
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        p, d, g, r, s, n = [
            checked(z, h, i) for (z, _), h in zip(args, files, strict=True)
        ]
        if not (
            d["input"] == r["base"] == files[0][f.name]
            and g["input"] == r["input"] == files[1][f.name]
            and r["path"] == g["path"]
            and s["input"] == [h[f.name] for h in files[:2]]
            and n["input"] == [h[f.name] for h in files[:4]]
        ):
            raise ValueError("Changed pairing")
        row = {
            "rank": i,
            "source": stamp,
            "input": [h[f.name] for h in files],
            **{k: g[k] for k in ("population", "novel", "unseen")},
        }
        tasks.append((row, p, d, g, r, s, n, references[i - 1]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(grade_one, tasks), 1):
            f = out / f"case_{i:03d}.json"
            # JSON stores edge addresses as arrays even when transfer returns tuples.
            record_json(f, json.loads(compact(row)))
            del row["proof"]
            rows.append(row)
            sealed[f.name] = digest(f)
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, part, sealed, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in (
        "paired",
        "refs",
        "solved",
        "native",
        "pred",
        "draw",
        "grade",
        "endpoint",
        "out",
    ):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
