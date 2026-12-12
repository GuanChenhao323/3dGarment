"""Grade isolated vertex changes with both the original and newly inferred correspondences."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import changes, restore
from replay_t2_sources import read_inputs
from score_anonymous import EFFECTS, inventory, score
from score_coupled_images import cohort
from score_incidence_rules import METHODS
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

ARMS = ("fit", "direct", "measured", "budget")
ALL = ("original", *ARMS)
COMPARE = [("budget", m, a, m) for a in ALL[:-1] for m in ("raw", "visual_program")] + [
    ("budget", "visual_program", "budget", m) for m in METHODS if m != "visual_program"
]
EXTRA = (
    "blocked",
    "ceiling",
    "anchor_over",
    "anchor_pass",
    "anchor_preserved",
    "verified",
    "unchanged_verified",
    "mean_vertex_um",
    "max_vertex_um",
)


def anchor(p, ops, complete):
    bad = {j for j, t in enumerate(ops) if residual(p, t) > 3}
    return bad, int(complete and not bad)


def original(ctrl):
    return ctrl["paths"][ctrl["paths"]["legal_program_source"]]["trace"]


def validate(serial, grade, pred):
    seal = read(pred / "sealed.json")
    if (
        seal["code"] != digest(Path(__file__).with_name("predict_repair_head.py"))
        or seal["input"] != digest(serial / "protocol.json")
        or set(seal["files"]) != set(ARMS)
    ):
        raise ValueError("Changed predictions")
    tables, n = read_inputs("serial", serial, grade, False)
    streams = {}
    for a in ARMS:
        path = pred / (a + ".json")
        if digest(path) != seal["files"][a]:
            raise ValueError("Broken seal")
        streams[a] = read(path)
        if len(streams[a]) != n:
            raise ValueError("Missing generations")
    return tables["program"], streams, n


def fixed(i, ctrl, drafts):
    if ctrl["rank"] != i:
        raise ValueError("Off rank")
    base = ctrl["legal"]["program"]["raw"]
    row = {"rank": i, "unseen": ctrl["unseen"]}
    for a in ALL:
        t = dict.fromkeys(
            (
                "valid",
                "matched",
                "over",
                "fixed",
                "harmed",
                "blocked",
                "complete",
                "ceiling",
                "directed",
                "mean_vertex_um",
                "max_vertex_um",
            ),
            0,
        )
        row[a] = t
        d = drafts[a]
        if d["rank"] != i:
            raise ValueError("Unpaired")
        if d["status"] != "ok":
            continue
        if not base["valid"]:
            raise ValueError("Untracked drawing")
        src = original(ctrl)
        ops = src["oracle"]
        before = set(src["before"])
        if a == "original":
            bad, blocks = before, set(src["blocked"])
        else:
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            bad, _ = anchor(p, ops, base["complete"])
            blocks = impossible(p, ops)
        t.update(
            valid=1,
            matched=len(ops),
            over=len(bad),
            fixed=len(before - bad),
            harmed=len(bad - before),
            blocked=len(blocks),
            complete=base["complete"],
            ceiling=int(base["complete"] and not blocks),
            directed=int(base["complete"] and not bad),
            mean_vertex_um=d.get("mean_vertex_um", 0),
            max_vertex_um=d.get("max_vertex_um", 0),
        )
    return row


def groups(rows):
    if [r["rank"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Missing ranks")
    for tag in ("total", "seen", "unseen"):
        g = [r for r in rows if tag == "total" or r["unseen"] == int(tag == "unseen")]
        if g:
            yield tag, g


def reduce_rows(values):
    t = {k: sum(v[k] for v in values) for k in values[0]}
    for k in ("mean_vertex_um", "cd_um"):
        if k in t:
            t[k] = round(t[k] / t["valid"]) if t["valid"] else ""
    t["max_vertex_um"] = max(v["max_vertex_um"] for v in values)
    for k in ("iou_ppm", "f1_ppm"):
        if k in t:
            t[k] = round(t[k] / len(values))
    return t


def summarize_fixed(rows):
    return [
        dict(support=tag, n=len(g), arm=a, **reduce_rows([r[a] for r in g]))
        for tag, g in groups(rows)
        for a in ALL
    ]


def grade_one(i, ctrl, drafts, rules, c, keys):
    row = {"rank": i, "unseen": ctrl["unseen"], "paths": {}}
    base = ctrl["legal"]["program"]
    for a in ALL:
        d = drafts[a]
        if a == "original":
            stats = base
            trace = original(ctrl) if base["raw"]["valid"] else {}
        else:
            stats, paths = score(i, d, {**rules, "status": d["status"]}, c, keys)
            row["paths"][a] = paths
            trace = paths["trace"]
        row[a] = {}
        for m in METHODS:
            v = {**stats[m], **dict.fromkeys(EXTRA, 0)}
            row[a][m] = v
            if not v["valid"]:
                continue
            if v["exact"] != base["raw"]["exact"] or not base["raw"]["valid"]:
                raise ValueError("Graph changed")
            old = original(ctrl)
            q = restore(d["geometry"], trace[m], trace["oracle"])
            bad, ok = anchor(q, old["oracle"], base["raw"]["complete"])
            same = changes(old["correspondence"], trace["correspondence"])["same_match"]
            stable = int(same == v["matched"] == base["raw"]["matched"])
            v.update(
                blocked=len(trace["blocked"]),
                ceiling=int(v["complete"] and not trace["blocked"]),
                anchor_over=len(bad),
                anchor_pass=ok,
                anchor_preserved=stable,
                verified=v["stable_cut"] * v["t2"],
                unchanged_verified=ok * stable * v["stable_cut"] * v["t2"],
                mean_vertex_um=d.get("mean_vertex_um", 0),
                max_vertex_um=d.get("max_vertex_um", 0),
            )
            if a == "original" and (
                v["over"] != len(bad) or v["directed"] != ok or not stable
            ):
                raise ValueError("Changed original replay")
    return row


def summarize(rows):
    summary = []
    contrasts = []
    metrics = (*EFFECTS, "verified", "unchanged_verified", "ceiling")
    for tag, g in groups(rows):
        n = len(g)
        for a in ALL:
            for m in METHODS:
                t = reduce_rows([r[a][m] for r in g])
                if (
                    sum(
                        t[k]
                        for k in (
                            "valid",
                            "solver_failed",
                            "generation_rejected",
                            "relation_rejected",
                        )
                    )
                    != n
                ):
                    raise ValueError("Dropped outcomes")
                summary.append(dict(support=tag, n=n, arm=a, method=m, **t))
        for a, m, b, v in COMPARE:
            delta = np.array(
                [
                    [
                        (r[a][m][k] - r[b][v][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for r in g
                ]
            )
            for k, col, (avg, lo, hi) in zip(
                metrics, delta.T, interval(delta), strict=True
            ):
                contrasts.append(
                    {
                        "support": tag,
                        "n": n,
                        "arm": a,
                        "method": m,
                        "control": b,
                        "baseline": v,
                        "metric": k,
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return summary, contrasts


def run(paired, refs, serial, grade, pred, out, first, anchor_only):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    stream, drafts, n = validate(serial, grade, pred)
    meta = read(grade / "protocol.json")
    if (
        read(pred / "sealed.json")["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or meta["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Changed validation inputs")
    cases = cohort(paired, refs)[:n]
    train, keys = inventory(paired, n == 32)
    if len({c["design_id"] for c in cases} - train) != n:
        raise ValueError("Leaked designs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(pred / "sealed.json"),
            "control": digest(grade / "protocol.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_anonymous",
                    "score_incidence_rules",
                    "seam_reach",
                    "rematch_coupled_images",
                    "score_stitch_program",
                    "replay_t2_sources",
                    "score_coupled_images",
                    "solve_local_seam_graph",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    mode = "anchor" if anchor_only else "case"
    for i, c in enumerate(cases[:8] if first else cases, 1):
        source = grade / f"case_{i:03d}.json"
        ctrl = read(source)
        dest = out / f"{mode}_{i:03d}.json"
        if ctrl["rank"] != i or ctrl["unseen"] != int(
            contour_key(*structure(json.loads(c["geometry_text"]))) not in keys
        ):
            raise ValueError("Different support")
        if not dest.exists():
            d, r = stream[i - 1]
            inputs = {"original": d, **{a: drafts[a][i - 1] for a in ARMS}}
            row = (
                fixed(i, ctrl, inputs)
                if anchor_only
                else grade_one(i, ctrl, inputs, r, c, keys)
            )
            row["source"] = digest(source)
            record_json(dest, json.loads(compact(row)))
        row = read(dest)
        if (
            row["source"] != digest(source)
            or row["rank"] != i
            or row["unseen"] != ctrl["unseen"]
        ):
            raise ValueError("Changed control")
        row.pop("paths", None)
        rows.append(row)
        if i % 10 == 0:
            print(mode, i, flush=True)
    if len(rows) == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Wrong split")
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    if anchor_only:
        table = summarize_fixed(rows)
        write(folder / "anchor.csv", table)
        print("fixed", len(rows), len(table), flush=True)
    else:
        table, paired_results = summarize(rows)
        write(folder / "summary.csv", table)
        write(folder / "contrasts.csv", paired_results)
        print("complete", len(rows), len(table), len(paired_results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--anchor-only", action="store_true")
    run(**vars(p.parse_args()))
