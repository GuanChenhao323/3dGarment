"""Independently score sealed count beams, exact topology and their selected drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_metric_evidence import exact
from predict_stitch_program import digest, read, record_json
from score_free_runs import compatible
from score_visual_query import fidelity, metrics, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

MODES = ("independent", "joint")
METHODS = ("plain", "independent", "joint", "independent_rank", "joint_rank")
PAIRS = (
    ("joint", "independent"),
    ("joint_rank", "independent_rank"),
    ("joint", "plain"),
    ("independent", "plain"),
    ("joint_rank", "plain"),
    ("independent_rank", "plain"),
)


def validate(drawing, item):
    if item["drawings"][0] != drawing or any(
        x["rank"] != drawing["rank"] for x in item["drawings"]
    ):
        raise ValueError("Mismatched original")
    if drawing["status"] != "ok":
        if item["beams"] or len(item["drawings"]) != 1:
            raise ValueError("Regenerated rejected drawing")
        return
    n = len(item["drawings"])
    if (
        len(item["logp"]) != n
        or len(set(map(tuple, item["actions"]))) != n
        or not all(compatible(drawing, x) for x in item["drawings"])
    ):
        raise ValueError("Corrupted candidates")
    covered = set()
    for m in MODES:
        ids = item["beams"][m]
        if (
            not 1 <= len(ids) <= 8
            or len(ids) != len(set(ids))
            or 0 not in ids
            or not set(ids) <= set(range(n))
            or item["best"][m] != max(ids, key=item["logp"].__getitem__)
        ):
            raise ValueError("Invalid matched budget or selector")
        covered.update(ids)
    if len(covered) != n:
        raise ValueError("Unused candidate")


def evaluate(c, raw, item, old, witness, keys, full):
    validate(raw, item)
    gt = structure(json.loads(c["geometry_text"]))
    data = [metrics(x, gt, keys) for x in item["drawings"]]
    if any(old["plain"][k] != v for k, v in data[0].items()):
        raise ValueError("Different original score")
    row = {
        "rank": old["rank"],
        "unseen": old["unseen"],
        "pool": {},
        "scores": data,
        "selected": {"plain": 0},
    }
    if witness:
        if witness["rank"] != old["rank"] or witness["unseen"] != old["unseen"]:
            raise ValueError("Different subset")
        for k in ("eligible", "reachable", "multiple", "single"):
            row[k] = witness[k]
    for m in MODES:
        ids = item["beams"].get(m, [])
        row["selected"][m] = ids[0] if ids else 0
        row["selected"][m + "_rank"] = item["best"].get(m, 0)
        ranks = [j + 1 for j, i in enumerate(ids) if data[i]["exact"]]
        candidates = {
            contour_key(*structure(item["drawings"][i]["geometry"]))
            for i in ids
            if data[i]["valid"]
        }
        row["pool"][m] = {
            "actions": len(ids),
            "parsed": sum(data[i]["valid"] for i in ids),
            "distinct": len(candidates),
            "any": int(bool(ranks)),
            "top_four": int(bool(ranks and min(ranks) <= 4)),
            "top": int(1 in ranks),
            "rerank": data[row["selected"][m + "_rank"]]["exact"],
        }
        if witness and ranks and not old["plain"]["exact"] and not witness["reachable"]:
            raise ValueError("Unexpected attainable target")
    if full:
        data[0].update(old["plain"])
        selected = set(row["selected"].values()) - {0}
        if selected:
            ctx = reference(c)
            for i in selected:
                data[i].update(fidelity(item["drawings"][i], *ctx))
    for k, i in row["selected"].items():
        row[k] = dict(data[i], changed=int(bool(i)))
    return row


def effect(tag, a, b, key, z, values):
    hi, lo = int(sum(z > 0)), int(sum(z < 0))
    avg, left, right = values
    return {
        "support": tag,
        "n": len(z),
        "method": a,
        "control": b,
        "metric": key,
        "higher": hi,
        "lower": lo,
        "tied": len(z) - hi - lo,
        "ppm": avg,
        "lo_ppm": left,
        "hi_ppm": right,
        "p_ppm": round(1e6 * exact(hi, lo)),
    }


def summarize(rows, full):
    table = []
    tests = []
    pools = []
    cols = ("valid", "changed", "multiset", "exact", "novel") + (
        ("complete", "iou_ppm", "f1_ppm") if full else ()
    )
    for tag, g in groups(rows):
        for m in METHODS:
            v = {k: sum(r[m][k] for r in g) for k in cols}
            if full:
                for k in ("iou_ppm", "f1_ppm"):
                    v[k] = round(v[k] / len(g))
            table.append(dict(support=tag, n=len(g), method=m, **v))
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (x[a][k] - x[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in cols
                    ]
                    for x in g
                ]
            )
            for k, z, bounds in zip(cols, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, z, bounds))
    subsets = list(groups(rows))
    if len(rows) == 500:
        for tag in ("eligible", "reachable", "single", "multiple", "unseen_reachable"):
            subsets.append(
                (
                    tag,
                    (
                        [r for r in rows if r["reachable"] and r["unseen"]]
                        if tag == "unseen_reachable"
                        else [r for r in rows if r[tag]]
                    ),
                )
            )
    for tag, g in subsets:
        for m in MODES:
            v = {k: sum(x["pool"][m][k] for x in g) for k in g[0]["pool"][m]}
            if (
                not v["top"] <= v["top_four"] <= v["any"] <= len(g)
                or v["rerank"] > v["any"]
            ):
                raise ValueError("Invalid pool")
            pools.append(dict(support=tag, n=len(g), method=m, **v))
        delta = np.array(
            [x["pool"]["joint"]["any"] - x["pool"]["independent"]["any"] for x in g]
        )[:, None]
        tests.append(
            effect(tag, "joint", "independent", "any", delta[:, 0], interval(delta)[0])
        )
    return table, tests, pools


def run(paired, refs, serial, grade, pred, baseline, draw, out, audit, first, full):
    from score_serial_plain import sources

    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases, keys, pairs, unseen = sources(paired, refs, serial, grade, pred)
    cfg = read(draw / "protocol.json")
    block = "first.json" if first else "done.json"
    stamp = digest(draw / "protocol.json")
    seal = read(draw / block)
    base = read(baseline / "full/done.json")
    n = 8 if first else len(cases)
    if (
        len(cases) not in (32, 500)
        or len(seal["files"]) != n
        or cfg["width"] != 8
        or cfg["source"] != digest(pred / "sealed.json")
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["code"] != digest(Path(__file__).with_name("predict_joint_runs.py"))
        or seal["source"] != stamp
        or base["source"] != digest(baseline / "protocol.json")
        or (audit is not None) != (len(cases) == 500)
    ):
        raise ValueError("Mismatched run")
    witnesses = [None] * len(cases)
    if audit is not None:
        a = read(audit / "protocol.json")
        if a["source"] != digest(baseline / "full/done.json") or a["code"] != digest(
            Path(__file__).with_name("audit_free_runs.py")
        ):
            raise ValueError("Changed witnesses")
        witnesses = a["rows"]
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "source": stamp,
            "baseline": digest(baseline / "full/done.json"),
            "refs": digest(refs),
            "code": digest(Path(__file__)),
            "audit": digest(audit / "protocol.json") if audit else None,
            "helpers": signature(
                (
                    "score_free_runs",
                    "score_visual_query",
                    "score_serial_plain",
                    "audit_metric_evidence",
                    "summarize_visual_mates",
                    "stitch_topology",
                    "solve_shared_lengths",
                )
            ),
        },
    )
    source = digest(out / "protocol.json")
    stage = "first" if first else "all"
    folder = out / ("full" if full else "topology")
    folder.mkdir(exist_ok=True)
    control = read(out / "topology" / stage / "done.json") if full else None
    rows = []
    files = {}
    for i in range(n):
        name = f"case_{i+1:03d}.json"
        original = read(baseline / "full" / name)
        path = folder / name
        if (
            digest(draw / name) != seal["files"][name]
            or digest(baseline / "full" / name) != base["files"][name]
            or original["rank"] != i + 1
            or original["unseen"] != unseen[i]
        ):
            raise ValueError("Unpaired input")
        if not path.exists():
            item = read(draw / name)
            if item["source"] != stamp or item["rank"] != i + 1:
                raise ValueError("Mismatched prediction")
            row = evaluate(
                cases[i], pairs[i][0], item, original, witnesses[i], keys, full
            )
            row["source"] = [source, seal["files"][name]]
            record_json(path, row)
        row = read(path)
        if (
            row["source"] != [source, seal["files"][name]]
            or row["rank"] != i + 1
            or row["unseen"] != unseen[i]
        ):
            raise ValueError("Changed case")
        if full:
            pre = out / "topology" / name
            earlier = read(pre)
            if (
                control["source"] != source
                or control["files"][name] != digest(pre)
                or earlier["pool"] != row["pool"]
                or earlier["selected"] != row["selected"]
                or any(earlier[m][k] != row[m][k] for m in METHODS for k in earlier[m])
            ):
                raise ValueError("Changed topology")
        row.pop("scores")
        rows.append(row)
        files[name] = digest(path)
        if (i + 1) % 50 == 0:
            print(folder.name, i + 1, flush=True)
    saved = folder / stage
    saved.mkdir(exist_ok=True)
    table, tests, pool = summarize(rows, full)
    write(saved / "summary.csv", table)
    write(saved / "contrasts.csv", tests)
    write(saved / "pool.csv", pool)
    record_json(saved / "done.json", {"source": source, "files": files})
    print("complete", folder.name, n, len(table), len(tests), len(pool), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "serial", "grade", "pred", "baseline", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--full", action="store_true")
    run(**vars(ap.parse_args()))
