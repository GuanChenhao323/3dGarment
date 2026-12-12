"""Nested feasibility for uncertain ease on two existing, freely generated drawings."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_pair_readout import predictions
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from probe_free_boundary import sources as joint_sources
from run_free_boundary import EFFECTS, KEYS, grade, mapping_of
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import materialize
from solve_local_seam_graph import residual
from solve_shared_lengths import attempt, control, groups, plans, stats
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

HEADS = ("program", "measured")
GEN = ("joint", "plain")
MODES = ("equal", "soft", "robust", "adaptive")
COMPS = (
    ("adaptive", "equal"),
    ("adaptive", "soft"),
    ("adaptive", "robust"),
    ("robust", "equal"),
)
METRICS = (*EFFECTS, "non_equal", "gather")
COLS = (*KEYS, "non_equal", "gather")


def harden(ops):
    return [
        ["seam_equal", *pair(*t[1:3])] if t[0] in ("ease", "seam_equal") else t
        for t in ops
    ]


def choose(p, ops, soft, equal, cache):
    if ops is None or not any(t[0] == "ease" for t in ops):
        return soft, False, "soft"
    strict = harden(ops)
    if any(t[0] == "gather" for t in strict):
        key = compact(strict)
        if key not in cache:
            cache[key] = attempt(p, strict)
        ev = cache[key]
        source = "solve"
    else:
        ev = equal
        source = "equal"
    if ev["status"] != "ok":
        return ev, False, source
    q = materialize(p, **ev["step"])
    ok = all(residual(q, t) <= 3 for t in strict) and not failures(q)
    if ok and not all(residual(q, t) <= 3.000001 for t in ops):
        raise ValueError("Nested constraint violated")
    return ev, bool(ok), source


def subset(record, truth):
    res = {k: record[k] for k in KEYS}
    for k, kinds in (("gather", ("gather",)), ("non_equal", ("ease", "gather"))):
        res[k] = int(res["verified"] and any(t[0] in kinds for t in truth))
    return res


def evaluate(i, d, r, base, archive, gate, ref, joint):
    if (
        not i
        == d["rank"]
        == r["rank"]
        == base["rank"]
        == archive["rank"]
        == gate["rank"]
        or archive["unseen"] != gate["unseen"]
        or d["status"] != r["status"]
    ):
        raise ValueError("Unpaired drawings")
    names = (
        {"program": "visual_program", "measured": "visual_geometry"}
        if joint
        else {m: m for m in HEADS}
    )
    row = {"rank": i, "unseen": archive["unseen"], "paths": {}}
    if d["status"] != "ok":
        for h in HEADS:
            row[h] = {
                m: {**dict.fromkeys(COLS, 0), "generation_rejected": 1} for m in MODES
            }
        return row
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    methods = plans(p, d["geometry"], r) if joint else predictions(d["geometry"], r, p)
    result = {}
    cache = {}
    for h, name in names.items():
        result[h] = choose(
            p, methods[name], archive["paths"][name], archive["paths"]["equal"], cache
        )
    tr = control(base) if joint else base["paths"]["trace"]
    raw = base["legal"]["program"]["raw"] if joint else base["plain"]["raw"]
    truth = tr["oracle"]
    if len(truth) != raw["matched"] or sorted(tr["before"]) != [
        j for j, t in enumerate(truth) if residual(p, t) > 3
    ]:
        raise ValueError("Changed matching")

    def original(m):
        if archive[m]["cut_directed"] != gate[m]["cut_directed"]:
            raise ValueError("Changed gate")
        return subset({**archive[m], **gate[m]}, truth)

    ctx = None
    for h, name in names.items():
        ev, ok, source = result[h]
        soft, equal = original(name), original("equal")
        record = {"source": source, "selected": ok}
        if source == "solve":
            record["event"] = ev
            v = stats(p, ev, truth, set(tr["before"]), failures(p), raw)
            v.update(stable_cut=0, verified=0, exact_verified=0)
            if v["cut_directed"]:
                if ctx is None:
                    ctx = mapping_of(p, ref, tr)
                q = materialize(p, **ev["step"])
                values, proof = grade(q, ctx, tr, v)
                v.update(
                    stable_cut=values["stable_cut"],
                    verified=values["verified"],
                    exact_verified=values["verified"] * raw["exact"],
                )
                record["evidence"] = proof
            hard = subset(v, truth)
        else:
            hard = soft if source == "soft" else equal
        row[h] = {
            "equal": equal,
            "soft": soft,
            "robust": hard,
            "adaptive": hard if ok else soft,
        }
        row["paths"][h] = record
    return row


def summarize(rows, full=False):
    table = []
    effects = []
    metrics = METRICS + (("t2", "strict", "iou_ppm", "f1_ppm") if full else ())
    for tag, g in groups(rows):
        n = len(g)
        for gen in GEN:
            for head in HEADS:
                data = [r[gen][head] for r in g]
                for mode in MODES:
                    if any(
                        sum(x[mode][k] for k in KEYS[:4]) != 1
                        or not x[mode]["verified"]
                        <= x[mode]["stable_cut"]
                        <= x[mode]["cut_directed"]
                        for x in data
                    ):
                        raise ValueError("Dropped designs or inconsistent gate")
                    v = {k: sum(x[mode][k] for x in data) for k in data[0][mode]}
                    if full:
                        for k in ("iou_ppm", "f1_ppm"):
                            v[k] = round(v[k] / n)
                        v["cd_um"] = (
                            round(v["cd_um"] / v["valid"]) if v["valid"] else ""
                        )
                    table.append(
                        dict(support=tag, n=n, generator=gen, head=head, mode=mode, **v)
                    )
                for a, b in COMPS:
                    diff = np.array(
                        [
                            [
                                (x[a][k] - x[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                                for k in metrics
                            ]
                            for x in data
                        ]
                    )
                    for k, col, (avg, lo, hi) in zip(
                        metrics, diff.T, interval(diff), strict=True
                    ):
                        effects.append(
                            {
                                "support": tag,
                                "n": n,
                                "generator": gen,
                                "head": head,
                                "mode": a,
                                "control": b,
                                "metric": k,
                                "higher": int(sum(col > 0)),
                                "lower": int(sum(col < 0)),
                                "tied": int(sum(col == 0)),
                                "ppm": avg,
                                "lo_ppm": lo,
                                "hi_ppm": hi,
                            }
                        )
    return table, effects


def inputs(
    paired,
    refs,
    serial,
    original,
    solved,
    stable,
    pred,
    baseline,
    extra,
    archive,
    first,
):
    from score_serial_plain import sources

    cases, _, pairs, unseen = sources(paired, refs, serial, original, pred)
    stream, seal = joint_sources(serial, original, solved, first)
    new = read(extra / "rules.json")
    cfg = read(archive / "protocol.json")
    ready = read(archive / "solve/all/done.json")
    gate = read(stable / "protocol.json")
    if (
        len(cases) != 500
        or len(new) != 500
        or len(stream) != (8 if first else 500)
        or cfg["prediction"] != digest(extra / "sealed.json")
        or read(extra / "sealed.json")["rules"] != digest(extra / "rules.json")
        or cfg["code"] != digest(Path(__file__).with_name("score_pair_readout.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or gate["source"] != seal["source"]
        or gate["refs"] != digest(refs)
        or gate["helpers"] != signature(gate["helpers"])
        or ready["source"] != digest(archive / "protocol.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
    ):
        raise ValueError("Changed sources")
    for i, (d, r) in enumerate(stream, 1):
        name = f"case_{i:03d}.json"
        plain = archive / "solve" / name
        stamp = [
            digest(p)
            for p in (
                original / name,
                solved / name,
                stable / name,
                baseline / name,
                plain,
            )
        ]
        b, old, check, base, rec = [
            read(p)
            for p in (
                original / name,
                solved / name,
                stable / name,
                baseline / name,
                plain,
            )
        ]
        if (
            stamp[1] != seal["files"][name]
            or stamp[-1] != ready["files"][name]
            or old["source"] != stamp[0]
            or check["source"] != stamp[1]
            or base["source"] != stamp[0]
            or not old["unseen"] == rec["unseen"] == unseen[i - 1]
        ):
            raise ValueError("Changed trace")
        yield i, name, stamp, unseen[i - 1], cases[i - 1], {
            "joint": (d, r, b, old, check),
            "plain": (pairs[i - 1][0], new[i - 1], base, rec, rec),
        }


def run(
    paired,
    refs,
    serial,
    original,
    solved,
    stable,
    pred,
    baseline,
    extra,
    archive,
    out,
    first,
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(archive / "solve/all/done.json"),
            "joint": digest(solved / "protocol.json"),
            "gate": digest(stable / "protocol.json"),
            "helpers": signature(
                (
                    "solve_shared_lengths",
                    "shared_lengths",
                    "free_pair_readout",
                    "run_free_boundary",
                    "guard_cut_geometry",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    rows = []
    files = {}
    for i, name, stamp, u, ref, both in inputs(
        paired,
        refs,
        serial,
        original,
        solved,
        stable,
        pred,
        baseline,
        extra,
        archive,
        first,
    ):
        path = out / name
        if not path.exists():
            obj = {"rank": i, "unseen": u, "source": stamp}
            for gen in GEN:
                obj[gen] = evaluate(i, *both[gen], ref, gen == "joint")
            record_json(path, json.loads(compact(obj)))
        row = read(path)
        if row["rank"] != i or row["source"] != stamp or row["unseen"] != u:
            raise ValueError("Changed case")
        for gen in GEN:
            row[gen].pop("paths")
        rows.append(row)
        files[name] = digest(path)
        if i % 20 == 0:
            print("solve", i, flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    table, diff = summarize(rows)
    write(dest / "summary.csv", table)
    write(dest / "contrasts.csv", diff)
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(rows), len(table), len(diff), flush=True)


ARGS = (
    "paired",
    "refs",
    "serial",
    "original",
    "solved",
    "stable",
    "pred",
    "baseline",
    "extra",
    "archive",
    "out",
)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ARGS:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
