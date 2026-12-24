"""Verify the transferred selector and quantify differences on identical Geometry drawings."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from paired_endpoint import locked
from predict_stitch_program import digest, read, record_json
from summarize_visual_mates import interval

from experiments.structure import grade_protect_raw as grade
from experiments.structure import protection_groups as grouping
from experiments.structure import protection_transfer as src

SPEC = src.SPEC
STUDY = "grade_protection_transfer"
AUDIT = "07b8839f594db228a67134294c4efa49a462f1654b69dae812f6e41ce51385b9"
FIELDS = grade.FIELDS
READERS = src.READERS
MODES = ("full", "connected", "least")
PAIRS = [(k + "_continued", k + "_procedure") for k in MODES] + [
    ("least_" + k, b + "_" + k) for k in READERS for b in ("connected", "full")
]
CLUSTER = ("directed", "broken", "verified", "joint")
base = src.base
m = grade.m
proj = src.old.proj


def restore(p, q, c, ops, aux):
    sel = c["connected"]
    guard = c["protection"]
    z = proj.restore(p, q, {tuple(v) for v in sel["keep"]})
    if int(bool(proj.travel(q, z))) != sel["changed"]:
        raise ValueError("Changed selector")
    _, x, own = src.old.losses(p, z, ops)
    _, y, _ = src.old.losses(p, z, aux)
    hit = bool(y) and not own
    if [int(own), sorted(x), sorted(y), int(hit)] != [
        guard[k] for k in ("own", "existing", "alerts", "trigger")
    ]:
        raise ValueError("Different trigger")
    last = z
    if hit:
        last = proj.restore(p, z, {tuple(i) for i in guard["least"]["keep"]})
        if not proj.travel(last, z) or any(
            src.old.losses(p, last, o)[1] for o in (ops, aux)
        ):
            raise ValueError("Protection drift")
    return z, last


def assess(text, item, answer, plan, history, audit, ref):
    case = src.combine(text, item, answer)
    a = audit["arms"]["continued"]
    c = a["scores"]["predicted"]
    b = history["results"]["geometry_procedure"]
    if case is None:
        if plan or not c["generation_rejected"] or not b["generation_rejected"]:
            raise ValueError("Different rejection")
        return None
    full, p, ops = case
    item = {**item, "variants": {**item["variants"], "emitted": plan["projection"]}}
    q, qe = base.reconstruct(p, item["variants"], "emitted")
    u, uq = base.reconstruct(p, item["variants"], "procedure")
    t = a["trace"]["arms"]["predicted"]
    links = history["proof"]["geometry"]["initial"]
    if any(
        base.compact(x) != base.compact(y)
        for x, y in (
            (qe, ops),
            (qe, t["operations"]),
            (q.to_json(), t["pattern"]),
            (links, a["trace"]["reference_map"]),
        )
    ):
        raise ValueError("Unreproducible continuation")
    labels = base.reference(ref)
    refs = m.recover(p, labels[0], m.rule.expected(*labels), links)
    start = m.evaluate(p, refs)
    if len(refs) != b["matched"] or any(
        b[k] != c[k] for k in ("complete", "matched", "n_pred", "n_gt")
    ):
        raise ValueError("Changed reference")
    cache = {}
    out = {}
    for k, r, f, cmd, aux, reader in (
        ("continued", c, q, qe, uq, "emitted"),
        ("procedure", b, u, uq, qe, "procedure"),
    ):
        o = plan[k]
        z, last = restore(p, f, o, cmd, aux)
        protection = o["protection"]
        own = int(bool(cmd) and all(proj.errors(f, cmd) <= 3))
        end = m.evaluate(f, refs)
        d = m.totals([m.changes(start[j], end[j]) for j in refs])
        if k == "procedure" and r["own"] != own:
            raise ValueError("Lookup feasibility drift")
        v = grade.old.vector({**r, "own": own, "joint": own * r["joint"]}, d)
        row = {
            "full": v,
            "connected": v,
            "least": v,
            "changed": o["connected"]["changed"],
            "trigger": protection["trigger"],
            "veto": int(bool(protection.get("least", {}).get("veto"))),
        }
        for name, y in (("connected", z), ("least", last)):
            if not proj.travel(y, f):
                continue
            key = base.compact({n: h.vertices.tolist() for n, h in y.panels.items()})
            if key not in cache:
                cache[key] = grade.rescore(full, item, p, y, labels, links, refs, start)
            results, proof, total = cache[key]
            x = results[reader]
            if any(
                x[l] != r[l]
                for l in ("correct", "matched", "complete", "n_pred", "n_gt")
            ) or x["own_bad"] != int(sum(proj.errors(y, cmd) > 3)):
                raise ValueError("Modified instructions")
            row[name] = grade.old.vector(x, total)
            row[name + "_proof"] = proof
        if row["connected"][FIELDS.index("own")] != protection["own"]:
            raise ValueError("Changed connected outcome")
        out[k] = row
    return out


def decision(index, sens, lost):
    a, b = index["least_continued"], index["connected_continued"]
    safe = (
        not lost
        and a["broken"] < b["broken"]
        and a["directed"] > b["directed"]
        and a["saved"] >= 0.9 * b["saved"]
        and a["cut"] <= b["cut"]
    )
    rows = {(r["grouping"], r["a"], r["b"], r["metric"]): r for r in sens}
    c = index["least_procedure"]
    plus = minus = True
    for tag in ("contour", "sewn"):

        def effect(k, tag=tag):
            return rows[tag, "least_continued", "connected_continued", k]["equal_ppm"]

        safe &= effect("directed") > 0 and effect("broken") < 0
        for field in ("joint", "verified"):
            r = rows[tag, "least_continued", "least_procedure", field]
            plus &= r["lo_ppm"] > 0
            minus &= r["hi_ppm"] < 0
    return {
        "transfer": int(safe),
        "loss_events": lost,
        "continued": grade.old.prefer(a, c),
        "procedure": grade.old.prefer(c, a),
        "whole_continued": int(plus),
        "whole_procedure": int(minus),
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["result"] is None for r in rows
    ) != 26:
        raise ValueError("Cohort changed")
    scores = []
    pairs = []
    groups = []
    values = {}
    index = {}
    for k in READERS:
        items = [r["result"][k] if r["result"] else None for r in rows]
        for mode in MODES:
            key = mode + "_" + k
            z = np.array([v[mode] if v else np.zeros(len(FIELDS)) for v in items])
            values[key] = z
            s = dict(zip(FIELDS, z.sum(axis=0), strict=True))
            index[key] = s
            scores.append(
                {
                    "method": key,
                    "n": 500,
                    "rejected": 26,
                    "connected_changes": sum(
                        v["changed"] for v in items if v and mode != "full"
                    ),
                    "protected_changes": sum(
                        v["trigger"] for v in items if v and mode == "least"
                    ),
                    "veto": sum(v["veto"] for v in items if v and mode == "least"),
                    **{l: int(s[l]) for l in FIELDS if l not in ("iou", "f1", "saved")},
                    "iou_ppm": round(s["iou"] * 2000),
                    "f1_ppm": round(s["f1"] * 2000),
                    "saved_um": round(s["saved"] * 1000),
                }
            )
    sub = []
    axes = []
    lost = 0
    for a, b in PAIRS:
        diff = values[a] - values[b]
        for k, d, (avg, lo, hi) in zip(FIELDS, diff.T, interval(diff), strict=True):
            if (
                a == "least_continued"
                and b == "connected_continued"
                and k in ("verified", "joint")
            ):
                lost += int((d < 0).sum())
            if k in CLUSTER:
                sub.append(d)
                axes.append((a, b, k))
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "metric": k,
                    "n": 500,
                    "up": int((d > 1e-9).sum()),
                    "down": int((d < -1e-9).sum()),
                    "diff_millionths": int(avg),
                    "lo": int(lo),
                    "hi": int(hi),
                }
            )
    for tag, n in (("contour", 325), ("sewn", 262)):
        labels = [r[tag] for r in rows]
        if len(set(labels)) != n:
            raise ValueError("Wrong groups")
        for (a, b, k), v in zip(axes, cluster(labels, np.array(sub).T), strict=True):
            groups.append({"grouping": tag, "a": a, "b": b, "metric": k, **v})
    return {
        "transfer_protect_scores.csv": scores,
        "transfer_protect_pairs.csv": pairs,
        "transfer_protect_groups.csv": groups,
        "transfer_protect_gate.csv": [decision(index, groups, lost)],
    }


def run(val, adr, bridge, refs, root, published):
    base.private(root)
    answers = src.inputs(bridge / "answers")
    audit = bridge / "audit"
    a = locked(audit / "all.json", AUDIT)
    meta = locked(audit / "protocol.json", a["protocol"])
    if meta["bridge"] != answers["protocol"] or meta["scores"] != digest(
        val / "grade/scores.csv"
    ):
        raise ValueError("Wrong independent audit")
    hashes, get, _, cases, texts, truth = base.load_sources(val, adr, refs)
    srcdir = root / src.STUDY
    h = digest(srcdir / "all/done.json")
    plans = src.old.src.bind(srcdir, h)
    stamp = read(srcdir / "protocol.json")
    if (
        stamp["draw"] != hashes["draw8"]
        or stamp["answers"] != src.ANSWERS
        or stamp["code"] != digest(Path(src.__file__))
        or stamp["spec"] != digest(SPEC)
    ):
        raise ValueError("Different selector")
    keys = root / grouping.GROUP
    group = src.old.src.bind(keys, grouping.ARCHIVES[grouping.GROUP])
    conf = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "plan": h,
        "audit": AUDIT,
        "groups": grouping.ARCHIVES[grouping.GROUP],
        "refs": digest(refs),
        "sources": hashes,
        "helpers": [
            digest(Path(mod.__file__))
            for mod in (grade, grade.old, m, m.prev.grade, proj, base)
        ],
        "cluster": digest(Path("scripts/cluster_plan_rules.py")),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", conf)
    if read(out / "protocol.json") != conf:
        raise ValueError("Different scoring")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            key = f"case_{i:03d}.json"
            chosen = base.archive(srcdir, plans, i)
            draw, history, sig = get(i)
            ref = truth[i - 1]
            data = src.response(bridge / "answers", answers, i)
            prior = locked(audit / key, a["files"][key])
            g = locked(keys / key, group[key])
            if (
                chosen["input"] != [sig["draw8"], answers["files"][key]]
                or prior["rank"] != i
                or prior["protocol"] != a["protocol"]
                or g["rank"] != i
                or g["input"] != sig
                or any(
                    cases[i - 1][k] != ref[k]
                    for k in ("design_id", "garment_id", "images")
                )
            ):
                raise ValueError("Mismatched inputs")
            outrow = assess(
                texts["geometry"][i - 1],
                draw["drawings"]["geometry"],
                data,
                chosen["plan"],
                history,
                prior,
                ref,
            )
            rows.append(
                {
                    "rank": i,
                    "input": [plans[key], a["files"][key], sig["grade8"], group[key]],
                    "result": outrow,
                    "contour": g["contour"],
                    "sewn": g["sewn"],
                }
            )
            if i % 25 == 0:
                print(i, flush=True)
        src.old.writer.save(
            out, part, rows, published, tables(rows) if n == 500 else None
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("val", "adr", "bridge", "refs", "root"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
